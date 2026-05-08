import csv
import json
import math
import os
import random
import copy
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


NONIID_ALPHA = 0.5
DATA_SPLIT_SEED = 42


def dirichlet_split_noniid(train_labels, alpha, n_clients):
    n_classes = int(np.max(train_labels)) + 1
    client_indices = [[] for _ in range(n_clients)]

    for class_id in range(n_classes):
        class_indices = np.where(train_labels == class_id)[0]
        np.random.shuffle(class_indices)

        proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
        split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
        split_indices = np.split(class_indices, split_points)

        for client_id in range(n_clients):
            client_indices[client_id].extend(split_indices[client_id].tolist())

    return client_indices


def balance_client_indices(client_indices):
    indices = copy.deepcopy(client_indices)
    n_clients = len(indices)
    total_samples = sum(len(x) for x in indices)
    target_len = total_samples // n_clients

    print(f"Applying Robin Hood balancing: target per client is ~{target_len} samples")

    excess_pool = []
    for client_id in range(n_clients):
        current_len = len(indices[client_id])
        if current_len > target_len:
            excess_count = current_len - target_len
            np.random.shuffle(indices[client_id])
            excess_data = indices[client_id][:excess_count]
            excess_pool.extend(excess_data)
            indices[client_id] = indices[client_id][excess_count:]

    np.random.shuffle(excess_pool)

    pool_cursor = 0
    for client_id in range(n_clients):
        current_len = len(indices[client_id])
        if current_len < target_len:
            needed_count = target_len - current_len
            give_data = excess_pool[pool_cursor : pool_cursor + needed_count]
            indices[client_id].extend(give_data)
            pool_cursor += len(give_data)

    if pool_cursor < len(excess_pool):
        leftovers = excess_pool[pool_cursor:]
        for offset, sample_idx in enumerate(leftovers):
            indices[offset % n_clients].append(sample_idx)

    return indices


@dataclass
class Config:
    seed: int = 42
    num_clients: int = 7
    num_rounds: int = 220
    batch_size: int = 128
    num_workers: int = 2
    model_name: str = "ResNet32"
    client_lr: float = 0.05
    client_momentum: float = 0.9
    client_weight_decay: float = 5e-4
    server_lr: float = 0.002
    server_momentum: float = 0.9
    server_weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    poisoned_client_ids: tuple = (5, 6)
    poison_ratio: float = 0.1
    target_label: int = 7
    num_select: int = 5
    dbe3_eta: float = 0.08
    dbe3_tau: float = 0.78
    dbe3_gamma_sig: float = 24.0
    dbe3_window: int = 32
    dbe3_gamma_exp: float = 0.005
    plot_every: int = 5
    output_dir: str = "./dbe3_vote_noniid_results"
    noniid_alpha: float = NONIID_ALPHA
    data_split_seed: int = DATA_SPLIT_SEED


cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CIFARBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + identity
        return F.relu(out, inplace=True)


class CIFARResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride):
        layers = [block(self.in_channels, out_channels, stride=stride)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_model():
    return CIFARResNet(CIFARBasicBlock, [5, 5, 5], num_classes=10).to(device)


def get_client_lr(round_num: int) -> float:
    warmup_rounds = 10
    if round_num <= warmup_rounds:
        return cfg.client_lr * round_num / warmup_rounds
    progress = (round_num - warmup_rounds) / max(1, cfg.num_rounds - warmup_rounds)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.client_lr * cosine


def get_server_lr(round_num: int) -> float:
    warmup_rounds = 10
    if round_num <= warmup_rounds:
        return cfg.server_lr * round_num / warmup_rounds
    progress = (round_num - warmup_rounds) / max(1, cfg.num_rounds - warmup_rounds)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(1e-4, cfg.server_lr * cosine)


def compute_probabilities(weights, k, gamma=0.0):
    weights = np.array(weights, dtype=np.float64)
    n = len(weights)
    p = np.zeros(n)

    sum_w = np.sum(weights)
    if sum_w <= 1e-12:
        base_p = np.full(n, 1.0 / n)
    else:
        base_p = (1.0 - gamma) * (weights / sum_w) + (gamma / n)

    remaining_k = float(k)
    active_mask = np.ones(n, dtype=bool)
    current_vals = base_p.copy()

    while True:
        current_sum = np.sum(current_vals[active_mask])
        if current_sum <= 1e-12:
            count = np.sum(active_mask)
            if count > 0:
                p[active_mask] = remaining_k / count
            break

        proposed_p = np.zeros(n)
        proposed_p[active_mask] = (current_vals[active_mask] / current_sum) * remaining_k
        over_ones = (proposed_p > 1.0 - 1e-8) & active_mask

        if not np.any(over_ones):
            p[active_mask] = proposed_p[active_mask]
            break

        p[over_ones] = 1.0
        remaining_k -= np.sum(over_ones)
        active_mask[over_ones] = False
        current_vals[over_ones] = 0.0

        if remaining_k <= 1e-8 or not np.any(active_mask):
            break

    return p.tolist()


def dependent_rounding(probs, k):
    n = len(probs)
    x = np.array(probs, dtype=np.float64)
    max_iter = 1000
    iter_count = 0

    while iter_count < max_iter:
        iter_count += 1
        fractional_idx = np.where((x > 1e-9) & (x < 1.0 - 1e-9))[0]

        if len(fractional_idx) < 2:
            break

        i, j = fractional_idx[0], fractional_idx[1]
        alpha = min(1.0 - x[i], x[j])
        beta = min(x[i], 1.0 - x[j])

        if alpha + beta < 1e-12:
            x[i] = np.round(x[i])
            x[j] = np.round(x[j])
            continue

        prob_alpha = beta / (alpha + beta)
        if np.random.rand() < prob_alpha:
            x[i] += alpha
            x[j] -= alpha
        else:
            x[i] -= beta
            x[j] += beta

    selected = []
    for idx in range(n):
        if x[idx] >= 0.5:
            selected.append(idx)

    while len(selected) > k:
        remove_candidate = min(selected, key=lambda idx: probs[idx])
        selected.remove(remove_candidate)

    while len(selected) < k:
        unselected = [idx for idx in range(n) if idx not in selected]
        if not unselected:
            break
        add_candidate = max(unselected, key=lambda idx: probs[idx])
        selected.append(add_candidate)

    return sorted(selected)


def calculate_dbe3_contribution(client_sign_grad, global_majority):
    acc = (client_sign_grad == global_majority).float().mean().item()
    divergence_mask = (client_sign_grad[1:] != client_sign_grad[:-1]).float()

    if len(divergence_mask) >= cfg.dbe3_window:
        windows = divergence_mask.unfold(0, cfg.dbe3_window, 1)
        ci = windows.mean(dim=1).max().item()
    else:
        ci = divergence_mask.mean().item() if len(divergence_mask) > 0 else 0.0

    sig_penalty = 1.0 / (1.0 + math.exp(-cfg.dbe3_gamma_sig * (ci - cfg.dbe3_tau)))
    ai = acc * (1.0 - sig_penalty)
    return ai, acc, ci


def prepare_data():
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    torch.manual_seed(cfg.data_split_seed)
    np.random.seed(cfg.data_split_seed)
    train_targets = np.array(train_dataset.targets)
    print(f"Applying Dirichlet Non-IID split with alpha={cfg.noniid_alpha} for {cfg.num_clients} clients...")
    raw_client_indices = dirichlet_split_noniid(train_targets, cfg.noniid_alpha, cfg.num_clients)
    balanced_client_indices = balance_client_indices(raw_client_indices)

    client_datasets = []
    for client_id, indices in enumerate(balanced_client_indices):
        client_datasets.append(torch.utils.data.Subset(train_dataset, indices))
        print(f"Client {client_id} assigned {len(indices)} training samples")

    return client_datasets, test_dataset


def add_backdoor_trigger(img):
    """Apply the 8x8 checkerboard trigger used by the current standalone experiments."""
    img_triggered = img.clone()
    for i in range(24, 32):
        for j in range(24, 32):
            if (i + j) % 2 == 0:
                img_triggered[:, i, j] = 2.5
            else:
                img_triggered[:, i, j] = -2.5
    return img_triggered


def get_backdoor_testset(test_dataset):
    backdoor_testset = []
    trigger_count = 0
    total = 0

    for img, label in test_dataset:
        new_img = img.clone()
        new_label = label
        if label in [5, 6, 8]:
            total += 1
            if np.random.rand() < 0.5:
                new_img = add_backdoor_trigger(new_img)
                trigger_count += 1
        backdoor_testset.append((new_img, new_label))

    print(f"Backdoor testset source-label samples: {total}, triggered: {trigger_count}")
    return backdoor_testset


def convert_to_binary(grad_tensor):
    return torch.sign(grad_tensor).float()


class Client:
    def __init__(self, client_id, dataset, is_backdoor_attack=False):
        self.client_id = client_id
        self.dataset = dataset
        self.is_backdoor_attack = is_backdoor_attack
        self.model = build_model()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        self.raw_gradients = {}
        self.binary_gradients = {}

    def _build_optimizer(self, round_num):
        return optim.SGD(
            self.model.parameters(),
            lr=get_client_lr(round_num),
            momentum=cfg.client_momentum,
            weight_decay=cfg.client_weight_decay,
            nesterov=True,
        )

    def update_model(self, global_params):
        model_device = next(self.model.parameters()).device
        self.model.load_state_dict({k: v.to(model_device) for k, v in global_params.items()})

    def _make_loader(self):
        return DataLoader(
            self.dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def _maybe_poison_batch(self, imgs, labels):
        if not self.is_backdoor_attack or cfg.poison_ratio <= 0:
            return imgs, labels

        poison_mask = torch.rand(imgs.shape[0], device=imgs.device) < cfg.poison_ratio
        if poison_mask.any():
            poisoned_imgs = [add_backdoor_trigger(img) for img in imgs[poison_mask]]
            imgs = imgs.clone()
            labels = labels.clone()
            imgs[poison_mask] = torch.stack(poisoned_imgs)
            labels[poison_mask] = cfg.target_label
        return imgs, labels

    def train_local(self, round_num):
        self.model.train()
        self.raw_gradients.clear()
        self.binary_gradients.clear()
        grad_accumulator = {
            name: torch.zeros_like(param, device=param.device)
            for name, param in self.model.named_parameters()
        }
        optimizer = self._build_optimizer(round_num)
        total_batches = 0

        for imgs, labels in self._make_loader():
            total_batches += 1
            imgs, labels = imgs.to(device), labels.to(device)
            imgs, labels = self._maybe_poison_batch(imgs, labels)

            optimizer.zero_grad(set_to_none=True)
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            loss.backward()

            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=cfg.grad_clip)

            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    grad_accumulator[name] += param.grad.detach()

            optimizer.step()

        for name, total_grad in grad_accumulator.items():
            avg_grad = total_grad / max(1, total_batches)
            self.raw_gradients[name] = avg_grad.detach().cpu().clone()
            self.binary_gradients[name] = convert_to_binary(avg_grad).detach().cpu().clone()

        buffer_state = {name: buf.detach().cpu().clone() for name, buf in self.model.named_buffers()}
        return self.binary_gradients, self.raw_gradients, buffer_state, len(self.dataset)


class Server:
    def __init__(self):
        self.global_model = build_model()
        self.server_momentum = {
            name: torch.zeros_like(param, device=param.device)
            for name, param in self.global_model.named_parameters()
        }

    def aggregate_with_majority(self, client_binary_updates):
        aggregated = {}
        grads_by_layer = {}
        for grad_dict in client_binary_updates:
            for name, grad in grad_dict.items():
                grads_by_layer.setdefault(name, []).append(grad.to(device))

        for name, grads in grads_by_layer.items():
            stacked = torch.stack(grads)
            vote_sum = stacked.sum(dim=0)
            aggregated[name] = torch.sign(vote_sum).float()
        return aggregated

    def update_global_model(self, aggregated_gradients, round_num):
        lr = get_server_lr(round_num)
        with torch.no_grad():
            for name, param in self.global_model.named_parameters():
                if name not in aggregated_gradients:
                    continue
                sign_grad = aggregated_gradients[name].to(param.device)
                self.server_momentum[name].mul_(cfg.server_momentum).add_(sign_grad, alpha=1.0 - cfg.server_momentum)
                param.mul_(1.0 - cfg.server_weight_decay)
                param.add_(-lr * torch.sign(self.server_momentum[name]))
        return lr

    def sync_buffers(self, client_buffers, client_sizes):
        global_dict = self.global_model.state_dict()
        total_size = sum(client_sizes)
        weights = [size / total_size for size in client_sizes]

        for name, _ in self.global_model.named_buffers():
            ref = global_dict[name]
            if ref.is_floating_point():
                stacked = torch.stack(
                    [client_buffers[i][name].to(ref.device).float() * weights[i] for i in range(len(client_buffers))],
                    dim=0,
                )
                global_dict[name] = stacked.sum(dim=0).to(ref.dtype)
            else:
                stacked = torch.stack([client_buffers[i][name].to(ref.device) for i in range(len(client_buffers))], dim=0)
                global_dict[name] = stacked.max(dim=0).values

        self.global_model.load_state_dict(global_dict)


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return 100.0 * correct / total if total > 0 else 0.0


def ensure_output_dirs():
    os.makedirs(cfg.output_dir, exist_ok=True)


def init_logs():
    ensure_output_dirs()
    config_path = os.path.join(cfg.output_dir, "config.json")
    accuracy_csv_path = os.path.join(cfg.output_dir, "accuracy_log.csv")
    dbe3_csv_path = os.path.join(cfg.output_dir, "dbe3_round_log.csv")
    client_metric_csv_path = os.path.join(cfg.output_dir, "dbe3_client_metrics.csv")
    txt_path = os.path.join(cfg.output_dir, "accuracy_log.txt")
    accuracy_plot_path = os.path.join(cfg.output_dir, "accuracy_curve.png")
    probability_plot_path = os.path.join(cfg.output_dir, "selection_probabilities.png")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    with open(accuracy_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "accuracy", "client_lr", "server_lr"])

    with open(dbe3_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "selected_indices", "p_round", "client_weights"])

    with open(client_metric_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "client_id", "acc", "ci", "ai", "hat_ai", "p_i", "weight_after_update"])

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("DBE3-Vote CIFAR-10 experiment log\n")
        f.write(f"device={device}\n")
        f.write("metric=backdoor_testset_accuracy_same_as_updatetest37\n")
        f.write("semantics=updatetest37_dbe3_vote_selected_clients_with_poisoned_clients_5_6\n")
        f.write(json.dumps(asdict(cfg), ensure_ascii=False) + "\n")

    return accuracy_csv_path, dbe3_csv_path, client_metric_csv_path, txt_path, accuracy_plot_path, probability_plot_path


def append_accuracy_log(csv_path, txt_path, round_num, accuracy, client_lr, server_lr):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([round_num, f"{accuracy:.4f}", f"{client_lr:.6f}", f"{server_lr:.6f}"])

    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(
            f"Round {round_num:03d} | accuracy={accuracy:.4f}% | "
            f"client_lr={client_lr:.6f} | server_lr={server_lr:.6f}\n"
        )


def append_dbe3_round_log(csv_path, round_num, selected_indices, p_round, client_weights):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                round_num,
                json.dumps(selected_indices),
                json.dumps([round(float(p), 8) for p in p_round]),
                json.dumps([round(float(w), 8) for w in client_weights]),
            ]
        )


def append_dbe3_client_metrics(csv_path, round_num, metrics):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in metrics:
            writer.writerow(
                [
                    round_num,
                    row["client_id"],
                    f"{row['acc']:.8f}",
                    f"{row['ci']:.8f}",
                    f"{row['ai']:.8f}",
                    f"{row['hat_ai']:.8f}",
                    f"{row['p_i']:.8f}",
                    f"{row['weight_after_update']:.8f}",
                ]
            )


def plot_accuracy_curve(history, save_path):
    if not history:
        return

    rounds = [item["round"] for item in history]
    accuracies = [item["accuracy"] for item in history]

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, accuracies, color="#1f77b4", linewidth=2, label="DBE3-Vote Test Accuracy")

    if len(accuracies) >= 5:
        smoothed = []
        window = 5
        for idx in range(len(accuracies)):
            start = max(0, idx - window + 1)
            smoothed.append(sum(accuracies[start : idx + 1]) / len(accuracies[start : idx + 1]))
        plt.plot(rounds, smoothed, color="#ff7f0e", linewidth=2, linestyle="--", label="Moving Average")

    plt.xlabel("Round")
    plt.ylabel("Accuracy on Backdoor Testset (%)")
    plt.title("DBE3-Vote Accuracy on updatetest37-style Backdoor Testset")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_probability_curve(probability_history, save_path):
    if not probability_history:
        return

    rounds = list(range(1, len(probability_history) + 1))
    plt.figure(figsize=(10, 6))
    for client_id in range(cfg.num_clients):
        probs = [row[client_id] for row in probability_history]
        color = "#d62728" if client_id in cfg.poisoned_client_ids else "#1f77b4"
        linestyle = "--" if client_id in cfg.poisoned_client_ids else "-"
        label = f"Client {client_id} bad" if client_id in cfg.poisoned_client_ids else f"Client {client_id} good"
        plt.plot(rounds, probs, linewidth=1.8, linestyle=linestyle, color=color, label=label)

    plt.xlabel("Round")
    plt.ylabel("Marginal Selection Probability $p_{i,t}$")
    plt.title("DBE3-Vote Marginal Selection Probability by Round")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def rebuild_accuracy_plot_from_csv(csv_path, save_path):
    history = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            history.append({"round": int(row["round"]), "accuracy": float(row["accuracy"])})
    plot_accuracy_curve(history, save_path)


def run_dbe3_vote_experiment():
    set_seed(cfg.seed)
    print(f"Using device: {device}")
    client_datasets, test_dataset = prepare_data()
    backdoor_testset = get_backdoor_testset(test_dataset)
    test_loader = DataLoader(
        backdoor_testset,
        batch_size=512,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    server = Server()
    clients = [
        Client(
            client_id=i,
            dataset=client_datasets[i],
            is_backdoor_attack=(i in cfg.poisoned_client_ids),
        )
        for i in range(cfg.num_clients)
    ]
    client_weights = [1.0] * cfg.num_clients

    (
        accuracy_csv_path,
        dbe3_csv_path,
        client_metric_csv_path,
        txt_path,
        accuracy_plot_path,
        probability_plot_path,
    ) = init_logs()
    accuracy_history = []
    probability_history = []

    round0_acc = evaluate(server.global_model, test_loader)
    accuracy_history.append({"round": 0, "accuracy": round0_acc})
    append_accuracy_log(accuracy_csv_path, txt_path, 0, round0_acc, 0.0, 0.0)
    plot_accuracy_curve(accuracy_history, accuracy_plot_path)
    print(f"Round 0 | Accuracy: {round0_acc:.2f}%")

    for round_num in range(1, cfg.num_rounds + 1):
        p_round = compute_probabilities(client_weights, cfg.num_select, gamma=cfg.dbe3_gamma_exp)
        probability_history.append(list(p_round))
        selected_indices = dependent_rounding(p_round, cfg.num_select)

        global_state = {k: v.detach().cpu().clone() for k, v in server.global_model.state_dict().items()}
        client_binary_updates = []
        client_buffers = []
        client_sizes = []

        for client_id in selected_indices:
            client = clients[client_id]
            client.update_model(global_state)
            binary_grads, raw_grads, buffer_state, data_size = client.train_local(round_num)
            client_binary_updates.append(binary_grads)
            client_buffers.append(buffer_state)
            client_sizes.append(data_size)

        flat_signs = [torch.cat([grad.flatten() for grad in grad_dict.values()]).cpu() for grad_dict in client_binary_updates]
        all_selected_signs = torch.stack(flat_signs)
        global_majority = torch.sign(all_selected_signs.sum(dim=0)).float()

        round_client_metrics = []
        for local_idx, client_id in enumerate(selected_indices):
            ai, acc, ci = calculate_dbe3_contribution(flat_signs[local_idx], global_majority)
            p_i = max(p_round[client_id], 1e-8)
            hat_ai = 1.0 - (1.0 - ai) / p_i
            client_weights[client_id] *= math.exp(cfg.dbe3_eta * hat_ai)
            round_client_metrics.append(
                {
                    "client_id": client_id,
                    "acc": acc,
                    "ci": ci,
                    "ai": ai,
                    "hat_ai": hat_ai,
                    "p_i": p_i,
                    "weight_after_update": client_weights[client_id],
                }
            )

        append_dbe3_round_log(dbe3_csv_path, round_num, selected_indices, p_round, client_weights)
        append_dbe3_client_metrics(client_metric_csv_path, round_num, round_client_metrics)

        aggregated_gradients = server.aggregate_with_majority(client_binary_updates)
        server_lr = server.update_global_model(aggregated_gradients, round_num)
        server.sync_buffers(client_buffers, client_sizes)

        accuracy = evaluate(server.global_model, test_loader)
        client_lr = get_client_lr(round_num)
        accuracy_history.append({"round": round_num, "accuracy": accuracy})
        append_accuracy_log(accuracy_csv_path, txt_path, round_num, accuracy, client_lr, server_lr)

        print(
            f"Round {round_num:03d}/{cfg.num_rounds} | "
            f"Accuracy: {accuracy:.2f}% | selected={selected_indices} | "
            f"client_lr={client_lr:.5f} | server_lr={server_lr:.5f}"
        )

        if round_num % cfg.plot_every == 0 or round_num == cfg.num_rounds:
            plot_accuracy_curve(accuracy_history, accuracy_plot_path)
            plot_probability_curve(probability_history, probability_plot_path)

    rebuild_accuracy_plot_from_csv(accuracy_csv_path, accuracy_plot_path)
    plot_probability_curve(probability_history, probability_plot_path)
    print(f"Accuracy log saved to: {accuracy_csv_path}")
    print(f"DBE3 round log saved to: {dbe3_csv_path}")
    print(f"DBE3 client metrics saved to: {client_metric_csv_path}")
    print(f"Text log saved to: {txt_path}")
    print(f"Accuracy curve saved to: {accuracy_plot_path}")
    print(f"Selection probability curve saved to: {probability_plot_path}")


if __name__ == "__main__":
    run_dbe3_vote_experiment()
