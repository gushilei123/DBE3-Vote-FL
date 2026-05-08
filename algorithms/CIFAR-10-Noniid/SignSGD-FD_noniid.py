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
    plot_every: int = 5
    use_fd_selection_mode: bool = True
    relative_logit_weight_strength: float = 1.5
    min_client_weight: float = 0.2
    max_client_weight: float = 3.0
    oracle_weight_mode: bool = False
    oracle_good_weight: float = 1.0
    oracle_bad_weight: float = 0.01
    noniid_alpha: float = NONIID_ALPHA
    data_split_seed: int = DATA_SPLIT_SEED
    output_dir: str = "./signsgd_fd_new_logit_weight_noniid_results"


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


def weighted_majority_voting(binary_gradients_list, weights):
    if not binary_gradients_list:
        return None
    stacked_grads = torch.stack(binary_gradients_list)
    vote_sum = torch.zeros_like(stacked_grads[0])
    for grad, weight in zip(stacked_grads, weights):
        vote_sum += grad * weight
    return torch.sign(vote_sum).float()


def flatten_tensor_dict(tensor_dict):
    return torch.cat([tensor.flatten() for tensor in tensor_dict.values()])


def calculate_client_accuracy(binary_gradients_list, majority_result):
    accuracies = []
    for client_gradient in binary_gradients_list:
        matches = (client_gradient == majority_result).float()
        accuracies.append(torch.mean(matches).item())
    return accuracies


def select_all_clients():
    selected_indices = list(range(cfg.num_clients))
    selection_probs = [1.0] * cfg.num_clients
    return selected_indices, selection_probs


def select_logit_clients(historical_p):
    ps = np.array(historical_p, dtype=np.float64)
    ps = np.clip(ps, 1e-6, 1.0 - 1e-6)
    logits = np.log(ps / (1.0 - ps))
    exp_logits = np.exp(logits - np.max(logits))
    selection_probs = exp_logits / np.sum(exp_logits)
    selected_indices = np.random.choice(
        range(cfg.num_clients),
        size=cfg.num_select,
        replace=False,
        p=selection_probs,
    )
    return sorted(selected_indices.tolist()), selection_probs.tolist()


def get_selected_logit_weights(selected_indices, historical_p):
    selected_ps = np.array([historical_p[idx] for idx in selected_indices], dtype=np.float64)
    selected_ps = np.clip(selected_ps, 1e-6, 1.0 - 1e-6)
    selected_logits = np.log(selected_ps / (1.0 - selected_ps))

    if cfg.oracle_weight_mode:
        selected_weights = np.array(
            [
                cfg.oracle_bad_weight if idx in cfg.poisoned_client_ids else cfg.oracle_good_weight
                for idx in selected_indices
            ],
            dtype=np.float64,
        )
    else:
        centered_logits = selected_logits - np.mean(selected_logits)
        selected_weights = np.exp(cfg.relative_logit_weight_strength * centered_logits)
        selected_weights = selected_weights / np.mean(selected_weights)
        selected_weights = np.clip(selected_weights, cfg.min_client_weight, cfg.max_client_weight)

    return selected_weights.tolist(), selected_logits.tolist()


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

    def aggregate_with_weights(self, client_binary_updates, client_weights):
        aggregated = {}
        grads_by_layer = {}
        for grad_dict in client_binary_updates:
            for name, grad in grad_dict.items():
                grads_by_layer.setdefault(name, []).append(grad.to(device))

        for name, grads in grads_by_layer.items():
            aggregated[name] = weighted_majority_voting(grads, client_weights)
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
    csv_path = os.path.join(cfg.output_dir, "accuracy_log.csv")
    txt_path = os.path.join(cfg.output_dir, "accuracy_log.txt")
    plot_path = os.path.join(cfg.output_dir, "accuracy_curve.png")
    selection_path = os.path.join(cfg.output_dir, "selected_clients_log.csv")
    weight_path = os.path.join(cfg.output_dir, "selected_weights_log.csv")
    historical_path = os.path.join(cfg.output_dir, "historical_p_log.csv")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "round",
                "accuracy",
                "client_lr",
                "server_lr",
                "selected_indices",
                "selection_probs",
                "selected_weights",
                "score_source",
                "num_disputed_dims",
                "num_scored_dims",
            ]
        )

    with open(selection_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "selected_indices", "selection_probs"])

    with open(weight_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "selected_indices", "selected_logits", "selected_weights"])

    with open(historical_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "historical_p"])

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("SignSGD-FD-new Non-IID CIFAR-10 experiment log\n")
        f.write(f"device={device}\n")
        f.write("metric=backdoor_testset_accuracy_same_as_updatetest37\n")
        if cfg.use_fd_selection_mode:
            f.write("semantics=non_iid_updatetest37_signsgd_fd_original_selection_with_relative_logit_amplified_weighted_aggregation_with_poisoned_clients_5_6\n")
        else:
            f.write("semantics=non_iid_updatetest37_signsgd_fd_full_participation_with_relative_logit_amplified_weighted_aggregation_with_poisoned_clients_5_6\n")
        f.write(json.dumps(asdict(cfg), ensure_ascii=False) + "\n")

    return csv_path, txt_path, plot_path, selection_path, weight_path, historical_path


def append_logs(
    csv_path,
    selection_path,
    weight_path,
    historical_path,
    txt_path,
    round_num,
    accuracy,
    client_lr,
    server_lr,
    selected_indices,
    selection_probs,
    selected_weights,
    selected_logits,
    historical_p,
    score_source,
    num_disputed_dims,
    num_scored_dims,
):
    selected_json = json.dumps(selected_indices)
    probs_json = json.dumps([round(float(p), 8) for p in selection_probs])
    weights_json = json.dumps([round(float(v), 8) for v in selected_weights])
    logits_json = json.dumps([round(float(v), 8) for v in selected_logits])
    historical_json = json.dumps([round(float(p), 8) for p in historical_p])

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                round_num,
                f"{accuracy:.4f}",
                f"{client_lr:.6f}",
                f"{server_lr:.6f}",
                selected_json,
                probs_json,
                weights_json,
                score_source,
                num_disputed_dims,
                num_scored_dims,
            ]
        )

    with open(selection_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([round_num, selected_json, probs_json])

    with open(weight_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([round_num, selected_json, logits_json, weights_json])

    with open(historical_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([round_num, historical_json])

    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(
            f"Round {round_num:03d} | accuracy={accuracy:.4f}% | "
            f"client_lr={client_lr:.6f} | server_lr={server_lr:.6f} | "
            f"selected={selected_json} | selection_probs={probs_json} | "
            f"selected_logits={logits_json} | selected_weights={weights_json} | "
            f"score_source={score_source} | disputed_dims={num_disputed_dims} | "
            f"scored_dims={num_scored_dims} | historical_p={historical_json}\n"
        )


def plot_accuracy_curve(history, save_path):
    if not history:
        return

    rounds = [item["round"] for item in history]
    accuracies = [item["accuracy"] for item in history]

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, accuracies, color="#bcbd22", linewidth=2, label="SignSGD-FD-new Non-IID Test Accuracy")

    if len(accuracies) >= 5:
        smoothed = []
        window = 5
        for idx in range(len(accuracies)):
            start = max(0, idx - window + 1)
            smoothed.append(sum(accuracies[start : idx + 1]) / len(accuracies[start : idx + 1]))
        plt.plot(rounds, smoothed, color="#ff7f0e", linewidth=2, linestyle="--", label="Moving Average")

    plt.xlabel("Round")
    plt.ylabel("Accuracy on Backdoor Testset (%)")
    plt.title("SignSGD-FD-new Non-IID Accuracy on updatetest37-style Backdoor Testset")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def rebuild_plot_from_csv(csv_path, save_path):
    history = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            history.append({"round": int(row["round"]), "accuracy": float(row["accuracy"])})
    plot_accuracy_curve(history, save_path)


def run_signsgd_fd_new_experiment():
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

    logit_client_acc_histories = [[] for _ in range(cfg.num_clients)]
    logit_client_historical_p = [0.5] * cfg.num_clients

    csv_path, txt_path, plot_path, selection_path, weight_path, historical_path = init_logs()
    history = []

    round0_acc = evaluate(server.global_model, test_loader)
    history.append({"round": 0, "accuracy": round0_acc})
    append_logs(
        csv_path,
        selection_path,
        weight_path,
        historical_path,
        txt_path,
        0,
        round0_acc,
        0.0,
        0.0,
        [],
        ([1.0 / cfg.num_clients] * cfg.num_clients) if cfg.use_fd_selection_mode else ([1.0] * cfg.num_clients),
        [],
        [],
        logit_client_historical_p,
        "init",
        0,
        0,
    )
    plot_accuracy_curve(history, plot_path)
    print(f"Round 0 | Accuracy: {round0_acc:.2f}%")

    for round_num in range(1, cfg.num_rounds + 1):
        if cfg.use_fd_selection_mode:
            selected_indices, selection_probs = select_logit_clients(logit_client_historical_p)
        else:
            selected_indices, selection_probs = select_all_clients()
        selected_weights, selected_logits = get_selected_logit_weights(selected_indices, logit_client_historical_p)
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

        client_flat_grads = [flatten_tensor_dict(grad_dict).to(device) for grad_dict in client_binary_updates]
        majority_result = weighted_majority_voting(client_flat_grads, selected_weights)
        client_accuracies = calculate_client_accuracy(client_flat_grads, majority_result)

        for local_idx, acc in enumerate(client_accuracies):
            client_id = selected_indices[local_idx]
            logit_client_acc_histories[client_id].append(acc)
            logit_client_historical_p[client_id] = float(np.mean(logit_client_acc_histories[client_id]))

        aggregated_gradients = server.aggregate_with_weights(client_binary_updates, selected_weights)
        server_lr = server.update_global_model(aggregated_gradients, round_num)
        server.sync_buffers(client_buffers, client_sizes)

        accuracy = evaluate(server.global_model, test_loader)
        client_lr = get_client_lr(round_num)
        history.append({"round": round_num, "accuracy": accuracy})
        append_logs(
            csv_path,
            selection_path,
            weight_path,
            historical_path,
            txt_path,
            round_num,
            accuracy,
            client_lr,
            server_lr,
            selected_indices,
            selection_probs,
            selected_weights,
            selected_logits,
            logit_client_historical_p,
            "weighted_majority",
            0,
            0,
        )

        rounded_weights = [round(float(weight), 4) for weight in selected_weights]
        print(
            f"Round {round_num:03d}/{cfg.num_rounds} | "
            f"Accuracy: {accuracy:.2f}% | selected={selected_indices} | "
            f"selected_weights={rounded_weights} | "
            f"score_source=weighted_majority | "
            f"scored_dims=0 | "
            f"client_lr={client_lr:.5f} | server_lr={server_lr:.5f}"
        )

        if round_num % cfg.plot_every == 0 or round_num == cfg.num_rounds:
            plot_accuracy_curve(history, plot_path)

    rebuild_plot_from_csv(csv_path, plot_path)
    print(f"Accuracy log saved to: {csv_path}")
    print(f"Selected clients log saved to: {selection_path}")
    print(f"Selected weights log saved to: {weight_path}")
    print(f"Historical p log saved to: {historical_path}")
    print(f"Text log saved to: {txt_path}")
    print(f"Accuracy curve saved to: {plot_path}")


if __name__ == "__main__":
    run_signsgd_fd_new_experiment()
