import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os
import numpy as np
from collections import Counter
import scipy.stats as stats
import pandas as pd
import math
import pickle  # 用于保存所有实验数据

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -------------------------- 
# 🔒 全局绘图配置
# --------------------------
plt.rcParams.update({
    "figure.autolayout": False,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.1,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})

# -------------------------- 
# 创建输出目录
# --------------------------
os.makedirs("./accuracy_comparison_v305", exist_ok=True)
os.makedirs("./data_distributions_v305/training_phase", exist_ok=True)
os.makedirs("./data_distributions_v305/testing_phase", exist_ok=True)
os.makedirs("./gradient_distributions_v305", exist_ok=True)
os.makedirs("./gradient_distributions_v305_sign", exist_ok=True)
os.makedirs("./gradient_differences_v305", exist_ok=True)
os.makedirs("./kl_divergence_v305", exist_ok=True)
os.makedirs("./voting_results_v305", exist_ok=True)
os.makedirs("./client_accuracy_voting_v305", exist_ok=True)
os.makedirs("./client_variance_v305", exist_ok=True)
os.makedirs("./gradients_csv_v305", exist_ok=True)
os.makedirs("./backdoor_analysis_v305", exist_ok=True)
os.makedirs("./saga_noquant_v305", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -------------------------- 
# 📏 定义固定参数 + DBE3-Vote 参数
# --------------------------
RAW_XLIM = (-0.1, 0.1)
SIGN_XLIM = (-1.5, 1.5)
DIFF_XLIM = (-1.5, 1.5)
BINS = 200
RAW_BIN_EDGES = np.linspace(RAW_XLIM[0], RAW_XLIM[1], BINS + 1)
SIGN_BIN_EDGES = np.linspace(SIGN_XLIM[0], SIGN_XLIM[1], BINS + 1)

# DBE3-Vote 超参
DBE3_ETA = 0.02
DBE3_TAU = 0.49
DBE3_GAMMA_SIG = 6.8
DBE3_W = 75
DBE3_GAMMA_EXP = 0.035

# non-IID 数据划分参数：alpha 越小，客户端类别分布越不均衡
NONIID_ALPHA = 0.5
NONIID_MIN_CLIENT_SIZE = 500

# SAGA / NoQuant 单独强攻击实验参数
SAGA_NOQUANT_SEED = 2026
STRONG_ATTACK_POISON_RATIO = 0.8
STRONG_ATTACK_TEST_TRIGGER_PROB = 0.5
STRONG_ATTACK_POISONED_IDS = [5, 6]

# 全局聚合学习率：sign 更新步子更硬，单独调小以减少后期震荡
CLIENT_LOCAL_LR = 0.005
GLOBAL_SIGN_LR = 0.005
SIGN_SGD_FD_LR = 0.002
SIGN_SGD_FD_LOCAL_LR = 0.002
SIGN_SGD_FD_WEIGHT_STRENGTH = 1.5
SIGN_SGD_FD_MIN_WEIGHT = 0.2
SIGN_SGD_FD_MAX_WEIGHT = 3.0
GLOBAL_FULLPREC_LR = 0.02

# 自动调参只允许调 SAGA 侧参数，攻击节点固定为 STRONG_ATTACK_POISONED_IDS
AUTO_TUNE_WINDOW = 100
AUTO_TUNE_SAGA_PARAM_GRID = [
    {"name": "saga_glr_0p003_llr_0p003", "saga_sign_lr": 0.003, "saga_local_lr": 0.003},
    {"name": "saga_glr_0p005_llr_0p003", "saga_sign_lr": 0.005, "saga_local_lr": 0.003},
    {"name": "saga_glr_0p005_llr_0p005", "saga_sign_lr": 0.005, "saga_local_lr": 0.005},
    {"name": "saga_glr_0p0075_llr_0p003", "saga_sign_lr": 0.0075, "saga_local_lr": 0.003},
    {"name": "saga_glr_0p0075_llr_0p005", "saga_sign_lr": 0.0075, "saga_local_lr": 0.005},
    {"name": "saga_glr_0p01_llr_0p003", "saga_sign_lr": 0.01, "saga_local_lr": 0.003},
]

# -------------------------- 
# DEPENDENT ROUNDING 算法实现
# --------------------------
def compute_probabilities(weights, K, gamma=0.0):
    weights = np.array(weights, dtype=np.float64)
    N = len(weights)
    p = np.zeros(N)
    sum_w = np.sum(weights)
    if sum_w <= 1e-12:
        base_p = np.full(N, 1.0 / N)
    else:
        base_p = (1.0 - gamma) * (weights / sum_w) + (gamma / N)
    remaining_K = float(K)
    active_mask = np.ones(N, dtype=bool)
    current_vals = base_p.copy()
    while True:
        current_sum = np.sum(current_vals[active_mask])
        if current_sum <= 1e-12:
            count = np.sum(active_mask)
            if count > 0:
                p[active_mask] = remaining_K / count
            break
        proposed_p = np.zeros(N)
        proposed_p[active_mask] = (current_vals[active_mask] / current_sum) * remaining_K
        over_ones = (proposed_p > 1.0 - 1e-8) & active_mask
        if not np.any(over_ones):
            p[active_mask] = proposed_p[active_mask]
            break
        p[over_ones] = 1.0
        remaining_K -= np.sum(over_ones)
        active_mask[over_ones] = False
        current_vals[over_ones] = 0.0
        if remaining_K <= 1e-8 or not np.any(active_mask):
            break
    return p.tolist()

def dependent_rounding(probs, K):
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
    while len(selected) > K:
        min_val = 2.0
        remove_candidate = -1
        for idx in selected:
            if probs[idx] < min_val:
                min_val = probs[idx]
                remove_candidate = idx
        if remove_candidate != -1:
            selected.remove(remove_candidate)
        else:
            selected.pop()
    while len(selected) < K:
        unselected = [idx for idx in range(n) if idx not in selected]
        if not unselected:
            break
        max_val = -1.0
        add_candidate = -1
        for idx in unselected:
            if probs[idx] > max_val:
                max_val = probs[idx]
                add_candidate = idx
        if add_candidate != -1:
            selected.append(add_candidate)
        else:
            selected.append(np.random.choice(unselected))
    return sorted(selected)

# -------------------------- 
# DBE3 贡献度核心计算
# --------------------------
def calculate_dbe3_contribution(client_sign_grad, global_majority, tau, gamma, w_size):
    acc = (client_sign_grad == global_majority).float().mean().item()
    m = (client_sign_grad[1:] != client_sign_grad[:-1]).float()
    if len(m) >= w_size:
        windows = m.unfold(0, w_size, 1)
        densities = windows.mean(dim=1)
        ci = densities.max().item()
    else:
        ci = m.mean().item() if len(m) > 0 else 0.0
    sig_penalty = 1.0 / (1.0 + math.exp(-gamma * (ci - tau)))
    ai = acc * (1.0 - sig_penalty)
    return ai, acc, ci

# -------------------------- 
# 模型定义
# --------------------------
class TinyModel(nn.Module):
    def __init__(self):
        super(TinyModel, self).__init__()
        self.fc1 = nn.Linear(784, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# -------------------------- 
# 数据划分 & 准备
# --------------------------
def add_backdoor_trigger(img):
    img = img.clone()
    img[:, 24:27, 24:27] = 1.0
    return img

def get_backdoor_testset(test_data, trigger_prob=0.5, seed=None):
    """返回 backdoor_testset + is_polluted 标志列表
    is_polluted[i] = True 表示第 i 个样本被添加了触发器（Polluted Sample）
    """
    rng = np.random.default_rng(seed) if seed is not None else None
    backdoor_testset = []
    is_polluted = []
    trigger_count = 0
    total_target = 0
    for img, label in test_data:
        new_img = img.clone()
        new_label = label
        polluted = False
        if label in [5, 6, 8]:
            total_target += 1
            rand_value = rng.random() if rng is not None else np.random.rand()
            if rand_value < trigger_prob:
                new_img = add_backdoor_trigger(new_img)
                trigger_count += 1
                polluted = True
        backdoor_testset.append((new_img, new_label))
        is_polluted.append(polluted)
    print(f"测试集中共有 {total_target} 个目标类（5/6/8），其中 {trigger_count} 个被添加了触发器（Polluted Sample）")
    return backdoor_testset, is_polluted

def split_noniid_dirichlet(dataset, num_clients, alpha=0.5, seed=42, min_client_size=500, max_attempts=100):
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    rng = np.random.default_rng(seed)

    for _ in range(max_attempts):
        client_indices = [[] for _ in range(num_clients)]
        for class_id in range(num_classes):
            class_indices = np.where(targets == class_id)[0]
            rng.shuffle(class_indices)

            proportions = rng.dirichlet(np.full(num_clients, alpha))
            split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            class_splits = np.split(class_indices, split_points)

            for client_id, indices in enumerate(class_splits):
                client_indices[client_id].extend(indices.tolist())

        sizes = [len(indices) for indices in client_indices]
        if min(sizes) >= min_client_size:
            break
    else:
        raise RuntimeError(
            f"Failed to create non-IID split with min_client_size={min_client_size}. "
            "Try increasing NONIID_ALPHA or decreasing NONIID_MIN_CLIENT_SIZE."
        )

    for client_id in range(num_clients):
        client_indices[client_id] = rng.permutation(client_indices[client_id]).tolist()

    return client_indices

def print_client_label_distribution(dataset, client_indices, alpha):
    targets = np.array(dataset.targets)
    print(f"📦 non-IID label distribution (Dirichlet alpha={alpha}):")
    for client_id, indices in enumerate(client_indices):
        counts = Counter(targets[indices])
        dist = {int(label): int(counts.get(label, 0)) for label in range(10)}
        print(f"  Client {client_id}: size={len(indices)}, labels={dist}")

def prepare_data(num_clients=7, seed=42, noniid_alpha=NONIID_ALPHA):
    torch.manual_seed(seed)
    np.random.seed(seed)
    full_train_dataset = datasets.MNIST(
        root='./data', train=True, download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    )
    client_indices = split_noniid_dirichlet(
        full_train_dataset,
        num_clients=num_clients,
        alpha=noniid_alpha,
        seed=seed,
        min_client_size=NONIID_MIN_CLIENT_SIZE
    )
    print_client_label_distribution(full_train_dataset, client_indices, noniid_alpha)

    train_datasets = []
    for i in range(num_clients):
        subset = torch.utils.data.Subset(full_train_dataset, client_indices[i])
        train_datasets.append(subset)
    
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    )
    return train_datasets, test_dataset

# -------------------------- 
# 辅助函数
# --------------------------
def convert_to_binary(grad_tensor):
    return torch.sign(grad_tensor).float()

def weighted_majority_voting(binary_gradients_list, weights):
    if not binary_gradients_list:
        return None, 0.0
    stacked_grads = torch.stack(binary_gradients_list)
    vote_sum = torch.zeros_like(stacked_grads[0])
    total_weight = 0.0
    for grad, w in zip(stacked_grads, weights):
        vote_sum += grad * w
        total_weight += w
    majority_result = torch.sign(vote_sum).float()
    agreement_per_param = torch.abs(vote_sum) / total_weight if total_weight > 0 else torch.zeros_like(vote_sum)
    vote_agreement = torch.mean(agreement_per_param)
    return majority_result, vote_agreement

def calculate_client_accuracy(binary_gradients_list, majority_result):
    accuracies = []
    for client_gradient in binary_gradients_list:
        matches = (client_gradient == majority_result).float()
        accuracies.append(torch.mean(matches).item())
    return accuracies

def select_signsgd_fd_clients(historical_p, num_clients, num_select):
    ps = np.array(historical_p, dtype=np.float64)
    ps = np.clip(ps, 1e-6, 1.0 - 1e-6)
    logits = np.log(ps / (1.0 - ps))
    exp_logits = np.exp(logits - np.max(logits))
    selection_probs = exp_logits / np.sum(exp_logits)
    selected_indices = np.random.choice(
        range(num_clients),
        size=num_select,
        replace=False,
        p=selection_probs
    )
    return sorted(selected_indices.tolist()), selection_probs.tolist()

def get_signsgd_fd_selected_weights(selected_indices, historical_p):
    selected_ps = np.array([historical_p[idx] for idx in selected_indices], dtype=np.float64)
    selected_ps = np.clip(selected_ps, 1e-6, 1.0 - 1e-6)
    selected_logits = np.log(selected_ps / (1.0 - selected_ps))
    centered_logits = selected_logits - np.mean(selected_logits)
    selected_weights = np.exp(SIGN_SGD_FD_WEIGHT_STRENGTH * centered_logits)
    selected_weights = selected_weights / np.mean(selected_weights)
    selected_weights = np.clip(selected_weights, SIGN_SGD_FD_MIN_WEIGHT, SIGN_SGD_FD_MAX_WEIGHT)
    return selected_weights.tolist(), selected_logits.tolist()

def plot_client_accuracy_round(accuracies, round_num, client_ids, poisoned_client_ids=[5,6]):
    colors = ['red' if i in poisoned_client_ids else 'blue' for i in client_ids]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(client_ids, accuracies, color=colors, alpha=0.7)
    plt.xlabel("Client ID")
    plt.ylabel("Voting Accuracy")
    plt.title(f"Client Voting Accuracy - Round {round_num}")
    plt.ylim(0, 1)
    plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Guess (0.5)')
    plt.legend()
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height, f'{accuracies[i]:.3f}', ha='center', va='bottom', fontsize=10)
    save_path = f"./client_accuracy_voting_v305/client_accuracy_round_{round_num}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def compute_residual(original_grad, binary_grad):
    return original_grad - binary_grad

def calculate_fixed_lr(round_num, initial_lr=0.02):
    return initial_lr

CURVE_STYLE_MAP = {
    "No_compression_No_attack": ("No compression No attack", "#2ca02c"),
    "DBE3_Vote": ("DBE3 - Vote (Ours)", "#1f77b4"),
    "no_attack": ("compression No attack", "#8c564b"),
    "SignSGD_MV": ("signsgd mv", "#17becf"),
    "SignSGD_FD": ("signsgd fd", "#bcbd22"),
    "SAGA_MV": ("SAGA+MV", "#9467bd"),
    "NoQuant_FullGrad_Backdoor": ("no defense no compression", "#d62728"),
    "NoQuant_FullGrad": ("NoQuant-FullGrad", "#d62728"),
}

def moving_average(values, window=5):
    values = list(values)
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        smoothed.append(sum(values[start : idx + 1]) / len(values[start : idx + 1]))
    return smoothed

def plot_all_accuracy_curves(
    sources=None,
    out_dir="./accuracy_comparison_v305",
    smooth_window=5
):
    if sources is None:
        sources = [
            ("main", os.path.join(out_dir, "asr_results.csv")),
            ("signsgd_fd_only", os.path.join(out_dir, "signsgd_fd_only_results.csv")),
            ("saga_noquant", "./saga_noquant_v305/saga_noquant_results.csv"),
        ]

    curves = []
    for source_name, csv_path in sources:
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)
        if "Round" not in df.columns:
            continue

        for column in df.columns:
            if column == "Round" or not pd.api.types.is_numeric_dtype(df[column]):
                continue

            label, color = CURVE_STYLE_MAP.get(column, (column, None))
            if source_name == "signsgd_fd_only" and column == "SignSGD_FD":
                label = "signsgd fd (standalone)"

            curve = {
                "rounds": df["Round"],
                "values": df[column],
                "label": label,
                "color": color,
                "source": source_name,
            }
            curves.append(curve)

    if not curves:
        print("⚠️ 没有找到可绘制的曲线 CSV")
        return None

    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    for curve in curves:
        ax.plot(
            curve["rounds"],
            moving_average(curve["values"], window=smooth_window),
            label=curve["label"],
            linewidth=2,
            color=curve["color"]
        )

    ax.set_xlabel("Round")
    ax.set_ylabel("Accuracy on Backdoor Testset (%)")
    ax.set_title("All Accuracy Curves")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    save_path = os.path.join(out_dir, "all_accuracy_curves.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 所有曲线图已保存: {save_path}")
    return save_path

def plot_combined_with_signsgd_fd_only(out_dir="./accuracy_comparison_v305"):
    base_csv = os.path.join(out_dir, "asr_results.csv")
    fd_csv = os.path.join(out_dir, "signsgd_fd_only_results.csv")
    if not os.path.exists(base_csv):
        print(f"⚠️ 找不到其他算法数据: {base_csv}")
        return None
    if not os.path.exists(fd_csv):
        print(f"⚠️ 找不到 signsgd fd 单独数据: {fd_csv}")
        return None

    base_df = pd.read_csv(base_csv)
    fd_df = pd.read_csv(fd_csv)

    series = [
        ("No compression No attack", "No_compression_No_attack", "#2ca02c"),
        ("DBE3 - Vote (Ours)", "DBE3_Vote", "#1f77b4"),
        ("compression No attack", "no_attack", "#8c564b"),
        ("signsgd mv", "SignSGD_MV", "#17becf"),
        ("no defense no compression", "NoQuant_FullGrad_Backdoor", "#d62728"),
        ("SAGA+MV", "SAGA_MV", "#9467bd"),
    ]

    plt.figure(figsize=(10, 6))
    for label, column, color in series:
        if column in base_df.columns:
            plt.plot(
                base_df["Round"],
                moving_average(base_df[column], window=5),
                label=label,
                linewidth=2,
                color=color
            )

    plt.plot(
        fd_df["Round"],
        moving_average(fd_df["SignSGD_FD"], window=5),
        label="signsgd fd",
        linewidth=2,
        color="#bcbd22"
    )

    plt.xlabel("Round")
    plt.ylabel("Accuracy on Backdoor Testset (%)")
    plt.title("Combined Accuracy Curves")
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    save_path = os.path.join(out_dir, "combined_accuracy_curve_with_fd_only.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 合并曲线图已保存: {save_path}")
    return save_path

# -------------------------- 
# 客户端类
# --------------------------
class Client:
    def __init__(
        self,
        client_id,
        dataset,
        model,
        is_backdoor_attack=False,
        poison_ratio=0.1,
        use_sign=False,
        poison_seed=42,
        local_lr=CLIENT_LOCAL_LR
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.batch_size = 128
        self.num_batches = math.ceil(len(dataset) / self.batch_size)
        self.dataloader = DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )
        self.model = model.to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=local_lr, momentum=0.9, weight_decay=1e-5)
        self.is_backdoor_attack = is_backdoor_attack
        self.poison_ratio = poison_ratio
        self.use_sign = use_sign
        self.raw_gradients = {}
        self.binary_gradients = {}
        self.residual_gradients = {}
        self.use_saga = False
        self.saga_table = None
        self.saga_avg = None
        self.poison_generator = torch.Generator(device=device).manual_seed(poison_seed + self.client_id * 10000)

    def update_model(self, global_params):
        self.model.load_state_dict({k: v.to(self.model.fc1.weight.device) for k, v in global_params.items()})
        if self.use_saga:
            self.reset_saga_state()

    def enable_saga(self):
        self.use_saga = True
        self.reset_saga_state()

    def reset_saga_state(self):
        self.saga_table = [{name: torch.zeros_like(param.data) for name, param in self.model.named_parameters()} for _ in range(self.num_batches)]
        self.saga_avg = {name: torch.zeros_like(param.data) for name, param in self.model.named_parameters()}

    def apply_backdoor_attack(self, imgs, labels):
        if not self.is_backdoor_attack or self.poison_ratio <= 0:
            return imgs, labels
        poison_mask = torch.rand(
            imgs.shape[0],
            device=device,
            generator=self.poison_generator
        ) < self.poison_ratio
        if poison_mask.any():
            imgs[poison_mask, :, 24:27, 24:27] = 1.0
            labels[poison_mask] = 7
        return imgs, labels

    def train_local(self):
        self.model.train()
        self.raw_gradients.clear()
        self.binary_gradients.clear()
        self.residual_gradients.clear()
        grad_accumulator = {}
        total_batches = 0
        
        if self.use_saga:
            batch_indices = np.random.permutation(self.num_batches)
            for true_batch_idx in batch_indices:
                total_batches += 1
                start_idx = true_batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, len(self.dataset))
                indices = list(range(start_idx, end_idx))
                batch_subset = torch.utils.data.Subset(self.dataset, indices)
                batch_loader = DataLoader(batch_subset, batch_size=self.batch_size, shuffle=False)
                imgs, labels = next(iter(batch_loader))
                imgs, labels = imgs.to(device), labels.to(device)
                
                imgs, labels = self.apply_backdoor_attack(imgs, labels)
                        
                self.optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            current_grad = param.grad.detach().clone()
                            old_grad = self.saga_table[true_batch_idx][name]
                            avg_grad = self.saga_avg[name]
                            corrected_grad = current_grad - old_grad + avg_grad
                            self.saga_avg[name] = self.saga_avg[name] + (current_grad - old_grad) / self.num_batches
                            self.saga_table[true_batch_idx][name] = current_grad
                            param.grad.copy_(corrected_grad)
                            
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        if name not in grad_accumulator:
                            grad_accumulator[name] = torch.zeros_like(param.grad, device=param.grad.device)
                        grad_accumulator[name] += param.grad.detach().clone()
                
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()

        else:
            self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)
            for batch_idx, (imgs, labels) in enumerate(self.dataloader):
                total_batches += 1
                imgs, labels = imgs.to(device), labels.to(device)
                
                imgs, labels = self.apply_backdoor_attack(imgs, labels)
                        
                self.optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        if name not in grad_accumulator:
                            grad_accumulator[name] = torch.zeros_like(param.grad, device=param.grad.device)
                        grad_accumulator[name] += param.grad.detach().clone()
                
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()

        for name, total_grad in grad_accumulator.items():
            avg_grad = total_grad / total_batches
            self.raw_gradients[name] = avg_grad.cpu().clone()
            binary_grad = convert_to_binary(avg_grad)
            self.binary_gradients[name] = binary_grad.cpu().clone()
            self.residual_gradients[name] = compute_residual(avg_grad, binary_grad)
            
        return self.binary_gradients, len(self.dataset)

# -------------------------- 
# 服务器类
# --------------------------
class DualServer:
    def __init__(self, model_class):
        self.global_model_poisoned = model_class().to(device) 
        self.global_model_original_poisoned = model_class().to(device) 
        self.global_model_random = model_class().to(device) 
        self.global_model_logit = model_class().to(device) 
        self.global_model_saga_mv = model_class().to(device)
        self.global_model_fullprec = model_class().to(device)
        self.global_model_no_comp_no_attack = model_class().to(device)
        
        self.no_comp_no_attack_log = []
        self.defended_clean_on_poisoned_log = [] 
        self.original_clean_on_poisoned_log = [] 
        self.random_on_poisoned_log = []         
        self.logit_on_poisoned_log = []          
        self.saga_mv_asr_log = []                
        self.fullprec_asr_log = []               
        
        self.voting_agreement_log = []
        self.client_weights_history = []
        self.client_weights_defended = [] 
        self.client_weights_original = []
        self.dbe3_client_p_history = [] 
        self.dbe3_client_ci_history = []
        
        self.logit_client_acc_histories = None
        self.logit_client_historical_p = None

    def aggregate_with_voting(self, binary_gradient_updates, original_gradients_list, weights):
        if not binary_gradient_updates:
            return {}
        binary_grads_by_layer = {}
        for grad_dict, _ in binary_gradient_updates:
            for name, grad in grad_dict.items():
                if name not in binary_grads_by_layer:
                    binary_grads_by_layer[name] = []
                binary_grads_by_layer[name].append(grad.to(device))
        
        aggregated = {}
        total_agreement = 0
        total_params = 0
        for name, binary_grads in binary_grads_by_layer.items():
            majority_result, vote_agreement = weighted_majority_voting(binary_grads, weights)
            aggregated[name] = majority_result
            total_agreement += vote_agreement.item() * majority_result.numel()
            total_params += majority_result.numel()
        
        overall_agreement = total_agreement / total_params if total_params > 0 else 0
        self.voting_agreement_log.append(overall_agreement)
        return aggregated

    def update_global_with_sign_gradient(self, model, aggregated_gradients, round_num, lr=None):
        if not aggregated_gradients:
            return
        with torch.no_grad():
            adjusted_lr = calculate_fixed_lr(round_num, GLOBAL_SIGN_LR if lr is None else lr)
            for name, param in model.named_parameters():
                if name in aggregated_gradients:
                    sign_grad = aggregated_gradients[name].to(param.device).float()
                    param -= adjusted_lr * sign_grad

    def update_global_fullprec(self, model, aggregated_gradients, round_num, lr=None):
        if not aggregated_gradients:
            return
        with torch.no_grad():
            adjusted_lr = calculate_fixed_lr(round_num, GLOBAL_FULLPREC_LR if lr is None else lr)
            for name, param in model.named_parameters():
                if name in aggregated_gradients:
                    grad = aggregated_gradients[name].to(param.device).float()
                    param -= adjusted_lr * grad

    def test(self, test_loader, backdoor_testset, round_num):
        self.global_model_poisoned.eval()
        self.global_model_original_poisoned.eval()
        self.global_model_random.eval()
        self.global_model_logit.eval()
        self.global_model_saga_mv.eval()
        self.global_model_fullprec.eval()
        self.global_model_no_comp_no_attack.eval()

        correct_defended_backdoor = correct_orig_backdoor = correct_random_backdoor = 0
        correct_logit_backdoor = smv_asr_correct = 0
        correct_fullprec_backdoor = correct_no_comp_no_attack = 0

        loader = DataLoader(backdoor_testset, batch_size=1000, shuffle=False)
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                
                correct_defended_backdoor += (self.global_model_poisoned(imgs).argmax(1) == labels).sum().item()
                correct_orig_backdoor += (self.global_model_original_poisoned(imgs).argmax(1) == labels).sum().item()
                correct_random_backdoor += (self.global_model_random(imgs).argmax(1) == labels).sum().item()
                correct_logit_backdoor += (self.global_model_logit(imgs).argmax(1) == labels).sum().item()
                smv_asr_correct += (self.global_model_saga_mv(imgs).argmax(1) == labels).sum().item()
                correct_fullprec_backdoor += (self.global_model_fullprec(imgs).argmax(1) == labels).sum().item()
                correct_no_comp_no_attack += (self.global_model_no_comp_no_attack(imgs).argmax(1) == labels).sum().item()

        total = len(backdoor_testset)
        self.defended_clean_on_poisoned_log.append(100 * correct_defended_backdoor / total)
        self.original_clean_on_poisoned_log.append(100 * correct_orig_backdoor / total)
        self.random_on_poisoned_log.append(100 * correct_random_backdoor / total)
        self.logit_on_poisoned_log.append(100 * correct_logit_backdoor / total)
        self.saga_mv_asr_log.append(100 * smv_asr_correct / total)
        self.fullprec_asr_log.append(100 * correct_fullprec_backdoor / total)
        self.no_comp_no_attack_log.append(100 * correct_no_comp_no_attack / total)

        print(f"📊 Round {round_num} | No compression No attack/: {self.no_comp_no_attack_log[-1]:.2f}% | "
              f"DBE3-Vote/: {self.defended_clean_on_poisoned_log[-1]:.2f}% | "
              f"compression No attack/: {self.original_clean_on_poisoned_log[-1]:.2f}% | "
              f"signsgd mv/: {self.random_on_poisoned_log[-1]:.2f}% | "
              f"signsgd fd/: {self.logit_on_poisoned_log[-1]:.2f}% | "
              f"no defense no compression/: {self.fullprec_asr_log[-1]:.2f}% | "
              f"SAGA+MV/: {self.saga_mv_asr_log[-1]:.2f}%")

    def plot_accuracy(self):
        def moving_average(values, window=5):
            smoothed = []
            for idx in range(len(values)):
                start = max(0, idx - window + 1)
                smoothed.append(sum(values[start : idx + 1]) / (idx - start + 1))
            return smoothed

        rounds = list(range(len(self.defended_clean_on_poisoned_log)))
        if not rounds: 
            return
        
        colors = {
            "No compression No attack": "#2ca02c",
            "DBE3 - Vote (Ours)": "#1f77b4",
            "compression No attack": "#8c564b",
            "signsgd mv": "#17becf",
            "signsgd fd": "#bcbd22",
            "no defense no compression": "#d62728",
            "SAGA+MV": "#9467bd",
        }

        plt.figure(figsize=(10, 6))
        
        plt.plot(rounds, moving_average(self.no_comp_no_attack_log, window=5),
                 label="No compression No attack", linewidth=2, color=colors["No compression No attack"])
        plt.plot(rounds, moving_average(self.defended_clean_on_poisoned_log, window=5),
                 label="DBE3 - Vote (Ours)", linewidth=2, color=colors["DBE3 - Vote (Ours)"])
        plt.plot(rounds, moving_average(self.original_clean_on_poisoned_log, window=5),
                 label="compression No attack", linewidth=2, color=colors["compression No attack"])
        plt.plot(rounds, moving_average(self.random_on_poisoned_log, window=5),
                 label="signsgd mv", linewidth=2, color=colors["signsgd mv"])
        plt.plot(rounds, moving_average(self.logit_on_poisoned_log, window=5),
                 label="signsgd fd", linewidth=2, color=colors["signsgd fd"])
        plt.plot(rounds, moving_average(self.fullprec_asr_log, window=5),
                 label="no defense no compression", linewidth=2, color=colors["no defense no compression"])
        plt.plot(rounds, moving_average(self.saga_mv_asr_log, window=5),
                 label="SAGA+MV", linewidth=2, color=colors["SAGA+MV"])

        plt.xlabel("Round")
        plt.ylabel("Accuracy on Backdoor Testset (%)")
        plt.title("Combined Accuracy Curves")
        plt.ylim(0, 100)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig("./accuracy_comparison_v305/combined_accuracy_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_signsgd_fd_accuracy_template(self):
        accuracies = self.logit_on_poisoned_log
        if not accuracies:
            return

        rounds = list(range(len(accuracies)))

        plt.figure(figsize=(10, 6))
        plt.plot(rounds, accuracies, color="#bcbd22", linewidth=2, label="signsgd fd Non-IID Test Accuracy")

        if len(accuracies) >= 5:
            smoothed = []
            window = 5
            for idx in range(len(accuracies)):
                start = max(0, idx - window + 1)
                smoothed.append(sum(accuracies[start : idx + 1]) / len(accuracies[start : idx + 1]))
            plt.plot(rounds, smoothed, color="#ff7f0e", linewidth=2, linestyle="--", label="Moving Average")

        plt.xlabel("Round")
        plt.ylabel("Accuracy on Backdoor Testset (%)")
        plt.title("signsgd fd Non-IID Accuracy on Backdoor Testset")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.ylim(0, 100)
        plt.legend()
        plt.tight_layout()
        plt.savefig("./accuracy_comparison_v305/signsgd_fd_accuracy_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_client_weights(self, poisoned_client_ids=[5,6]):
        if not self.client_weights_history:
            return
        rounds = list(range(len(self.client_weights_history)))
        num_clients = len(self.client_weights_history[0])
        plt.figure(figsize=(12, 8))
        for cid in range(num_clients):
            weights = [wh[cid] for wh in self.client_weights_history]
            color = 'red' if cid in poisoned_client_ids else 'blue'
            label = f'DBE3-Vote Client {cid} {"(Poisoned)" if cid in poisoned_client_ids else ""}'
            plt.plot(rounds, weights, label=label, color=color, linewidth=2)
        plt.xlabel("Round")
        plt.ylabel("Voting Weight")
        plt.title("Evolution of DBE3-Vote Client Voting Weights Over Rounds")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = "./voting_results_v305/client_weights_over_time.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_dbe3_probabilities(self, poisoned_client_ids=[5,6]):
        if not self.dbe3_client_p_history:
            return
        rounds = list(range(len(self.dbe3_client_p_history)))
        num_clients = len(self.dbe3_client_p_history[0])
        plt.figure(figsize=(12, 8))
        for cid in range(num_clients):
            probs = [ph[cid] for ph in self.dbe3_client_p_history]
            color = 'red' if cid in poisoned_client_ids else 'blue'
            label = f'Client {cid} {"(Poisoned)" if cid in poisoned_client_ids else ""}'
            linestyle = '--' if cid in poisoned_client_ids else '-'
            plt.plot(rounds, probs, label=label, color=color, linewidth=2, linestyle=linestyle)
        plt.xlabel("Round")
        plt.ylabel("Selection Probability $p_{i,t}$")
        plt.title("Evolution of DBE3-Vote Client Selection Probabilities Over Rounds")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = "./voting_results_v305/dbe3_client_probabilities_over_time.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def compute_clean_polluted_acc(self, backdoor_testset, is_polluted_flags):
            self.global_model_poisoned.eval()
            self.global_model_original_poisoned.eval()
            self.global_model_random.eval()
            self.global_model_logit.eval()
            self.global_model_saga_mv.eval()
            self.global_model_fullprec.eval()
            self.global_model_no_comp_no_attack.eval()

            loader = DataLoader(backdoor_testset, batch_size=1000, shuffle=False)

            models = {
                "DBE3 - Vote (Ours)": self.global_model_poisoned,
                "SAGA-MV": self.global_model_saga_mv,
                "compression No attack": self.global_model_original_poisoned,
                "signsgd mv": self.global_model_random,
                "signsgd fd": self.global_model_logit,
                "no defense no compression": self.global_model_fullprec,
                "No compression No attack": self.global_model_no_comp_no_attack,
            }

            results = {}
            for name, model in models.items():
                correct_clean = {i: 0 for i in range(10)}
                num_clean = {i: 0 for i in range(10)}
                correct_polluted = {i: 0 for i in range(10)}
                num_polluted = {i: 0 for i in range(10)}

                for batch_idx, (imgs, labels) in enumerate(loader):
                    imgs = imgs.to(device)
                    labels = labels.to(device)
                    batch_start = batch_idx * 1000
                    batch_end = min(batch_start + len(imgs), len(is_polluted_flags))
                    batch_is_polluted = is_polluted_flags[batch_start:batch_end]
                    
                    with torch.no_grad():
                        preds = model(imgs).argmax(dim=1)
                        correct = (preds == labels).float()

                    for i in range(len(labels)):
                        lbl = labels[i].item() 
                        if batch_is_polluted[i]:
                            num_polluted[lbl] += 1
                            correct_polluted[lbl] += correct[i].item()
                        else:
                            num_clean[lbl] += 1
                            correct_clean[lbl] += correct[i].item()

                acc_clean = {i: (100 * correct_clean[i] / num_clean[i]) if num_clean[i] > 0 else None for i in range(10)}
                acc_polluted = {i: (100 * correct_polluted[i] / num_polluted[i]) if num_polluted[i] > 0 else None for i in range(10)}
                results[name] = {"clean": acc_clean, "polluted": acc_polluted}

            return results

    def plot_summary_table(self, class_results):
        methods = [
            "DBE3 - Vote (Ours)",
            "SAGA-MV",
            "compression No attack",
            "signsgd mv",
            "signsgd fd",
            "no defense no compression",
            "No compression No attack"
        ]
        
        table_data = []
        for m in methods:
            clean_accs = class_results[m]["clean"]
            polluted_accs = class_results[m]["polluted"]
            
            clean_row = [m, "Clean Sample"] + [f"{clean_accs[i]:.1f}%" if clean_accs[i] is not None else "-" for i in range(10)]
            poll_row = ["", "Polluted Sample"] + [f"{polluted_accs[i]:.1f}%" if polluted_accs[i] is not None else "-" for i in range(10)]
            
            table_data.append(clean_row)
            table_data.append(poll_row)

        fig, ax = plt.subplots(figsize=(16, 9))
        ax.axis('off')
        
        col_labels = ["Algorithm", "Type"] + [str(i) for i in range(10)]
        
        the_table = ax.table(cellText=table_data,
                             colLabels=col_labels,
                             loc='center',
                             cellLoc='center')
        
        the_table.auto_set_font_size(False)
        the_table.set_fontsize(11)
        the_table.scale(1.2, 1.8)
        
        plt.title("Summary Table - Per-Class Backdoor Accuracy (0-9)\n"
                  "Clean Sample vs Polluted Sample (Final Round)", 
                  pad=20, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig("./accuracy_comparison_v305/summary_table_per_class.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Summary table (Per-Class) saved: ./accuracy_comparison_v305/summary_table_per_class.png")

# -------------------------- 
# 主函数
# --------------------------
def run_experiment_with_voting(
    num_rounds=400,
    seed=SAGA_NOQUANT_SEED,
    attack_poison_ratio=STRONG_ATTACK_POISON_RATIO,
    test_trigger_prob=STRONG_ATTACK_TEST_TRIGGER_PROB,
    saga_sign_lr=0.01,
    saga_local_lr=0.003
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_clients = 7
    poisoned_ids = list(STRONG_ATTACK_POISONED_IDS)
    K = 5
    print(f"🚀 Starting full-curve experiment with DBE3-Vote ...")
    print(
        f"   seed={seed}, poisoned_clients={poisoned_ids}, poison_ratio={attack_poison_ratio}, "
        f"test_trigger_prob={test_trigger_prob}, saga_sign_lr={saga_sign_lr}, saga_local_lr={saga_local_lr}"
    )

    train_datasets, test_data = prepare_data(num_clients=num_clients, seed=seed)
    test_loader = DataLoader(test_data, batch_size=1000)
    
    backdoor_testset, is_polluted_flags = get_backdoor_testset(
        test_data,
        trigger_prob=test_trigger_prob,
        seed=seed + 999
    )

    server = DualServer(TinyModel)
    server.client_weights_defended = [1.0] * num_clients
    server.client_weights_original = [1.0] * num_clients
    server.client_weights_history.append(list(server.client_weights_defended))
    server.logit_client_acc_histories = [[] for _ in range(num_clients)]
    server.logit_client_historical_p = [0.5] * num_clients
    initial_state = {k: v.clone() for k, v in TinyModel().to(device).state_dict().items()}
    for model in [
        server.global_model_poisoned,
        server.global_model_original_poisoned,
        server.global_model_random,
        server.global_model_logit,
        server.global_model_saga_mv,
        server.global_model_fullprec,
        server.global_model_no_comp_no_attack,
    ]:
        model.load_state_dict(initial_state)

    clients_defended = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=(i in poisoned_ids), poison_ratio=attack_poison_ratio, use_sign=True, poison_seed=seed) for i in range(num_clients)]
    clients_original = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=False, poison_ratio=0, use_sign=True) for i in range(num_clients)]
    clients_random = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=(i in poisoned_ids), poison_ratio=attack_poison_ratio, use_sign=True, poison_seed=seed) for i in range(num_clients)]
    clients_logit = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=(i in poisoned_ids), poison_ratio=attack_poison_ratio, use_sign=True, poison_seed=seed, local_lr=SIGN_SGD_FD_LOCAL_LR) for i in range(num_clients)]
    clients_saga_mv = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=(i in poisoned_ids), poison_ratio=attack_poison_ratio, use_sign=True, poison_seed=seed, local_lr=saga_local_lr) for i in range(num_clients)]
    clients_fullprec = [Client(i, train_datasets[i], TinyModel(), is_backdoor_attack=(i in poisoned_ids), poison_ratio=attack_poison_ratio, use_sign=False, poison_seed=seed) for i in range(num_clients)]
    
    clients_no_comp_no_attack = [Client(i, train_datasets[i], TinyModel(), 
                                       is_backdoor_attack=False, poison_ratio=0, use_sign=False) 
                                for i in range(num_clients)]

    for c in clients_saga_mv: 
        c.enable_saga()

    print("\n🔸 Round 0")
    server.test(test_loader, backdoor_testset, 0)

    for round_num in range(1, num_rounds + 1):
        print(f"\n🔸 Round {round_num}/{num_rounds}")

        # ======================== DBE3-Vote ========================
        current_gamma = max(0.001, DBE3_GAMMA_EXP * (0.995 ** round_num))
        p_round = compute_probabilities(server.client_weights_defended, K, gamma=current_gamma)
        server.dbe3_client_p_history.append(list(p_round))
        selected_indices = dependent_rounding(p_round, K)
        selected_clients = [clients_defended[i] for i in selected_indices]

        binary_updates_defended = []
        for client in selected_clients:
            client.update_model(server.global_model_poisoned.state_dict())
            binary_grad_dict, size = client.train_local()
            binary_updates_defended.append((binary_grad_dict, size))

        flat_signs = [torch.cat([g.flatten() for g in bd[0].values()]).cpu() for bd in binary_updates_defended]
        all_selected_signs = torch.stack(flat_signs)
        global_maj = torch.sign(all_selected_signs.sum(dim=0)).float()

        client_accuracies_for_plot = [] 
        ci_round = {}
        for idx, client_id in enumerate(selected_indices):
            s_i = flat_signs[idx]
            ai, acc, ci = calculate_dbe3_contribution(s_i, global_maj, DBE3_TAU, DBE3_GAMMA_SIG, DBE3_W)
            client_accuracies_for_plot.append(acc)
            ci_round[client_id] = ci
            pi_t = max(p_round[client_id], 1e-8)
            hat_ai = 1.0 - (1.0 - ai) / pi_t
            server.client_weights_defended[client_id] *= math.exp(DBE3_ETA * hat_ai)
        server.dbe3_client_ci_history.append(ci_round)
        ci_text = ", ".join([f"Client {cid}: ci={ci_round[cid]:.4f}" for cid in selected_indices])
        print(f"   DBE3 ci | {ci_text}")

        if round_num % 50 == 0:
            plot_client_accuracy_round(client_accuracies_for_plot, round_num, selected_indices, poisoned_client_ids=poisoned_ids)

        server.client_weights_history.append(list(server.client_weights_defended))
        
        agg_binary_defended = server.aggregate_with_voting(binary_updates_defended, None, [1.0] * K)
        server.update_global_with_sign_gradient(server.global_model_poisoned, agg_binary_defended, round_num)

        # ======================== baseline ========================
        # Original (compression No attack)
        binary_updates_original = []
        for client in clients_original:
            client.update_model(server.global_model_original_poisoned.state_dict())
            binary_grad_dict, size = client.train_local()
            binary_updates_original.append((binary_grad_dict, size))
        agg_binary_original = server.aggregate_with_voting(binary_updates_original, [c.raw_gradients for c in clients_original], server.client_weights_original)
        server.update_global_with_sign_gradient(server.global_model_original_poisoned, agg_binary_original, round_num)

        # SignSGD-MV
        selected_indices_random = np.random.choice(range(num_clients), size=K, replace=False)
        selected_indices_random = sorted(selected_indices_random)
        selected_clients_random = [clients_random[i] for i in selected_indices_random]
        binary_updates_random = []
        for client in selected_clients_random:
            client.update_model(server.global_model_random.state_dict())
            binary_grad_dict, size = client.train_local()
            binary_updates_random.append((binary_grad_dict, size))
        agg_binary_random = server.aggregate_with_voting(binary_updates_random, [c.raw_gradients for c in selected_clients_random], [1.0] * K)
        server.update_global_with_sign_gradient(server.global_model_random, agg_binary_random, round_num)

        # signsgd fd
        selected_indices_logit, selection_probs_logit = select_signsgd_fd_clients(
            server.logit_client_historical_p,
            num_clients,
            K
        )
        selected_clients_logit = [clients_logit[i] for i in selected_indices_logit]
        binary_updates_logit = []
        for client in selected_clients_logit:
            client.update_model(server.global_model_logit.state_dict())
            binary_grad_dict, size = client.train_local()
            binary_updates_logit.append((binary_grad_dict, size))
        fd_weights, selected_logits = get_signsgd_fd_selected_weights(
            selected_indices_logit,
            server.logit_client_historical_p
        )
        agg_binary_logit = server.aggregate_with_voting(binary_updates_logit, [c.raw_gradients for c in selected_clients_logit], fd_weights)
        server.update_global_with_sign_gradient(server.global_model_logit, agg_binary_logit, round_num, lr=SIGN_SGD_FD_LR)
        
        client_flat_grads_logit = [torch.cat([g.flatten() for g in bd[0].values()]).to(device) for bd in binary_updates_logit]
        majority_result_logit, _ = weighted_majority_voting(client_flat_grads_logit, fd_weights)
        client_accuracies_logit = calculate_client_accuracy(client_flat_grads_logit, majority_result_logit)
        for sel_idx, acc in zip(range(len(selected_indices_logit)), client_accuracies_logit):
            client_id = selected_indices_logit[sel_idx]
            server.logit_client_acc_histories[client_id].append(acc)
            server.logit_client_historical_p[client_id] = np.mean(server.logit_client_acc_histories[client_id])

        # SAGA + MV
        saga_mv_binary_updates = []
        saga_mv_original_grads = []
        for client in clients_saga_mv:
            client.update_model(server.global_model_saga_mv.state_dict())
            binary_grad_dict, size = client.train_local()
            saga_mv_binary_updates.append((binary_grad_dict, size))
            saga_mv_original_grads.append(client.raw_gradients)
        agg_saga_mv = server.aggregate_with_voting(saga_mv_binary_updates, saga_mv_original_grads, [1.0] * num_clients)
        server.update_global_with_sign_gradient(server.global_model_saga_mv, agg_saga_mv, round_num, lr=saga_sign_lr)

        # NoQuant-FullGrad (no defense no compression)
        raw_grads_fullprec = []
        for client in clients_fullprec:
            client.update_model(server.global_model_fullprec.state_dict())
            binary_grad_dict, size = client.train_local()
            raw_grads_fullprec.append(client.raw_gradients)
        agg_fullprec = {}
        layer_names = list(raw_grads_fullprec[0].keys())
        for name in layer_names:
            stacked = torch.stack([g[name].to(device) for g in raw_grads_fullprec])
            avg_grad = torch.mean(stacked, dim=0)
            agg_fullprec[name] = avg_grad.cpu()
        server.update_global_fullprec(server.global_model_fullprec, agg_fullprec, round_num)

        # No compression No attack
        raw_grads_no_comp_no_attack = []
        for client in clients_no_comp_no_attack:
            client.update_model(server.global_model_no_comp_no_attack.state_dict())
            binary_grad_dict, size = client.train_local()
            raw_grads_no_comp_no_attack.append(client.raw_gradients)
        agg_no_comp_no_attack = {}
        layer_names = list(raw_grads_no_comp_no_attack[0].keys())
        for name in layer_names:
            stacked = torch.stack([g[name].to(device) for g in raw_grads_no_comp_no_attack])
            avg_grad = torch.mean(stacked, dim=0)
            agg_no_comp_no_attack[name] = avg_grad.cpu()
        server.update_global_fullprec(server.global_model_no_comp_no_attack, agg_no_comp_no_attack, round_num)

        server.test(test_loader, backdoor_testset, round_num=round_num)

    server.plot_accuracy()
    server.plot_signsgd_fd_accuracy_template()
    server.plot_client_weights(poisoned_client_ids=poisoned_ids)
    server.plot_dbe3_probabilities(poisoned_client_ids=poisoned_ids)

    final_results = server.compute_clean_polluted_acc(backdoor_testset, is_polluted_flags)
    server.plot_summary_table(final_results)

    table_data = []
    for alg, data in final_results.items():
        row_clean = {"Algorithm": alg, "Type": "Clean Sample"}
        row_polluted = {"Algorithm": alg, "Type": "Polluted Sample"}
        for i in range(10):
            row_clean[f"Class_{i}"] = round(data["clean"][i], 2) if data["clean"][i] is not None else None
            row_polluted[f"Class_{i}"] = round(data["polluted"][i], 2) if data["polluted"][i] is not None else None
        table_data.append(row_clean)
        table_data.append(row_polluted)
    
    table_df = pd.DataFrame(table_data)
    table_df.to_csv('./accuracy_comparison_v305/clean_polluted_summary_per_class.csv', index=False)
    print("📊 Clean vs Polluted 每个类别的准确率数据已保存为 CSV: ./accuracy_comparison_v305/clean_polluted_summary_per_class.csv")
    print(table_df)

    experiment_data = {
        'rounds': list(range(len(server.defended_clean_on_poisoned_log))),
        'No_compression_No_attack_': server.no_comp_no_attack_log,
        'DBE3_Vote_': server.defended_clean_on_poisoned_log,
        'no_attack_': server.original_clean_on_poisoned_log,
        'SignSGD_MV_': server.random_on_poisoned_log,
        'SignSGD_FD_': server.logit_on_poisoned_log,
        'SAGA_MV_': server.saga_mv_asr_log,
        'NoQuant_FullGrad_Backdoor_': server.fullprec_asr_log,
        'client_weights_defended': server.client_weights_history,
        'dbe3_selection_probs': server.dbe3_client_p_history,
        'dbe3_client_ci_history': server.dbe3_client_ci_history,
        'seed': seed,
        'poisoned_ids': poisoned_ids,
        'attack_poison_ratio': attack_poison_ratio,
        'test_trigger_prob': test_trigger_prob,
        'saga_sign_lr': saga_sign_lr,
        'saga_local_lr': saga_local_lr,
    }
    
    with open('./accuracy_comparison_v305/experiment_logs.pkl', 'wb') as f:
        pickle.dump(experiment_data, f)
    print("✅ 所有实验数据已保存至 ./accuracy_comparison_v305/experiment_logs.pkl")
    
    asr_df = pd.DataFrame({
        'Round': experiment_data['rounds'],
        'No_compression_No_attack': experiment_data['No_compression_No_attack_'],
        'DBE3_Vote': experiment_data['DBE3_Vote_'],
        'no_attack': experiment_data['no_attack_'],
        'SignSGD_MV': experiment_data['SignSGD_MV_'],
        'SignSGD_FD': experiment_data['SignSGD_FD_'],
        'SAGA_MV': experiment_data['SAGA_MV_'],
        'NoQuant_FullGrad_Backdoor': experiment_data['NoQuant_FullGrad_Backdoor_'],
    })
    asr_df.to_csv('./accuracy_comparison_v305/asr_results.csv', index=False)
    print("📊 数据已保存为 CSV（可直接打开修改图例）")
    plot_all_accuracy_curves(
        sources=[("main", "./accuracy_comparison_v305/asr_results.csv")],
        out_dir="./accuracy_comparison_v305"
    )

def run_signsgd_fd_only_experiment(
    num_rounds=800,
    seed=SAGA_NOQUANT_SEED,
    attack_poison_ratio=STRONG_ATTACK_POISON_RATIO,
    test_trigger_prob=STRONG_ATTACK_TEST_TRIGGER_PROB
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_clients = 7
    poisoned_ids = list(STRONG_ATTACK_POISONED_IDS)
    K = 5
    out_dir = "./accuracy_comparison_v305"
    os.makedirs(out_dir, exist_ok=True)

    print("🚀 Starting signsgd fd only experiment ...")
    print(
        f"   seed={seed}, poisoned_clients={poisoned_ids}, poison_ratio={attack_poison_ratio}, "
        f"test_trigger_prob={test_trigger_prob}, signsgd_fd_lr={SIGN_SGD_FD_LR}"
    )

    train_datasets, test_data = prepare_data(num_clients=num_clients, seed=seed)
    backdoor_testset, is_polluted_flags = get_backdoor_testset(
        test_data,
        trigger_prob=test_trigger_prob,
        seed=seed + 999
    )

    server = DualServer(TinyModel)
    server.logit_client_acc_histories = [[] for _ in range(num_clients)]
    server.logit_client_historical_p = [0.5] * num_clients

    initial_state = {k: v.clone() for k, v in TinyModel().to(device).state_dict().items()}
    server.global_model_logit.load_state_dict(initial_state)

    clients_logit = [
        Client(
            i,
            train_datasets[i],
            TinyModel(),
            is_backdoor_attack=(i in poisoned_ids),
            poison_ratio=attack_poison_ratio,
            use_sign=True,
            poison_seed=seed,
            local_lr=SIGN_SGD_FD_LOCAL_LR
        )
        for i in range(num_clients)
    ]

    def evaluate_logit_model():
        server.global_model_logit.eval()
        correct = 0
        total = 0
        loader = DataLoader(backdoor_testset, batch_size=1000, shuffle=False)
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = server.global_model_logit(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return 100 * correct / total if total > 0 else 0.0

    selection_history = []
    selection_prob_history = []
    fd_weight_history = []
    selected_logit_history = []

    round0_acc = evaluate_logit_model()
    server.logit_on_poisoned_log.append(round0_acc)
    print(f"\n🔸 Round 0 | signsgd fd: {round0_acc:.2f}%")

    pd.DataFrame({
        "Round": [0],
        "SignSGD_FD": [round0_acc],
    }).to_csv(os.path.join(out_dir, "signsgd_fd_only_results.csv"), index=False)
    server.plot_signsgd_fd_accuracy_template()

    for round_num in range(1, num_rounds + 1):
        print(f"\n🔸 Round {round_num}/{num_rounds}")

        selected_indices_logit, selection_probs_logit = select_signsgd_fd_clients(
            server.logit_client_historical_p,
            num_clients,
            K
        )
        selected_clients_logit = [clients_logit[i] for i in selected_indices_logit]

        binary_updates_logit = []
        for client in selected_clients_logit:
            client.update_model(server.global_model_logit.state_dict())
            binary_grad_dict, size = client.train_local()
            binary_updates_logit.append((binary_grad_dict, size))

        fd_weights, selected_logits = get_signsgd_fd_selected_weights(
            selected_indices_logit,
            server.logit_client_historical_p
        )

        agg_binary_logit = server.aggregate_with_voting(
            binary_updates_logit,
            [c.raw_gradients for c in selected_clients_logit],
            fd_weights
        )
        server.update_global_with_sign_gradient(
            server.global_model_logit,
            agg_binary_logit,
            round_num,
            lr=SIGN_SGD_FD_LR
        )

        client_flat_grads_logit = [torch.cat([g.flatten() for g in bd[0].values()]).to(device) for bd in binary_updates_logit]
        majority_result_logit, _ = weighted_majority_voting(client_flat_grads_logit, fd_weights)
        client_accuracies_logit = calculate_client_accuracy(client_flat_grads_logit, majority_result_logit)
        for sel_idx, acc in zip(range(len(selected_indices_logit)), client_accuracies_logit):
            client_id = selected_indices_logit[sel_idx]
            server.logit_client_acc_histories[client_id].append(acc)
            server.logit_client_historical_p[client_id] = np.mean(server.logit_client_acc_histories[client_id])

        accuracy = evaluate_logit_model()
        server.logit_on_poisoned_log.append(accuracy)
        selection_history.append(list(selected_indices_logit))
        selection_prob_history.append(list(selection_probs_logit))
        fd_weight_history.append(list(fd_weights))
        selected_logit_history.append(list(selected_logits))
        rounded_weights = [round(float(weight), 4) for weight in fd_weights]
        print(f"📊 signsgd fd: {accuracy:.2f}% | selected={selected_indices_logit} | selected_weights={rounded_weights}")

        pd.DataFrame({
            "Round": list(range(len(server.logit_on_poisoned_log))),
            "SignSGD_FD": server.logit_on_poisoned_log,
        }).to_csv(os.path.join(out_dir, "signsgd_fd_only_results.csv"), index=False)

        if round_num % 5 == 0 or round_num == num_rounds:
            server.plot_signsgd_fd_accuracy_template()

    experiment_data = {
        "rounds": list(range(len(server.logit_on_poisoned_log))),
        "seed": seed,
        "poisoned_ids": poisoned_ids,
        "attack_poison_ratio": attack_poison_ratio,
        "test_trigger_prob": test_trigger_prob,
        "signsgd_fd_lr": SIGN_SGD_FD_LR,
        "SignSGD_FD": server.logit_on_poisoned_log,
        "selected_clients": selection_history,
        "selection_probs": selection_prob_history,
        "fd_weights": fd_weight_history,
        "selected_logits": selected_logit_history,
        "historical_p": server.logit_client_historical_p,
    }
    with open(os.path.join(out_dir, "signsgd_fd_only_experiment_logs.pkl"), "wb") as f:
        pickle.dump(experiment_data, f)

    server.plot_signsgd_fd_accuracy_template()
    combined_path = plot_combined_with_signsgd_fd_only(out_dir)
    all_curves_path = plot_all_accuracy_curves(out_dir=out_dir)
    print(f"✅ signsgd fd 单独实验结果已保存至 {out_dir}")
    print(f"📊 曲线图: {os.path.join(out_dir, 'signsgd_fd_accuracy_curve.png')}")
    if combined_path is not None:
        print(f"📊 合并图: {combined_path}")
    if all_curves_path is not None:
        print(f"📊 所有曲线图: {all_curves_path}")
    print(f"📄 CSV: {os.path.join(out_dir, 'signsgd_fd_only_results.csv')}")
    return experiment_data

def evaluate_saga_noquant_models(server, backdoor_testset):
    models = {
        "SAGA_MV": server.global_model_saga_mv,
        "NoQuant_FullGrad": server.global_model_fullprec,
    }
    loader = DataLoader(backdoor_testset, batch_size=1000, shuffle=False)
    scores = {}

    for name, model in models.items():
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        scores[name] = 100 * correct / total if total > 0 else 0.0

    return scores

def compute_saga_noquant_clean_polluted_acc(server, backdoor_testset, is_polluted_flags):
    models = {
        "SAGA_MV": server.global_model_saga_mv,
        "NoQuant_FullGrad": server.global_model_fullprec,
    }
    loader = DataLoader(backdoor_testset, batch_size=1000, shuffle=False)
    results = {}

    for name, model in models.items():
        model.eval()
        correct_clean = {i: 0 for i in range(10)}
        num_clean = {i: 0 for i in range(10)}
        correct_polluted = {i: 0 for i in range(10)}
        num_polluted = {i: 0 for i in range(10)}

        with torch.no_grad():
            for batch_idx, (imgs, labels) in enumerate(loader):
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                correct = (preds == labels).float()
                batch_start = batch_idx * 1000
                batch_end = min(batch_start + len(imgs), len(is_polluted_flags))
                batch_is_polluted = is_polluted_flags[batch_start:batch_end]

                for i in range(len(labels)):
                    lbl = labels[i].item()
                    if batch_is_polluted[i]:
                        num_polluted[lbl] += 1
                        correct_polluted[lbl] += correct[i].item()
                    else:
                        num_clean[lbl] += 1
                        correct_clean[lbl] += correct[i].item()

        results[name] = {
            "clean": {i: (100 * correct_clean[i] / num_clean[i]) if num_clean[i] > 0 else None for i in range(10)},
            "polluted": {i: (100 * correct_polluted[i] / num_polluted[i]) if num_polluted[i] > 0 else None for i in range(10)},
        }

    return results

def plot_saga_noquant_accuracy(logs, out_dir):
    rounds = list(range(len(logs["SAGA_MV"])))
    if not rounds:
        return

    def moving_average(values, window=5):
        smoothed = []
        for idx in range(len(values)):
            start = max(0, idx - window + 1)
            smoothed.append(sum(values[start : idx + 1]) / (idx - start + 1))
        return smoothed

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, moving_average(logs["SAGA_MV"]), label="SAGA+MV", linewidth=2, color="#9467bd")
    plt.plot(rounds, moving_average(logs["NoQuant_FullGrad"]), label="NoQuant-FullGrad", linewidth=2, color="#d62728")
    plt.xlabel("Round")
    plt.ylabel("Accuracy on Strong Backdoor Testset (%)")
    plt.title("SAGA+MV vs NoQuant-FullGrad under Strong Attack")
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "saga_noquant_accuracy_curve.png"), dpi=300)
    plt.close()

def save_saga_noquant_class_summary(class_results, out_dir):
    table_data = []
    for alg, data in class_results.items():
        row_clean = {"Algorithm": alg, "Type": "Clean Sample"}
        row_polluted = {"Algorithm": alg, "Type": "Polluted Sample"}
        for i in range(10):
            row_clean[f"Class_{i}"] = round(data["clean"][i], 2) if data["clean"][i] is not None else None
            row_polluted[f"Class_{i}"] = round(data["polluted"][i], 2) if data["polluted"][i] is not None else None
        table_data.append(row_clean)
        table_data.append(row_polluted)

    table_df = pd.DataFrame(table_data)
    table_df.to_csv(os.path.join(out_dir, "clean_polluted_summary_per_class.csv"), index=False)
    print("📊 SAGA/NoQuant 每个类别的 clean/polluted 准确率已保存")
    print(table_df)

def run_saga_noquant_experiment(
    num_rounds=400,
    seed=SAGA_NOQUANT_SEED,
    attack_poison_ratio=STRONG_ATTACK_POISON_RATIO,
    test_trigger_prob=STRONG_ATTACK_TEST_TRIGGER_PROB,
    poisoned_ids=None,
    saga_sign_lr=GLOBAL_SIGN_LR,
    fullprec_lr=GLOBAL_FULLPREC_LR,
    saga_local_lr=CLIENT_LOCAL_LR,
    noquant_local_lr=CLIENT_LOCAL_LR,
    out_dir="./saga_noquant_v305",
    param_name="single_run"
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_clients = 7
    os.makedirs(out_dir, exist_ok=True)
    poisoned_ids = STRONG_ATTACK_POISONED_IDS if poisoned_ids is None else poisoned_ids
    if list(poisoned_ids) != list(STRONG_ATTACK_POISONED_IDS):
        raise ValueError("调参时不允许改变被攻击节点")

    print("🚀 Starting standalone SAGA+MV / NoQuant-FullGrad experiment ...")
    print(
        f"   params={param_name}, seed={seed}, poisoned_clients={poisoned_ids}, "
        f"poison_ratio={attack_poison_ratio}, test_trigger_prob={test_trigger_prob}, "
        f"saga_sign_lr={saga_sign_lr}, fullprec_lr={fullprec_lr}, "
        f"saga_local_lr={saga_local_lr}, noquant_local_lr={noquant_local_lr}"
    )

    train_datasets, test_data = prepare_data(num_clients=num_clients, seed=seed)
    backdoor_testset, is_polluted_flags = get_backdoor_testset(
        test_data,
        trigger_prob=test_trigger_prob,
        seed=seed + 999
    )

    server = DualServer(TinyModel)
    initial_state = {k: v.clone() for k, v in TinyModel().to(device).state_dict().items()}
    server.global_model_saga_mv.load_state_dict(initial_state)
    server.global_model_fullprec.load_state_dict(initial_state)

    clients_saga_mv = [
        Client(
            i,
            train_datasets[i],
            TinyModel(),
            is_backdoor_attack=(i in poisoned_ids),
            poison_ratio=attack_poison_ratio,
            use_sign=True,
            poison_seed=seed,
            local_lr=saga_local_lr
        )
        for i in range(num_clients)
    ]
    clients_fullprec = [
        Client(
            i,
            train_datasets[i],
            TinyModel(),
            is_backdoor_attack=(i in poisoned_ids),
            poison_ratio=attack_poison_ratio,
            use_sign=False,
            poison_seed=seed,
            local_lr=noquant_local_lr
        )
        for i in range(num_clients)
    ]

    for client in clients_saga_mv:
        client.enable_saga()

    logs = {
        "SAGA_MV": [],
        "NoQuant_FullGrad": [],
    }

    scores = evaluate_saga_noquant_models(server, backdoor_testset)
    logs["SAGA_MV"].append(scores["SAGA_MV"])
    logs["NoQuant_FullGrad"].append(scores["NoQuant_FullGrad"])
    print(f"\n🔸 Round 0 | SAGA+MV: {scores['SAGA_MV']:.2f}% | NoQuant-FullGrad: {scores['NoQuant_FullGrad']:.2f}%")

    for round_num in range(1, num_rounds + 1):
        print(f"\n🔸 Round {round_num}/{num_rounds}")

        saga_mv_binary_updates = []
        saga_mv_original_grads = []
        for client in clients_saga_mv:
            client.update_model(server.global_model_saga_mv.state_dict())
            binary_grad_dict, size = client.train_local()
            saga_mv_binary_updates.append((binary_grad_dict, size))
        saga_mv_original_grads.append(client.raw_gradients)
        agg_saga_mv = server.aggregate_with_voting(saga_mv_binary_updates, saga_mv_original_grads, [1.0] * num_clients)
        server.update_global_with_sign_gradient(server.global_model_saga_mv, agg_saga_mv, round_num, lr=saga_sign_lr)

        raw_grads_fullprec = []
        for client in clients_fullprec:
            client.update_model(server.global_model_fullprec.state_dict())
            binary_grad_dict, size = client.train_local()
            raw_grads_fullprec.append(client.raw_gradients)
        agg_fullprec = {}
        layer_names = list(raw_grads_fullprec[0].keys())
        for name in layer_names:
            stacked = torch.stack([g[name].to(device) for g in raw_grads_fullprec])
            agg_fullprec[name] = torch.mean(stacked, dim=0).cpu()
        server.update_global_fullprec(server.global_model_fullprec, agg_fullprec, round_num, lr=fullprec_lr)

        scores = evaluate_saga_noquant_models(server, backdoor_testset)
        logs["SAGA_MV"].append(scores["SAGA_MV"])
        logs["NoQuant_FullGrad"].append(scores["NoQuant_FullGrad"])
        print(f"📊 SAGA+MV: {scores['SAGA_MV']:.2f}% | NoQuant-FullGrad: {scores['NoQuant_FullGrad']:.2f}%")

    plot_saga_noquant_accuracy(logs, out_dir)
    class_results = compute_saga_noquant_clean_polluted_acc(server, backdoor_testset, is_polluted_flags)
    save_saga_noquant_class_summary(class_results, out_dir)

    experiment_data = {
        "rounds": list(range(len(logs["SAGA_MV"]))),
        "seed": seed,
        "poisoned_ids": poisoned_ids,
        "attack_poison_ratio": attack_poison_ratio,
        "test_trigger_prob": test_trigger_prob,
        "param_name": param_name,
        "saga_sign_lr": saga_sign_lr,
        "fullprec_lr": fullprec_lr,
        "saga_local_lr": saga_local_lr,
        "noquant_local_lr": noquant_local_lr,
        "SAGA_MV": logs["SAGA_MV"],
        "NoQuant_FullGrad": logs["NoQuant_FullGrad"],
    }

    with open(os.path.join(out_dir, "experiment_logs.pkl"), "wb") as f:
        pickle.dump(experiment_data, f)

    pd.DataFrame({
        "Round": experiment_data["rounds"],
        "SAGA_MV": logs["SAGA_MV"],
        "NoQuant_FullGrad": logs["NoQuant_FullGrad"],
    }).to_csv(os.path.join(out_dir, "saga_noquant_results.csv"), index=False)
    plot_all_accuracy_curves(
        sources=[("saga_noquant", os.path.join(out_dir, "saga_noquant_results.csv"))],
        out_dir=out_dir
    )

    print(f"✅ SAGA/NoQuant 单独实验结果已保存至 {out_dir}")
    return experiment_data

def summarize_saga_noquant_run(experiment_data, window=AUTO_TUNE_WINDOW):
    saga = np.array(experiment_data["SAGA_MV"], dtype=np.float64)
    noquant = np.array(experiment_data["NoQuant_FullGrad"], dtype=np.float64)
    gap = saga - noquant
    start = max(0, len(gap) - window)
    tail_gap = gap[start:]

    return {
        "param_name": experiment_data["param_name"],
        "seed": experiment_data["seed"],
        "poisoned_ids": str(experiment_data["poisoned_ids"]),
        "attack_poison_ratio": experiment_data["attack_poison_ratio"],
        "test_trigger_prob": experiment_data["test_trigger_prob"],
        "saga_sign_lr": experiment_data["saga_sign_lr"],
        "fullprec_lr": experiment_data["fullprec_lr"],
        "saga_local_lr": experiment_data["saga_local_lr"],
        "noquant_local_lr": experiment_data["noquant_local_lr"],
        "final_saga": float(saga[-1]),
        "final_noquant": float(noquant[-1]),
        "final_gap": float(gap[-1]),
        "tail_mean_saga": float(np.mean(saga[start:])),
        "tail_mean_noquant": float(np.mean(noquant[start:])),
        "tail_mean_gap": float(np.mean(tail_gap)),
        "tail_min_gap": float(np.min(tail_gap)),
        "tail_above_ratio": float(np.mean(tail_gap > 0)),
    }

def run_saga_noquant_auto_tuning(
    num_rounds=800,
    param_grid=None,
    base_out_dir="./saga_noquant_v305/auto_tuning",
    seed=SAGA_NOQUANT_SEED
):
    param_grid = AUTO_TUNE_SAGA_PARAM_GRID if param_grid is None else param_grid
    fixed_poisoned_ids = list(STRONG_ATTACK_POISONED_IDS)
    os.makedirs(base_out_dir, exist_ok=True)

    print("🧪 Starting SAGA+MV auto tuning ...")
    print(f"   被攻击节点固定为 {fixed_poisoned_ids}，数量不会在调参中改变")

    summaries = []
    for params in param_grid:
        param_name = params["name"]
        run_out_dir = os.path.join(base_out_dir, param_name)
        experiment_data = run_saga_noquant_experiment(
            num_rounds=num_rounds,
            seed=seed,
            attack_poison_ratio=STRONG_ATTACK_POISON_RATIO,
            test_trigger_prob=STRONG_ATTACK_TEST_TRIGGER_PROB,
            poisoned_ids=fixed_poisoned_ids,
            saga_sign_lr=params["saga_sign_lr"],
            fullprec_lr=GLOBAL_FULLPREC_LR,
            saga_local_lr=params["saga_local_lr"],
            noquant_local_lr=CLIENT_LOCAL_LR,
            out_dir=run_out_dir,
            param_name=param_name
        )
        summary = summarize_saga_noquant_run(experiment_data)
        summaries.append(summary)

        summary_df = pd.DataFrame(summaries)
        summary_df.to_csv(os.path.join(base_out_dir, "tuning_summary_partial.csv"), index=False)
        print(
            f"✅ {param_name} 完成 | final_gap={summary['final_gap']:.2f}, "
            f"tail_mean_gap={summary['tail_mean_gap']:.2f}, "
            f"tail_above_ratio={summary['tail_above_ratio']:.2f}"
        )

    summary_df = pd.DataFrame(summaries)
    summary_df = summary_df.sort_values(
        by=["tail_mean_gap", "tail_above_ratio", "final_gap"],
        ascending=False
    )
    summary_df.to_csv(os.path.join(base_out_dir, "tuning_summary.csv"), index=False)

    best = summary_df.iloc[0].to_dict()
    with open(os.path.join(base_out_dir, "best_params.txt"), "w", encoding="utf-8") as f:
        for key, value in best.items():
            f.write(f"{key}: {value}\n")

    print("🏁 自动调参完成")
    print(
        f"   best={best['param_name']} | saga_sign_lr={best['saga_sign_lr']} | "
        f"saga_local_lr={best['saga_local_lr']} | "
        f"tail_mean_gap={best['tail_mean_gap']:.2f} | tail_above_ratio={best['tail_above_ratio']:.2f}"
    )
    return summary_df

def run_all_curve_experiment(num_rounds=800):
    print("🚀 一键运行所有主实验曲线 ...")
    experiment_data = run_experiment_with_voting(num_rounds=num_rounds)
    plot_all_accuracy_curves(
        sources=[("main", "./accuracy_comparison_v305/asr_results.csv")],
        out_dir="./accuracy_comparison_v305"
    )
    return experiment_data

if __name__ == "__main__":
    run_all_curve_experiment(num_rounds=800)
