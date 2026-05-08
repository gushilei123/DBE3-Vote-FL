import pandas as pd
import matplotlib.pyplot as plt
from collections import OrderedDict
import os

# 🔒 全局绘图配置
plt.rcParams.update({
    "figure.autolayout": False,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "DejaVu Sans",
})

# 加载数据
df = pd.read_csv('./accuracy_comparison_v303/asr_results.csv')



rounds = df['Round'].tolist()

# 映射 CSV 中的列到图例名称
histories = OrderedDict([
    ("No Compression No Attack", df['No_compression_No_attack'].tolist()),
    ("DBE3-Vote (Ours)", df['DBE3_Vote'].tolist()),
    ("Compression No Attack", df['no_attack'].tolist()),
    ("SignSGD-MV", df['SignSGD_MV'].tolist()),
    ("SignSGD-FD", df['SignSGD_FD'].tolist()),
    ("NoQuant-FullGrad", df['NoQuant_FullGrad_Backdoor'].tolist()),
    ("SAGA+MV", df['SAGA_MV'].tolist()),
])

# 颜色配置：采用高对比度配色
colors = {
    "No Compression No Attack": "#2ca02c", # 绿色
    "DBE3-Vote (Ours)": "#1f77b4",         # 深蓝色（突出重点）
    "Compression No Attack": "#8c564b",    # 棕色
    "SignSGD-MV": "#17becf",               # 青色
    "SignSGD-FD": "#ff7f0e",               # 橙色
    "NoQuant-FullGrad": "#d62728",         # 红色（警戒色）
    "SAGA+MV": "#9467bd",                  # 紫色
}

def moving_average(values, window=5):
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        smoothed.append(sum(values[start:idx + 1]) / (idx - start + 1))
    return smoothed

plt.figure(figsize=(12, 7))

for label, values in histories.items():
    # 增加平滑度可以进一步减少视觉上的“剧烈波动”
    smoothed = moving_average(values, window=2) 
    plt.plot(
        rounds,
        smoothed,
        label=label,
        linewidth=2.5, # 加粗线条
        color=colors.get(label)
    )

plt.xlabel("Round")
plt.ylabel("Accuracy on Backdoor Testset (%)")
plt.title("Backdoor Resistance Analysis (0-350 Rounds)")


plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(loc='lower right', frameon=True)
plt.tight_layout()

os.makedirs("./accuracy_comparison_v303", exist_ok=True)
plt.savefig("./accuracy_comparison_v303/combined_accuracy_curve.png", dpi=300)
plt.close()

print("已保存：./accuracy_comparison_v303/combined_accuracy_curve.png")