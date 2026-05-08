import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


WINDOW = 9
SHOW_RAW = False
OUTPUT_DIR = (
    "/content/drive/MyDrive/combined_results"
    if os.path.exists("/content/drive/MyDrive")
    else "combined_results"
)

RUNS = [
    ("Original", "original_results/accuracy_log.csv"),
    ("NoQuant-Clean", "noquant_clean_results/accuracy_log.csv"),
    ("NoQuant-FullGrad", "noquant_fullgrad_results/accuracy_log.csv"),
    ("SignSGD-MV", "signsgd_mv_results/accuracy_log.csv"),
    ("SignSGD-FD", "signsgd-fd_results/accuracy_log.csv"),
    ("SAGA-MV", "saga_mv_results/accuracy_log.csv"),
    ("DBE3-Vote", "dbe3_vote_results/accuracy_log.csv"),
]


def read_accuracy_csv(path):
    rounds = []
    accuracies = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rounds.append(int(row["round"]))
            accuracies.append(float(row["accuracy"]))
    return rounds, accuracies


def centered_moving_average(values, window):
    if window <= 1 or len(values) <= 2:
        return list(values)
    if window % 2 == 0:
        window += 1

    half = window // 2
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - half)
        end = min(len(values), idx + half + 1)
        smoothed.append(sum(values[start:end]) / (end - start))
    return smoothed


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6.6))
    colors = {
        "Original": "#0072B2",
        "NoQuant-Clean": "#E69F00",
        "NoQuant-FullGrad": "#009E73",
        "SignSGD-MV": "#CC79A7",
        "SignSGD-FD": "#D55E00",
        "SAGA-MV": "#56B4E9",
        "DBE3-Vote": "#000000",
    }
    max_round = 0

    for label, csv_path in RUNS:
        if not os.path.exists(csv_path):
            print(f"Skip missing file: {csv_path}")
            continue

        rounds, accuracies = read_accuracy_csv(csv_path)
        smoothed = centered_moving_average(accuracies, WINDOW)
        final_acc = accuracies[-1] if accuracies else 0.0
        color = colors.get(label)
        max_round = max(max_round, max(rounds) if rounds else 0)

        if SHOW_RAW:
            ax.plot(rounds, accuracies, color=color, alpha=0.10, linewidth=0.9)
        ax.plot(
            rounds,
            smoothed,
            color=color,
            linewidth=2.6,
            label=f"{label} ({final_acc:.2f}%)",
        )

    ax.set_title(f"Accuracy Comparison (smoothed, window={WINDOW})", fontsize=15, pad=12)
    ax.set_xlabel("Round", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)

    ax.set_xlim(-10, max_round + 10)
    ax.set_ylim(0, 100)
    ax.margins(x=0, y=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("#333333")

    ax.set_xticks(range(0, max_round + 1, 50))
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="both", which="major", labelsize=10, width=1.0, length=4)
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.28)
    ax.set_axisbelow(True)

    legend = ax.legend(
        loc="lower right",
        fontsize=9,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
    )
    legend.get_frame().set_linewidth(0.8)
    fig.tight_layout()

    png_path = os.path.join(OUTPUT_DIR, "all_accuracy_smoothed.png")
    pdf_path = os.path.join(OUTPUT_DIR, "all_accuracy_smoothed.pdf")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
