import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW = 9
SHOW_RAW = False
OUTPUT_DIR = (
    "/content/drive/MyDrive/mao4_outputs/noniid/combined_results"
    if os.path.exists("/content/drive/MyDrive")
    else os.path.join(BASE_DIR, "combined_results")
)

RUNS = [
    ("Original", "original_noniid_results/accuracy_log.csv"),
    ("NoQuant-Clean", "noquant_clean_noniid_results/accuracy_log.csv"),
    ("NoQuant-FullGrad", "noquant_fullgrad_noniid_results/accuracy_log.csv"),
    ("SignSGD-FD-LogitWeight", "signsgd_fd_new_logit_weight_noniid_results/accuracy_log.csv"),
    ("SignSGD-MV", "signsgd_mv_noniid_results/accuracy_log.csv"),
    ("SAGA-MV", "saga_mv_noniid_results/accuracy_log.csv"),
    ("DBE3-Vote", "dbe3_vote_noniid_results/accuracy_log.csv"),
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


def save_combined_csv(rows, summary_rows):
    combined_path = os.path.join(OUTPUT_DIR, "combined_accuracy_long.csv")
    summary_path = os.path.join(OUTPUT_DIR, "combined_accuracy_summary.csv")

    with open(combined_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "round", "accuracy", "smoothed_accuracy"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "num_points", "final_round", "final_accuracy", "best_round", "best_accuracy"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    return combined_path, summary_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig = ax = None
    if plt is not None:
        fig, ax = plt.subplots(figsize=(12, 6.6))

    colors = {
        "Original": "#0072B2",
        "NoQuant-Clean": "#E69F00",
        "NoQuant-FullGrad": "#009E73",
        "SignSGD-FD-LogitWeight": "#D55E00",
        "SignSGD-MV": "#CC79A7",
        "SAGA-MV": "#6A3D9A",
        "DBE3-Vote": "#000000",
    }
    max_round = 0
    combined_rows = []
    summary_rows = []

    for label, relative_csv_path in RUNS:
        csv_path = os.path.join(BASE_DIR, relative_csv_path)
        if not os.path.exists(csv_path):
            print(f"Skip missing file: {csv_path}")
            continue

        rounds, accuracies = read_accuracy_csv(csv_path)
        if not rounds:
            print(f"Skip empty file: {csv_path}")
            continue

        smoothed = centered_moving_average(accuracies, WINDOW)
        final_acc = accuracies[-1]
        best_idx = max(range(len(accuracies)), key=lambda idx: accuracies[idx])
        color = colors.get(label)
        max_round = max(max_round, max(rounds))

        for round_num, accuracy, smooth_acc in zip(rounds, accuracies, smoothed):
            combined_rows.append(
                {
                    "method": label,
                    "round": round_num,
                    "accuracy": f"{accuracy:.4f}",
                    "smoothed_accuracy": f"{smooth_acc:.4f}",
                }
            )

        summary_rows.append(
            {
                "method": label,
                "num_points": len(rounds),
                "final_round": rounds[-1],
                "final_accuracy": f"{final_acc:.4f}",
                "best_round": rounds[best_idx],
                "best_accuracy": f"{accuracies[best_idx]:.4f}",
            }
        )

        if ax is not None:
            if SHOW_RAW:
                ax.plot(rounds, accuracies, color=color, alpha=0.10, linewidth=0.9)
            ax.plot(
                rounds,
                smoothed,
                color=color,
                linewidth=2.6,
                label=f"{label} ({final_acc:.2f}%)",
            )

    if ax is not None:
        ax.set_title(f"Non-IID Accuracy Comparison (smoothed, window={WINDOW})", fontsize=15, pad=12)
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

    combined_path, summary_path = save_combined_csv(combined_rows, summary_rows)

    if ax is not None:
        print(f"Saved PNG: {png_path}")
        print(f"Saved PDF: {pdf_path}")
    else:
        print("Skipped plot export: matplotlib is not installed.")
    print(f"Saved combined CSV: {combined_path}")
    print(f"Saved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
