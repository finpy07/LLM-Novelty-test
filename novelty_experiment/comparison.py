import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="matplotlib-"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_summary(path):
    steps = []
    means = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            steps.append(int(row["step"]))
            means.append(float(row["mean_novelty"]))
    return steps, means


def resolve_summary_path(path_like):
    path = Path(path_like)
    if path.is_dir():
        return path / "novelty_summary.csv"
    return path


def compare_novelty_summaries(summary_a, summary_b, label_a, label_b, output_path):
    summary_a = resolve_summary_path(summary_a)
    summary_b = resolve_summary_path(summary_b)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    steps_a, means_a = load_summary(summary_a)
    steps_b, means_b = load_summary(summary_b)

    plt.figure(figsize=(10, 6))
    plt.plot(steps_a, means_a, marker="o", linewidth=2, label=label_a)
    plt.plot(steps_b, means_b, marker="s", linewidth=2, label=label_b)
    plt.title(f"{label_a} vs {label_b} Mean Novelty")
    plt.xlabel("Step")
    plt.ylabel("Mean novelty")
    plt.ylim(0, 1.05)
    plt.xlim(0, max(1, max(steps_a + steps_b)))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved comparison plot to {output_path}")
    return str(output_path.resolve())
