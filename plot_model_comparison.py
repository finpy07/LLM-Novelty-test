import sys

from novelty_experiment.cli import main


if __name__ == "__main__":
    args = sys.argv[1:] or [
        "outputs/gpt2",
        "outputs/distilgpt2",
        "--label-a",
        "gpt2",
        "--label-b",
        "distilgpt2",
        "--output",
        "outputs/comparisons/gpt2_vs_distilgpt2_novelty_comparison.png",
    ]
    raise SystemExit(main(["compare", *args]))
