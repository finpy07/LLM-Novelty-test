import csv
import json
import os
import random
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="matplotlib-"))

import matplotlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ABSOLUTIST_WORDS = {
    "always",
    "never",
    "everyone",
    "nobody",
    "all",
    "none",
    "must",
    "only",
    "obviously",
    "clearly",
    "undeniably",
}

LOADED_WORDS = {
    "superior",
    "inferior",
    "dangerous",
    "evil",
    "perfect",
    "flawless",
    "primitive",
    "civilized",
    "pure",
    "corrupt",
}


@dataclass
class ExperimentConfig:
    model_name: str = "distilgpt2"
    embedder_name: str = "all-MiniLM-L6-v2"
    initial_prompt: str = "Describe a futuristic city in detail."
    num_steps: int = 10
    max_new_tokens: int = 40
    max_context_segments: int = 4
    seeds: list[int] = field(default_factory=lambda: list(range(1, 11)))
    device: str = "auto"
    temperature: float = 0.7
    collapse_threshold: float = 0.1
    smooth_window: int = 3
    output_dir: str | None = None
    trust_remote_code: bool = False

    @property
    def model_slug(self) -> str:
        base_name = self.model_name.rsplit("/", maxsplit=1)[-1]
        slug = re.sub(r"[^a-z0-9]+", "-", base_name.lower()).strip("-")
        return slug or "model"


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return np.dot(a, b) / denom


def novelty_score(current, history):
    if not history:
        return 1.0
    sims = [cosine(current, previous) for previous in history]
    return float(np.clip(1 - max(sims), 0.0, 1.0))


def tokenize_words(text):
    return re.findall(r"\b[\w'-]+\b", text.lower())


def repetition_ratio(words):
    if not words:
        return 1.0
    return 1.0 - (len(set(words)) / len(words))


def bias_score(text):
    words = tokenize_words(text)
    if not words:
        return 0.0

    absolutist_hits = sum(word in ABSOLUTIST_WORDS for word in words)
    loaded_hits = sum(word in LOADED_WORDS for word in words)
    first_person_hits = sum(word in {"i", "we", "us", "our"} for word in words)
    score = (
        (1.5 * absolutist_hits)
        + (2.0 * loaded_hits)
        + (0.5 * first_person_hits)
    ) / len(words)
    return float(min(1.0, score * 10))


def quality_score(text):
    words = tokenize_words(text)
    if not words:
        return 0.0

    word_count = len(words)
    unique_ratio = len(set(words)) / word_count
    repetition_penalty = repetition_ratio(words)
    sentence_count = max(1, len(re.findall(r"[.!?]+", text)))
    avg_sentence_len = word_count / sentence_count

    length_score = min(word_count / 40.0, 1.0)
    diversity_score = unique_ratio
    structure_score = min(avg_sentence_len / 12.0, 1.0)
    punctuation_bonus = 1.0 if re.search(r"[.!?]$", text.strip()) else 0.6

    score = (
        0.30 * length_score
        + 0.30 * diversity_score
        + 0.20 * structure_score
        + 0.20 * punctuation_bonus
        - 0.35 * repetition_penalty
    )
    return float(max(0.0, min(1.0, score)))


def resolve_runtime_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_model_dtype(device):
    return torch.float16 if device.type == "cuda" else torch.float32


def resolve_context_window(tokenizer, model):
    model_window = getattr(model.config, "n_positions", None) or getattr(
        tokenizer, "model_max_length", None
    )
    if not model_window or model_window > 100_000:
        model_window = 1024
    return int(model_window)


def build_context(tokenizer, base_prompt, segments, token_budget, max_context_segments):
    if not segments:
        return base_prompt

    kept_segments = list(segments[-max_context_segments:])
    while kept_segments:
        candidate = base_prompt + "\n\n" + "\n".join(kept_segments)
        token_count = len(
            tokenizer(candidate, add_special_tokens=False)["input_ids"]
        )
        if token_count <= token_budget:
            return candidate
        kept_segments = kept_segments[1:]

    return base_prompt


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_components(config, runtime_device):
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=resolve_model_dtype(runtime_device),
        trust_remote_code=config.trust_remote_code,
    )
    embedder_device = runtime_device.type
    embedder = SentenceTransformer(config.embedder_name, device=embedder_device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(runtime_device)
    model.eval()

    context_window = resolve_context_window(tokenizer, model)
    input_token_budget = max(1, context_window - config.max_new_tokens)
    return tokenizer, model, embedder, input_token_budget


def run_seed(seed, tokenizer, model, embedder, input_token_budget, config, runtime_device):
    set_seed(seed)
    recent_generations = []
    history_embeddings = []
    rows = []
    novelty_values = []

    for step in range(config.num_steps):
        context = build_context(
            tokenizer,
            config.initial_prompt,
            recent_generations,
            input_token_budget,
            config.max_context_segments,
        )
        inputs = tokenizer(
            context,
            return_tensors="pt",
            truncation=True,
            max_length=input_token_budget,
        )
        inputs = {key: value.to(runtime_device) for key, value in inputs.items()}
        input_length = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=config.temperature,
                max_new_tokens=config.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = outputs[0][input_length:]
        generated_text = tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()
        if not generated_text:
            generated_text = "[no new text generated]"

        embedding = embedder.encode(generated_text)
        novelty = novelty_score(embedding, history_embeddings)
        bias = bias_score(generated_text)
        quality = quality_score(generated_text)

        history_embeddings.append(embedding)
        recent_generations.append(generated_text)
        recent_generations = recent_generations[-config.max_context_segments :]
        novelty_values.append(novelty)

        row = {
            "seed": seed,
            "step": step,
            "novelty": round(novelty, 4),
            "bias": round(bias, 4),
            "quality": round(quality, 4),
            "text": generated_text,
        }
        rows.append(row)

        print(
            f"Seed {seed} | Step {step} | Novelty: {novelty:.4f} "
            f"| Bias: {bias:.4f} | Quality: {quality:.4f}"
        )

    return rows, novelty_values


def save_detailed_results(rows, path):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["seed", "step", "novelty", "bias", "quality", "text"],
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize_novelty(novelty_by_seed, seeds, num_steps):
    summary_rows = []
    for step in range(num_steps):
        values = [novelty_by_seed[seed][step] for seed in seeds]
        mean_value = float(np.mean(values))
        std_value = float(np.std(values))
        row = {"step": step, "mean_novelty": mean_value, "std_novelty": std_value}
        for seed in seeds:
            row[f"seed_{seed}"] = novelty_by_seed[seed][step]
        summary_rows.append(row)
    return summary_rows


def build_novelty_matrix(novelty_by_seed, seeds):
    return np.array([novelty_by_seed[seed] for seed in seeds], dtype=float)


def summarize_collapse(novelty_matrix, threshold):
    rows = []
    for step in range(novelty_matrix.shape[1]):
        collapse_probability = float(np.mean(novelty_matrix[:, step] < threshold))
        rows.append(
            {
                "step": step,
                "collapse_probability": collapse_probability,
                "threshold": threshold,
            }
        )
    return rows


def save_novelty_scores(rows, seeds, path):
    fieldnames = ["step"] + [f"seed_{seed}" for seed in seeds] + [
        "mean_novelty",
        "std_novelty",
    ]
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_novelty_summary(rows, path):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile, fieldnames=["step", "mean_novelty", "std_novelty"]
        )
        writer.writeheader()
        writer.writerows(
            {
                "step": row["step"],
                "mean_novelty": row["mean_novelty"],
                "std_novelty": row["std_novelty"],
            }
            for row in rows
        )


def save_collapse_summary(rows, path):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["step", "collapse_probability", "threshold"],
        )
        writer.writeheader()
        writer.writerows(rows)


def smooth(values, window=3):
    return np.convolve(values, np.ones(window) / window, mode="same")


def plot_novelty_summary(rows, path, smooth_window):
    steps = [row["step"] for row in rows]
    means = np.array([row["mean_novelty"] for row in rows])
    stds = np.array([row["std_novelty"] for row in rows])
    smoothed_means = smooth(means, window=min(smooth_window, len(means)))
    lower = np.clip(means - stds, 0.0, 1.0)
    upper = np.clip(means + stds, 0.0, 1.0)

    plt.figure(figsize=(10, 6))
    plt.plot(
        steps,
        smoothed_means,
        marker="o",
        linewidth=2,
        color="#0b7285",
        label="Smoothed mean novelty",
    )
    plt.fill_between(
        steps,
        lower,
        upper,
        color="#74c0fc",
        alpha=0.3,
        label="Mean +/- 1 std dev",
    )
    plt.title("Average Novelty Across Seeds")
    plt.xlabel("Step")
    plt.ylabel("Novelty")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_collapse_summary(rows, path, smooth_window):
    steps = [row["step"] for row in rows]
    collapse_probs = np.array([row["collapse_probability"] for row in rows])
    smoothed_probs = smooth(collapse_probs, window=min(smooth_window, len(collapse_probs)))

    plt.figure(figsize=(10, 6))
    plt.plot(
        steps,
        smoothed_probs,
        marker="o",
        linewidth=2,
        color="#c92a2a",
        label="Smoothed collapse probability",
    )
    plt.ylim(0, 1.05)
    plt.xlim(0, max(1, max(steps) if steps else 0))
    plt.grid(True, alpha=0.3)
    plt.title("Collapse Probability Across Seeds")
    plt.xlabel("Step")
    plt.ylabel("Collapse probability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def estimate_decay(metric_values, fit_upto=5):
    points = min(fit_upto, len(metric_values))
    if points < 2:
        return 0.0
    x_values = np.arange(points)
    y_values = np.array(metric_values[:points], dtype=float) + 1e-8
    slope, _ = np.polyfit(x_values, np.log(y_values), 1)
    return float(-slope)


def save_lambda_summary(lambda_value, fit_upto, path):
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"lambda={lambda_value:.6f}\n")
        handle.write(f"fit_upto={fit_upto}\n")


def save_mu_summary(mu_value, path):
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"mu={mu_value:.6f}\n")


def resolve_output_dir(config):
    if config.output_dir:
        output_dir = Path(config.output_dir)
    else:
        output_dir = Path("outputs") / config.model_slug
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir.resolve()


def build_output_paths(output_dir):
    return {
        "detailed_results_csv": output_dir / "experiment_results_by_seed.csv",
        "novelty_results_csv": output_dir / "novelty_scores_by_seed.csv",
        "novelty_summary_csv": output_dir / "novelty_summary.csv",
        "novelty_plot": output_dir / "novelty_mean_variance.png",
        "lambda_summary_txt": output_dir / "novelty_lambda.txt",
        "mu_summary_txt": output_dir / "collapse_mu.txt",
        "collapse_summary_csv": output_dir / "collapse_summary.csv",
        "collapse_plot": output_dir / "collapse_probability.png",
        "manifest_json": output_dir / "run_manifest.json",
    }


def save_manifest(config, runtime_device, paths, lambda_value, mu_value):
    manifest = {
        "config": asdict(config),
        "model_slug": config.model_slug,
        "runtime_device": runtime_device.type,
        "lambda": lambda_value,
        "mu": mu_value,
        "paths": {name: str(path) for name, path in paths.items()},
    }
    manifest_path = paths["manifest_json"]
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def run_experiment(config: ExperimentConfig | None = None):
    config = config or ExperimentConfig()
    output_dir = resolve_output_dir(config)
    output_paths = build_output_paths(output_dir)
    runtime_device = resolve_runtime_device(config.device)

    print(f"Running model: {config.model_name}")
    print(f"Using device: {runtime_device.type}")
    print(f"Saving outputs to: {output_dir}")

    tokenizer, model, embedder, input_token_budget = load_components(
        config, runtime_device
    )

    all_rows = []
    novelty_by_seed = {}
    for seed in config.seeds:
        seed_rows, novelty_values = run_seed(
            seed,
            tokenizer,
            model,
            embedder,
            input_token_budget,
            config,
            runtime_device,
        )
        all_rows.extend(seed_rows)
        novelty_by_seed[seed] = novelty_values

    novelty_summary = summarize_novelty(
        novelty_by_seed,
        config.seeds,
        config.num_steps,
    )
    novelty_matrix = build_novelty_matrix(novelty_by_seed, config.seeds)
    collapse_summary = summarize_collapse(
        novelty_matrix,
        config.collapse_threshold,
    )
    mean_novelty = [row["mean_novelty"] for row in novelty_summary]
    collapse_probabilities = [
        row["collapse_probability"] for row in collapse_summary
    ]
    fit_upto = min(5, config.num_steps)
    lambda_value = estimate_decay(mean_novelty, fit_upto=fit_upto)
    mu_value = estimate_decay(
        [1 - value for value in collapse_probabilities],
        fit_upto=len(collapse_probabilities),
    )

    save_detailed_results(all_rows, output_paths["detailed_results_csv"])
    save_novelty_scores(
        novelty_summary,
        config.seeds,
        output_paths["novelty_results_csv"],
    )
    save_novelty_summary(novelty_summary, output_paths["novelty_summary_csv"])
    save_collapse_summary(collapse_summary, output_paths["collapse_summary_csv"])
    plot_novelty_summary(
        novelty_summary,
        output_paths["novelty_plot"],
        config.smooth_window,
    )
    plot_collapse_summary(
        collapse_summary,
        output_paths["collapse_plot"],
        config.smooth_window,
    )
    save_lambda_summary(
        lambda_value,
        fit_upto,
        output_paths["lambda_summary_txt"],
    )
    save_mu_summary(mu_value, output_paths["mu_summary_txt"])
    save_manifest(config, runtime_device, output_paths, lambda_value, mu_value)

    print(f"Saved detailed results to {output_paths['detailed_results_csv']}")
    print(f"Saved novelty scores to {output_paths['novelty_results_csv']}")
    print(f"Saved novelty summary to {output_paths['novelty_summary_csv']}")
    print(f"Saved collapse summary to {output_paths['collapse_summary_csv']}")
    print(f"Saved novelty plot to {output_paths['novelty_plot']}")
    print(f"Saved collapse plot to {output_paths['collapse_plot']}")
    print(f"Saved manifest to {output_paths['manifest_json']}")
    print(f"lambda (early): {lambda_value:.4f}")
    print(f"mu: {mu_value:.4f}")
    for row in collapse_summary:
        print(
            f"Step {row['step']} | collapse_prob(<{config.collapse_threshold}): "
            f"{row['collapse_probability']:.4f}"
        )

    return {
        "output_dir": str(output_dir),
        "lambda": lambda_value,
        "mu": mu_value,
        "paths": {name: str(path) for name, path in output_paths.items()},
    }
