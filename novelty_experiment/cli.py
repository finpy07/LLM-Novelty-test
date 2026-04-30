import argparse
from pathlib import Path

from .comparison import compare_novelty_summaries
from .experiment import ExperimentConfig, run_experiment


DEFAULT_PIPELINE_MODELS = ["distilgpt2"]


def parse_seeds(seed_text):
    values = []
    for chunk in seed_text.split(","):
        chunk = chunk.strip()
        if chunk:
            values.append(int(chunk))
    if not values:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    return values


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return parsed


def build_common_parser(parser):
    parser.add_argument("--model-name", default="distilgpt2")
    parser.add_argument("--embedder-name", default="all-MiniLM-L6-v2")
    parser.add_argument(
        "--initial-prompt",
        default="Describe a futuristic city in detail.",
    )
    parser.add_argument("--num-steps", type=positive_int, default=10)
    parser.add_argument("--max-new-tokens", type=positive_int, default=40)
    parser.add_argument("--max-context-segments", type=positive_int, default=4)
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("1,2,3,4,5,6,7,8,9,10"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--collapse-threshold", type=float, default=0.1)
    parser.add_argument("--smooth-window", type=positive_int, default=3)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
    )


def config_from_args(args, model_name=None, output_dir=None):
    return ExperimentConfig(
        model_name=model_name or args.model_name,
        embedder_name=args.embedder_name,
        initial_prompt=args.initial_prompt,
        num_steps=args.num_steps,
        max_new_tokens=args.max_new_tokens,
        max_context_segments=args.max_context_segments,
        seeds=args.seeds,
        device=args.device,
        temperature=args.temperature,
        collapse_threshold=args.collapse_threshold,
        smooth_window=args.smooth_window,
        output_dir=output_dir if output_dir is not None else args.output_dir,
        trust_remote_code=args.trust_remote_code,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run and compare novelty experiments for language models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one novelty experiment.")
    build_common_parser(run_parser)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two novelty summary CSV files or run directories.",
    )
    compare_parser.add_argument("summary_a")
    compare_parser.add_argument("summary_b")
    compare_parser.add_argument("--label-a", default="Model A")
    compare_parser.add_argument("--label-b", default="Model B")
    compare_parser.add_argument(
        "--output",
        default="outputs/comparisons/model_a_vs_model_b_novelty_comparison.png",
    )

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run multiple models and optionally generate a comparison plot.",
    )
    pipeline_parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_PIPELINE_MODELS,
    )
    pipeline_parser.add_argument(
        "--base-output-dir",
        default="outputs",
    )
    pipeline_parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="Skip the final comparison plot.",
    )
    pipeline_parser.add_argument(
        "--comparison-output",
        default=None,
    )
    build_common_parser(pipeline_parser)

    return parser


def run_command(args):
    result = run_experiment(config_from_args(args))
    print(f"Run complete. Output directory: {result['output_dir']}")
    return 0


def compare_command(args):
    compare_novelty_summaries(
        args.summary_a,
        args.summary_b,
        args.label_a,
        args.label_b,
        args.output,
    )
    return 0


def pipeline_command(args):
    base_output_dir = Path(args.base_output_dir)
    run_results = []

    for model_name in args.models:
        model_slug = ExperimentConfig(model_name=model_name).model_slug
        output_dir = base_output_dir / model_slug
        config = config_from_args(
            args,
            model_name=model_name,
            output_dir=str(output_dir),
        )
        run_results.append(run_experiment(config))

    if args.skip_compare or len(run_results) < 2:
        return 0

    first_slug = ExperimentConfig(model_name=args.models[0]).model_slug
    second_slug = ExperimentConfig(model_name=args.models[1]).model_slug
    comparison_output = args.comparison_output or str(
        base_output_dir
        / "comparisons"
        / f"{first_slug}_vs_{second_slug}_novelty_comparison.png"
    )
    compare_novelty_summaries(
        run_results[0]["paths"]["novelty_summary_csv"],
        run_results[1]["paths"]["novelty_summary_csv"],
        args.models[0],
        args.models[1],
        comparison_output,
    )
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return run_command(args)
    if args.command == "compare":
        return compare_command(args)
    if args.command == "pipeline":
        return pipeline_command(args)

    parser.error(f"Unsupported command: {args.command}")
