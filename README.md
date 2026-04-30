# LLM Novelty Experiment

This project runs a repeated-generation novelty experiment for autoregressive language models, writes all metrics to disk, and can compare novelty curves across runs.

## Local Usage

Install the package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run a single model:

```bash
python main.py run --model-name distilgpt2 --output-dir outputs/distilgpt2
```

Run the Colab-friendly default pipeline:

```bash
python main.py pipeline --base-output-dir outputs
```

Compare two completed runs:

```bash
python main.py compare outputs/distilgpt2 outputs/gpt2 --label-a distilgpt2 --label-b gpt2 --output outputs/comparisons/distilgpt2_vs_gpt2.png
```

## Output Layout

Each run writes to its own directory under `outputs/` unless `--output-dir` is provided.

Generated files:

- `experiment_results_by_seed.csv`
- `novelty_scores_by_seed.csv`
- `novelty_summary.csv`
- `collapse_summary.csv`
- `novelty_mean_variance.png`
- `collapse_probability.png`
- `novelty_lambda.txt`
- `collapse_mu.txt`
- `run_manifest.json`

## Google Colab

Open [colab_run.ipynb](/Users/syedahmadulhoque/llm-novelty-test/colab_run.ipynb:1) in Colab after cloning or uploading the repository into `/content/llm-novelty-test`.

The notebook does four things:

1. mounts Google Drive,
2. installs Colab-safe dependencies,
3. runs the experiment with lightweight defaults,
4. saves outputs into Google Drive so the results persist after the runtime stops.

Default notebook settings:

- model: `distilgpt2`
- outputs root: `/content/drive/MyDrive/llm-novelty-test-outputs`
- repo path: `/content/llm-novelty-test`

To compare two models in Colab, change:

```python
MODELS = ["distilgpt2", "gpt2"]
```

Then rerun the execution cell. The notebook will also render the first generated plot it finds and create a zip archive of the saved outputs.
