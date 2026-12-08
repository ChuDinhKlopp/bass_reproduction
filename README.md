# BASS reproduction

This repository implements batched speculative decoding with PAD and SPLIT on
top of Hugging Face Transformers. It includes an autoregressive (AR) baseline,
correctness experiments, a standalone benchmark CLI, and the raw measurements
behind the reported figures. The current PAD path keeps rejected target K/V
slots masked; the current SPLIT path adds fused ragged attention to that PAD
pipeline.

## Start here

| Goal | File or command |
| --- | --- |
| Run a prompt or an exact-token smoke test | [bass_cli.py](bass_cli.py) |
| Measure AR, PAD, and fused SPLIT on frozen HumanEval inputs | [bass_benchmark.py](bass_benchmark.py) with [configs/humaneval_portable.json](configs/humaneval_portable.json) |
| See throughput and per-token latency | [Throughput](results/throughput/README.md) and [per-token latency](results/per_token_latency/README.md) |
| See how PAD and SPLIT were optimized | [PAD optimization](results/pad_optimization/README.md) and [SPLIT optimization](results/split_optimization/README.md) |
| Read the technical explanation | [Technical report](docs/TECHNICAL_REPORT.pdf), [source](docs/TECHNICAL_REPORT.md), and [implementation walkthrough](docs/PAD_SPLIT_IMPLEMENTATION_WALKTHROUGH.md) |
| View the presentation | [Presentation PDF](<docs/presentation/LV-LAB_ BASS REPRODUCTION.pdf>) |

## Setup

Use Python 3.13. [pyproject.toml](pyproject.toml) specifies the dependencies;
[uv.lock](uv.lock) pins their versions. The benchmark extra installs the
official HumanEval evaluator.

~~~bash
uv sync --frozen --extra benchmark
~~~

Model weights download from Hugging Face on first use. The default benchmark
uses a 14B target and a 0.5B assistant, so choose a machine with sufficient
GPU memory. The CLI accepts other devices, model pairs, and compatible frozen
inputs; see the [portable benchmark guide](docs/PORTABLE_BENCHMARK.md). No
notebook or cloud account is required for the Python CLI.

## Run a prompt or a correctness smoke test

[bass_cli.py](bass_cli.py) defaults to a pinned Qwen2.5-1.5B target and
Qwen2.5-0.5B assistant. Choose ar, pad, or split for a prompt:

~~~bash
uv run --frozen python bass_cli.py generate \
  --method pad --prompt 'Explain speculative decoding.' --max-new-tokens 32
~~~

The smoke configuration compares AR, PAD, and SPLIT token IDs on four
requests. It selects CUDA; override the config or flags for another device.

~~~bash
uv run --frozen python bass_cli.py --config configs/smoke.json
~~~

The help for [bass_cli.py](bass_cli.py) lists its generate, smoke, benchmark,
and adaptive commands. [configs/main.json](configs/main.json) and
[configs/adaptive.json](configs/adaptive.json) drive the earlier
CNN/DailyMail timing and adaptive sweeps. They produce JSON under ignored
results/generated/ and use the 1.5B/0.5B CLI defaults.

Run those earlier protocols and render their JSON figures with:

~~~bash
uv run --frozen python bass_cli.py --config configs/main.json
uv run --frozen python bass_cli.py --config configs/adaptive.json
uv run --frozen python plot_results.py \
  --main results/generated/main.json \
  --adaptive results/generated/adaptive.json
~~~

These commands produce the earlier CNN/DailyMail experiment, not the 14B
HumanEval result shown below.

## Reproduce the main HumanEval measurements

The current [benchmark configuration](configs/humaneval_portable.json) pins
Qwen2.5-14B-Instruct target revision
cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 and Qwen2.5-0.5B-Instruct
assistant revision 7ae557604adf67be50417f59c2c2f167def9a775. It uses
the first 160 [frozen HumanEval tasks](experiments/inputs/frozen_humaneval_all164_7b.json),
greedy decoding, BF16 SDPA, 256 maximum output tokens, batch sizes 4/8/16,
draft lengths 2/3/4/5, and one timed repetition per configuration. The
similar input field holds the full HumanEval prompts, which vary in length.

Check the input hash and planned 27 configurations without loading models:

~~~bash
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json --plan
~~~

Run the benchmark locally. Use a new output directory for each run:

~~~bash
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-local
~~~

The runner saves raw_batches.jsonl with per-request completion times and
token counts, completions/*.jsonl, scores.json, table_by_method.csv, and
table_extended.csv. Model loading, warmup, text decoding, and HumanEval
scoring are outside the timed generation interval. Use --methods,
--batch-sizes, --gammas, --input-count, and --no-score for a smaller
local run. All flags and output fields are described in the
[benchmark guide](docs/PORTABLE_BENCHMARK.md).

The published [27-configuration run](results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/README.md)
was measured on an NVIDIA A100-SXM4-80GB with eager model forwards. Its
[raw batches](results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl),
[combined table](results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/table_extended.csv),
and [HumanEval scores](results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/pass1_report.json)
are checked in. Results on another machine will have different timing.

## Rebuild tables and figures from saved data

No GPU is needed to recompute metrics from the archived per-batch records:

~~~bash
uv run --frozen python -m experiments.timing.aggregate_raw_timing \
  results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl \
  --scores results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/pass1_report.json \
  --output results/generated/recomputed.csv
~~~

The command writes a paired AR/PAD comparison and
results/generated/recomputed_by_method.csv. To regenerate the main
throughput and per-token-latency figures from the archived combined table:

~~~bash
uv run --frozen python results/plot_metric_results.py \
  --source results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/table_extended.csv \
  --output-root results/generated/main-figures
~~~

The plotter expects the full 27-configuration grid. The resulting CSVs and
PNG/SVG figures are placed in results/generated/main-figures/. For the
optimization ablation charts, run
python results/pad_optimization/plot.py or
python results/split_optimization/plot.py; their READMEs identify the
source snapshots and commands.

| Result-producing file | Input → output |
| --- | --- |
| [bass_benchmark.py](bass_benchmark.py) | Frozen HumanEval token IDs → raw per-batch JSONL, completions, scores, and tables |
| [experiments/timing/aggregate_raw_timing.py](experiments/timing/aggregate_raw_timing.py) | Saved raw batch JSONL and scores → recomputed throughput/PTL CSV and Markdown |
| [results/plot_metric_results.py](results/plot_metric_results.py) | Full 27-row table → throughput and PTL figures, CSVs, and README tables |
| [results/pad_optimization/plot.py](results/pad_optimization/plot.py) | Saved PAD ablation snapshots → optimization figures and tables |
| [results/split_optimization/plot.py](results/split_optimization/plot.py) | Saved SPLIT ablation snapshots → optimization figures and tables |
| [plot_results.py](plot_results.py) | Earlier CNN/DailyMail main/adaptive JSON → assignment figures |

## Repository map

| Path | Role |
| --- | --- |
| [bass/pad_assisted_decoding.py](bass/pad_assisted_decoding.py) | Per-request draft acceptance, token packing, cache validity, assistant-cache synchronization, stopping, and adaptive draft-length control |
| [bass/split_assisted_decoding.py](bass/split_assisted_decoding.py) | SPLIT attention dispatch around the shared PAD generation pipeline |
| [bass/fused_ragged_attention.py](bass/fused_ragged_attention.py) | Fused ragged attention kernel used by the current SPLIT variant |
| [bass/integration.py](bass/integration.py) | Temporarily patches the assisted-decoding method and validates shared tokenization |
| [bass/fixed_width_pad_assisted_decoding.py](bass/fixed_width_pad_assisted_decoding.py), [bass/cuda_graph_forward.py](bass/cuda_graph_forward.py) | Experimental fixed-width and CUDA Graph components; excluded from the main benchmark |
| [experiments/](experiments/README.md) | Frozen inputs, correctness tests, adaptive tests, attention ablations, timing, profiling, and result aggregation; each suite has its own README |
| [configs/](configs/humaneval_portable.json) | JSON settings for the portable HumanEval run and earlier smoke/main/adaptive CLI runs |
| [results/](results/README.md) | Curated raw evidence, tables, figures, throughput/PTL views, and optimization history |
| [docs/](docs/PORTABLE_BENCHMARK.md) | Assignment explanation, technical report, presentation, and detailed benchmark instructions |
| [hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb](hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb) | Historical notebook harness; [modal_runner/](modal_runner/README.md) and [run_nb_on_kaggle.sh](run_nb_on_kaggle.sh) submit it to their respective providers |

## Interpretation and provenance

Throughput is generated output tokens divided by synchronized batch elapsed
time. First-round throughput includes prompt processing; it is not isolated
prefill throughput. Per-token latency divides each request's completion time
by its generated-token count. The [throughput](results/throughput/README.md)
and [latency](results/per_token_latency/README.md) READMEs define their
aggregations and show all 27 rows. The main run has one timed repetition, so
it does not establish run-to-run uncertainty. BF16 execution shapes can also
change close argmax ties; pass@1 is reported alongside, not in place of,
exact-token correctness tests.

The reproduction reuses Transformers GenerationMixin, its assistant
candidate generator and DynamicCache, and the stock Qwen2 model layers.
The PAD/SPLIT control, cache handling, fused attention, diagnostics, and
measurement code are implemented here. The
[paper summary and design note](docs/PAPER_SUMMARY_AND_DESIGN_NOTE.md) and
[implementation walkthrough](docs/PAD_SPLIT_IMPLEMENTATION_WALKTHROUGH.md)
explain that boundary in detail.
