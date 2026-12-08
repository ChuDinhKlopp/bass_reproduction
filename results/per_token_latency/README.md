# Per-token latency

## Metric

Per-token latency (PTL) is the elapsed time to finish one request divided by
the number of output tokens that request generated. Lower is better:

```text
PTL_i (ms/token) = 1000 × completion_seconds_i / generated_token_counts_i
```

The timer starts at batch generation with fresh caches and ends when the
request finishes. It includes prompt processing and time spent waiting before
completion. **First** selects the earliest finishing request in each batch,
then averages its PTL across batches. **Last** selects the latest finishing
request. **All** averages PTL across every request. First/Last are selected by
completion time, not minimum/maximum PTL, so First may have a larger PTL than
Last when requests generate different token counts.

Each ratio is `AR PTL / method PTL` at the same batch size and category;
above 1× is better. PTL is not the reciprocal of aggregate throughput. The
[raw batch timing file](../optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl)
retains request completion times and generated-token counts. The
[aggregation code](../../experiments/timing/aggregate_raw_timing.py) computes
the three means.

## Experiment setting

| Setting | Value |
|---|---|
| Run | `20261208T045234Z-eager-1694326`; one completed repetition |
| Hardware | NVIDIA A100-SXM4-80GB, as reported for all configurations |
| Models | Qwen2.5-14B-Instruct target; Qwen2.5-0.5B-Instruct assistant |
| Precision and attention | BF16, SDPA; eager forwards, no manual CUDA Graph |
| Dataset | First 160 frozen HumanEval test tasks in dataset order; input SHA256 `51fc771c40aa5fc13f4e4afa43f8d16f4c2f55881a8b092c69cd4ac85b4d3a48` |
| Generation | Greedy; at most 256 new tokens; one warmup batch per shape |
| Configurations | Batch sizes 4, 8, 16; AR, cache-holes PAD, and fused-ragged SPLIT; fixed γ=2, 3, 4, 5 for PAD and SPLIT; 27 configurations total |

The same run supplies this folder and the [throughput view](../throughput/README.md).
Both PAD and fused SPLIT use the target-cache-holes pipeline. One repetition
does not establish run-to-run uncertainty. The older
[44-configuration eager run](../optimization_evolution/20261207_44_config_qwen14b_eager/)
includes adaptive variants on a different A100 variant and remains historical
evidence.

## Main result

[All-request mean PTL figure](all_mean_ptl.png) ([SVG](all_mean_ptl.svg)) ·
[First, Last, and All PTL figure](first_last_all_ptl.png)
([SVG](first_last_all_ptl.svg)) · [Full 27-row CSV](table.csv)

PTL values are ms/generated token; parentheses are the AR-to-method PTL
ratio. The **bold row** has the lowest **All** mean PTL within its batch
size. It need not be the row with the highest E2E throughput. Pass@1 is the
number of official HumanEval tasks passed out of 160.

<!-- BEGIN MAIN TABLE -->
| Batch | Method | γ | First PTL, ms/token | Last PTL, ms/token | All PTL, ms/token | Mean accepted length | Pass@1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | AR | — | 34.2 (1.00×) | 33.2 (1.00×) | 33.5 (1.00×) | — | 118/160 |
| 4 | PAD | 2 | 26.8 (1.28×) | 24.1 (1.38×) | 25.1 (1.34×) | 1.71 | 119/160 |
| 4 | PAD | 3 | 26.4 (1.30×) | 23.7 (1.40×) | 24.1 (1.39×) | 2.46 | 119/160 |
| 4 | PAD | 4 | 25.4 (1.35×) | 23.2 (1.43×) | 23.4 (1.43×) | 3.13 | 118/160 |
| 4 | PAD | 5 | 25.0 (1.37×) | 23.2 (1.43×) | 23.4 (1.43×) | 3.71 | 118/160 |
| 4 | Fused SPLIT | 2 | 25.9 (1.32×) | 22.6 (1.47×) | 23.7 (1.41×) | 1.72 | 119/160 |
| 4 | Fused SPLIT | 3 | 24.9 (1.37×) | 22.4 (1.49×) | 22.8 (1.47×) | 2.46 | 118/160 |
| **4** | **Fused SPLIT** | **4** | **24.8 (1.38×)** | **22.0 (1.51×)** | **22.3 (1.50×)** | **3.12** | **119/160** |
| 4 | Fused SPLIT | 5 | 24.2 (1.41×) | 22.3 (1.49×) | 22.4 (1.49×) | 3.73 | 120/160 |
| 8 | AR | — | 43.2 (1.00×) | 39.5 (1.00×) | 40.1 (1.00×) | — | 118/160 |
| 8 | PAD | 2 | 34.1 (1.27×) | 27.4 (1.44×) | 29.1 (1.38×) | 1.72 | 116/160 |
| 8 | PAD | 3 | 32.8 (1.32×) | 25.9 (1.52×) | 27.4 (1.47×) | 2.47 | 120/160 |
| 8 | PAD | 4 | 33.3 (1.30×) | 26.4 (1.49×) | 27.2 (1.47×) | 3.10 | 119/160 |
| 8 | PAD | 5 | 32.2 (1.34×) | 26.8 (1.47×) | 27.0 (1.48×) | 3.67 | 115/160 |
| 8 | Fused SPLIT | 2 | 32.8 (1.32×) | 24.9 (1.58×) | 27.4 (1.47×) | 1.71 | 115/160 |
| 8 | Fused SPLIT | 3 | 32.4 (1.33×) | 23.9 (1.65×) | 26.1 (1.53×) | 2.45 | 119/160 |
| **8** | **Fused SPLIT** | **4** | **31.8 (1.36×)** | **23.8 (1.66×)** | **25.5 (1.57×)** | **3.10** | **116/160** |
| 8 | Fused SPLIT | 5 | 32.2 (1.34×) | 25.7 (1.54×) | 26.0 (1.54×) | 3.67 | 118/160 |
| 16 | AR | — | 66.7 (1.00×) | 52.0 (1.00×) | 54.0 (1.00×) | — | 119/160 |
| 16 | PAD | 2 | 54.1 (1.23×) | 34.1 (1.52×) | 37.8 (1.43×) | 1.73 | 114/160 |
| 16 | PAD | 3 | 52.6 (1.27×) | 32.5 (1.60×) | 35.2 (1.53×) | 2.46 | 116/160 |
| 16 | PAD | 4 | 50.6 (1.32×) | 32.8 (1.59×) | 35.0 (1.55×) | 3.09 | 117/160 |
| 16 | PAD | 5 | 50.6 (1.32×) | 34.3 (1.52×) | 34.5 (1.57×) | 3.70 | 115/160 |
| 16 | Fused SPLIT | 2 | 52.2 (1.28×) | 29.8 (1.75×) | 34.1 (1.59×) | 1.72 | 114/160 |
| **16** | **Fused SPLIT** | **3** | **51.4 (1.30×)** | **29.5 (1.76×)** | **32.3 (1.67×)** | **2.45** | **116/160** |
| 16 | Fused SPLIT | 4 | 49.7 (1.34×) | 30.3 (1.72×) | 32.7 (1.65×) | 3.13 | 115/160 |
| 16 | Fused SPLIT | 5 | 49.6 (1.34×) | 32.2 (1.62×) | 32.4 (1.67×) | 3.68 | 116/160 |
<!-- END MAIN TABLE -->

Both figures and the [CSV](table.csv) include every γ=2–5 PAD and fused
SPLIT row, plus AR, for each batch size. The CSV preserves unrounded PTLs,
ratios, acceptance lengths, and pass@1 values.

## Reproduce

Regenerate both metric folders from the saved extended table on CPU:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
  python results/plot_metric_results.py
```

Recompute the PTL and throughput table from request-level timings:

```bash
python3 -m experiments.timing.aggregate_raw_timing \
  results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl \
  --scores results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/pass1_report.json \
  --output /tmp/bass-recomputed-timing.csv
```

Run the same experiment locally with the
[portable Python runner](../../bass_benchmark.py):

```bash
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json --plan
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-$(date +%Y%m%d-%H%M%S)
```

The runner writes every request's completion time and output-token count to
`raw_batches.jsonl`; `table_by_method.csv` and `table_extended.csv` contain
the recomputed First, Last, and All PTL. HumanEval scoring follows timing
and runs on CPU. Override model, dtype, device, inputs, or batch sizes in the
config or on the command line. See the
[runner guide](../../docs/PORTABLE_BENCHMARK.md).
