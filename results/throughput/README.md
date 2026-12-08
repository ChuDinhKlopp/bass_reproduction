# Output throughput

## Metric

Throughput is **generated output tokens divided by elapsed time**, in
tokens/s; higher is better. For each configuration, tokens and time are summed
over all timed batches before dividing:

- **End-to-end (E2E):** all generated tokens / synchronized batch time, from
  fresh caches through generation completion.
- **First round:** tokens committed by the first AR step or first PAD/SPLIT
  speculative round / time from batch start through that commit. This includes
  prompt processing, and speculative methods can commit several tokens.
- **Later rounds:** tokens committed after the first round / elapsed time from
  the first commit through synchronized completion.

These rates cannot be added. Each ratio is the method's rate divided by AR's
rate at the **same batch size and phase**. The first-round rate is not isolated
target prefill throughput. Mean accepted length counts accepted draft tokens
per request round; AR has no draft acceptance.

The [raw per-batch timings](../optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl)
retain the token counts and phase durations. The
[aggregation code](../../experiments/timing/aggregate_raw_timing.py) implements
the sums and divisions.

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

Both PAD and fused SPLIT use the target-cache-holes pipeline in this run.
The one-repetition figures do not show run-to-run uncertainty. An earlier
[44-configuration eager run](../optimization_evolution/20261207_44_config_qwen14b_eager/)
with adaptive methods and a different A100 variant remains as historical
evidence; its rates are not pooled with the table below.

## Main result

[E2E throughput figure](e2e_throughput.png) ([SVG](e2e_throughput.svg)) ·
[E2E, first-round, and later-round speedup figure](phase_speedup.png)
([SVG](phase_speedup.svg)) · [Full 27-row CSV](table.csv)

Each value in parentheses is speedup over AR for its batch and phase. The
**bold row** has the highest E2E throughput within its batch size. Pass@1 is
the number of official HumanEval tasks passed out of 160.

<!-- BEGIN MAIN TABLE -->
| Batch | Method | γ | E2E tok/s | First round tok/s | Later tok/s | Mean accepted length | Pass@1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | AR | — | 74.3 (1.00×) | 26.6 (1.00×) | 75.4 (1.00×) | — | 118/160 |
| 4 | PAD | 2 | 104.5 (1.41×) | 50.1 (1.88×) | 106.6 (1.42×) | 1.71 | 119/160 |
| 4 | PAD | 3 | 110.7 (1.49×) | 60.2 (2.26×) | 113.0 (1.50×) | 2.46 | 119/160 |
| 4 | PAD | 4 | 112.2 (1.51×) | 61.9 (2.33×) | 114.7 (1.52×) | 3.13 | 118/160 |
| 4 | PAD | 5 | 113.7 (1.53×) | 63.2 (2.38×) | 116.4 (1.54×) | 3.71 | 118/160 |
| 4 | Fused SPLIT | 2 | 112.7 (1.52×) | 47.5 (1.79×) | 115.7 (1.54×) | 1.72 | 119/160 |
| 4 | Fused SPLIT | 3 | 115.2 (1.55×) | 57.3 (2.16×) | 118.0 (1.57×) | 2.46 | 118/160 |
| 4 | Fused SPLIT | 4 | 118.5 (1.60×) | 59.5 (2.24×) | 121.7 (1.62×) | 3.12 | 119/160 |
| **4** | **Fused SPLIT** | **5** | **121.2 (1.63×)** | **60.6 (2.28×)** | **124.7 (1.65×)** | **3.73** | **120/160** |
| 8 | AR | — | 111.0 (1.00×) | 26.4 (1.00×) | 113.9 (1.00×) | — | 118/160 |
| 8 | PAD | 2 | 160.8 (1.45×) | 52.4 (1.99×) | 167.0 (1.47×) | 1.72 | 116/160 |
| 8 | PAD | 3 | 174.9 (1.58×) | 64.8 (2.46×) | 182.1 (1.60×) | 2.47 | 120/160 |
| 8 | PAD | 4 | 172.5 (1.55×) | 68.3 (2.59×) | 179.5 (1.58×) | 3.10 | 119/160 |
| 8 | PAD | 5 | 172.4 (1.55×) | 71.4 (2.71×) | 179.4 (1.57×) | 3.67 | 115/160 |
| 8 | Fused SPLIT | 2 | 173.1 (1.56×) | 49.2 (1.87×) | 181.5 (1.59×) | 1.71 | 115/160 |
| 8 | Fused SPLIT | 3 | 187.1 (1.69×) | 60.9 (2.31×) | 196.7 (1.73×) | 2.45 | 119/160 |
| **8** | **Fused SPLIT** | **4** | **192.9 (1.74×)** | **64.5 (2.45×)** | **203.0 (1.78×)** | **3.10** | **116/160** |
| 8 | Fused SPLIT | 5 | 178.6 (1.61×) | 67.3 (2.55×) | 187.1 (1.64×) | 3.67 | 118/160 |
| 16 | AR | — | 152.3 (1.00×) | 25.0 (1.00×) | 158.9 (1.00×) | — | 119/160 |
| 16 | PAD | 2 | 233.9 (1.54×) | 52.0 (2.08×) | 249.8 (1.57×) | 1.73 | 114/160 |
| 16 | PAD | 3 | 244.2 (1.60×) | 65.4 (2.62×) | 261.0 (1.64×) | 2.46 | 116/160 |
| 16 | PAD | 4 | 244.9 (1.61×) | 70.2 (2.81×) | 261.8 (1.65×) | 3.09 | 117/160 |
| 16 | PAD | 5 | 250.4 (1.64×) | 74.4 (2.98×) | 268.5 (1.69×) | 3.70 | 115/160 |
| 16 | Fused SPLIT | 2 | 269.4 (1.77×) | 48.5 (1.94×) | 293.6 (1.85×) | 1.72 | 114/160 |
| **16** | **Fused SPLIT** | **3** | **279.9 (1.84×)** | **61.0 (2.45×)** | **306.0 (1.93×)** | **2.45** | **116/160** |
| 16 | Fused SPLIT | 4 | 277.6 (1.82×) | 65.7 (2.63×) | 302.8 (1.90×) | 3.13 | 115/160 |
| 16 | Fused SPLIT | 5 | 262.7 (1.72×) | 70.1 (2.81×) | 284.2 (1.79×) | 3.68 | 116/160 |
<!-- END MAIN TABLE -->

The E2E chart shows all nine configurations per batch: AR, PAD γ2–γ5, and
fused SPLIT γ2–γ5. The phase figure shows every configuration's three
speedup ratios. The [CSV](table.csv) preserves the unrounded rates, ratios,
acceptance lengths, and pass@1 values.

## Reproduce

Regenerate both metric folders from the saved extended table on CPU:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
  python results/plot_metric_results.py
```

Recompute the extended timing table independently from the request-level
batch records and saved pass@1 scores:

```bash
python3 -m experiments.timing.aggregate_raw_timing \
  results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/raw_batches.jsonl \
  --scores results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/pass1_report.json \
  --output /tmp/bass-recomputed-timing.csv
```

For a fresh measurement on a machine with enough memory for Qwen2.5-14B and
0.5B, use the [portable Python runner](../../bass_benchmark.py). Its
[configuration](../../configs/humaneval_portable.json) reproduces the 27
configurations above. Run from the repository root:

```bash
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json --plan
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-$(date +%Y%m%d-%H%M%S)
```

The output directory contains `raw_batches.jsonl`, per-task completions,
`scores.json`, `table_by_method.csv`, and `table_extended.csv`. Generation is
timed before HumanEval scoring; the scorer runs Python tests on CPU. Pass
`--device cpu --dtype float32` or override models and inputs for another
machine. Different hardware and model pairs will produce different rates.
See the [runner guide](../../docs/PORTABLE_BENCHMARK.md) for options and
plotting.
