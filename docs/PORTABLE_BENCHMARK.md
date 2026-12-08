# Portable BASS benchmark

[`bass_benchmark.py`](../bass_benchmark.py) runs the HumanEval timing and
pass@1 protocol directly in Python. It does not depend on a notebook,
Kaggle, or Modal. It supports AR, current cache-holes PAD, and current
fused-ragged SPLIT. The checked-in
[`humaneval_portable.json`](../configs/humaneval_portable.json) selects the
27 configurations in the main throughput and PTL results: 160 frozen tasks,
batch sizes 4/8/16, γ=2/3/4/5, greedy decoding, BF16 SDPA, and pinned
Qwen2.5-14B/0.5B revisions.

## Setup and run

Use Python 3.13 and install the locked dependencies on the machine where
models will run. The 14B configuration needs a sufficiently large GPU; a
smaller compatible model pair or CPU with FP32 can be selected through flags.

```bash
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json --plan
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-$(date +%Y%m%d-%H%M%S)
```

With an existing Python 3.13 environment, the same entry point can be
installed and run without `uv`:

```bash
python3.13 -m pip install -e '.[benchmark]'
python3.13 bass_benchmark.py --config configs/humaneval_portable.json --plan
python3.13 bass_benchmark.py --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-local
```

The `--plan` command validates the configuration and SHA256 of the frozen
inputs without loading models. To try a small local run, pass
`--methods ar,pad --batch-sizes 2 --gammas 2 --input-count 4
--max-new-tokens 16 --no-score --output-dir results/generated/smoke`.
`--device cpu --dtype float32` selects CPU inference. Override
`--target-model`, `--target-revision`, `--assistant-model`,
`--assistant-revision`, or `--input` when changing models. Frozen token IDs
must use the target model's tokenizer; PAD and SPLIT also require matching
target and assistant tokenizers. A smaller model can be used with a matching
frozen input file. `--help` lists every flag. A fresh output directory is
required for each run to keep raw records intact.

## Outputs

Each run writes:

| File | Contents |
|---|---|
| `run.json` | Hardware, software, models, revisions, input hash, protocol, paths |
| `raw_batches.jsonl` | One record per timed batch: request completion times, prompt and output counts, first/later phase times, and PAD/SPLIT acceptance |
| `completions/*.jsonl` | Generated text and token IDs for every task and configuration |
| `scores.json` | HumanEval pass@1, when scoring is enabled |
| `table_by_method.csv` | Numerical throughput, First/Last/All PTL, acceptance length, pass@1, and ratios to same-batch AR |
| `table_extended.csv` | The same metrics in the format used by the result figures |

The timing boundary starts before `generate()` with fresh caches and ends
after batch generation; CUDA events record the first step, later rounds, and
each request's completion. The final CUDA synchronization happens before
reading event times. The benchmark warms each configuration once and excludes
that warmup from the timing records. Text decoding and the official HumanEval
tests happen after all timed batches. HumanEval execution uses CPU workers;
model inference uses the selected device. First/Last PTL select requests by
completion time, then divide each completion time by that request's generated
token count. Aggregate throughput sums tokens and time over all timed batches.

For the full 27-configuration protocol, generate the two main chart folders
from a local run:

```bash
uv run --frozen --extra benchmark python results/plot_metric_results.py \
  --source results/generated/humaneval-local/table_extended.csv \
  --output-root results/generated/humaneval-local/plots \
  --subtitle 'Local machine · 160 HumanEval tasks · greedy · BF16 SDPA'
```

The plotting script expects that exact 27-row method, batch, and draft-length
grid. Other selections still produce the two CSV tables and raw records. The
historical figures remain tied to their recorded A100 run; timings from a
different machine should be reported with that machine's hardware details.

The benchmark extra installs `human-eval`. Official scoring executes
generated Python code. Run it in an environment suitable for the evaluator;
`--no-score` skips execution and leaves pass@1 blank.
