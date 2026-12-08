# Timing and HumanEval scoring

## What the experiment does

`timing_benchmark.py` measures AR, PAD, and SPLIT throughput, first/later
rounds, acceptance, and per-request completion times. `humaneval_score.py`
scores saved completions for pass@1. `performance_tables.py` renders the
assignment figures; `aggregate_raw_timing.py` reconstructs tables from raw
batch records.

For new runs, `pad` and the SPLIT methods use physical target-cache holes.
`pad_target_cache_holes` is a compatible alias; `pad_cache_packed` selects the
former gather-and-zero PAD path, and `pad_cache_no_zero_ablation` keeps gather
but skips zeroing. Historical tables below used their recorded source versions.

## Results

The [44-configuration extended table](../../results/optimization_evolution/20261207_44_config_qwen14b_eager/table_extended.csv)
contains batch sizes 2/4/8/16, gamma 2/3/4/5, and adaptive variants. The run
used greedy Qwen2.5-14B/0.5B, BF16, eager inference on an A100 80GB PCIe,
160 HumanEval tasks, one repetition, and 256 maximum new tokens. It resumed
31 completed configurations and measured 13. The folder retains raw batch
timings, complete timing JSON, pass@1 summary, status, and execution log.

## Reproduce

Run the standalone local benchmark and keep its request-level timing records:

```bash
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json --plan
uv run --frozen --extra benchmark bass-benchmark \
  --config configs/humaneval_portable.json \
  --output-dir results/generated/humaneval-local
```

`--plan` checks the frozen input hash and experiment shape without loading
models. The output includes raw JSONL batches, continuations, pass@1 scores,
and aggregated CSVs. The checked-in historical tables retain their original
run protocol and hardware metadata; new timings depend on the local machine.
