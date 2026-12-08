# Adaptive draft length

## What the experiment does

`adaptive_draft_length.py` checks BASS Algorithm 1's gamma transitions and
changing-gamma PAD/SPLIT correctness. `adaptive_fixed_regression.py` checks
the fixed-gamma path. `adaptive_bs8_benchmark.py` sweeps development gamma
values and evaluates selected fixed versus adaptive drafting.

## Results

The saved [adaptive report](../../results/adaptive/bass_adaptive_results.json)
selected fixed gamma 1 on similar-length inputs and gamma 2 on mixed-length
inputs in its development sweep. The report contains test throughput and gamma
traces. The newer 44-configuration HumanEval sweep is under
[`results/optimization_evolution/20261207_44_config_qwen14b_eager/`](../../results/optimization_evolution/20261207_44_config_qwen14b_eager/).

## Reproduce

```bash
./modal_runner/run.sh --mode eager \
  --experiment adaptive_draft_length,adaptive_fixed_regression,adaptive_bs8_benchmark
```

Use `timing_benchmark,humaneval_pass1` for the later HumanEval adaptive rows;
the notebook setup cell defines that full benchmark protocol.
