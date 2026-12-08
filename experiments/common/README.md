# Shared experiment harness

## What the experiment does

`correctness_common.py` supplies shared prompts and output extraction.
`dual_gpu.py` and `dual_gpu_worker.py` coordinate the optional independent
SPLIT worker. `experiment_control.py` defines the notebook selector registry
and cell magic; the notebook embeds its control cell.

## Results

These are harness files, so they do not produce a standalone score. Their
results appear in the PAD and SPLIT correctness suite outputs and the
notebook's `PASS EXPERIMENT` / `FAIL EXPERIMENT` lines.

## Reproduce

```bash
./modal_runner/run.sh --mode eager \
  --experiment acceptance_semantics,split_controlled_semantics
```

This exercises both suites through the shared notebook harness. Running the
dual-GPU worker requires the notebook's `BASS_DUAL_GPU` option and two GPUs.
