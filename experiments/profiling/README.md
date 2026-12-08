# Profiling and bottleneck analysis

## What the experiment does

These scripts collect or summarize PyTorch traces for assistant drafting,
target verification, acceptance, cache updates, GPU kernels, and SPLIT
attention. `two_dataset_trace.py` compares frozen XSum and HumanEval inputs;
`split_fused_profile.py` compares fused and existing SPLIT attention.

## Results

The curated [runtime phase breakdown](../../results/bottleneck/bass_runtime_phase_breakdown.json)
and [corrected BS8 GPU phases](../../results/bottleneck/bs8_similar_ar_pad_gpu_phase_summary_corrected.json)
retain historical PAD/AR measurements. The [SPLIT ablation results](../../results/split_attention_optimization/attention_ablations.json)
record the attention variants. These files belong to different runs and
should not be combined as if they shared a timing boundary.

## Reproduce

```bash
./modal_runner/run.sh --mode eager --experiment split_fused_profile
./modal_runner/run.sh --mode eager --experiment unprofiled_first_round_timing
```

For `first_round_profile_report` and `gpu_phase_summary`, configure the
notebook's timing profile to `trace` and select `timing_benchmark` in the same
run; these summaries consume its trace archive.
