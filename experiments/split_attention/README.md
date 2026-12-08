# SPLIT attention variants

## What the experiment does

These scripts compare compact K/V, full-mask, view-slice, single-stream, native
GQA, and fused ragged attention. Controlled mask cases and SPLIT correctness
oracles run before variants are considered for timing.

## Results

The committed [attention ablation](../../results/split_attention_optimization/attention_ablations.json)
and [single-stream check](../../results/split_attention_optimization/single_stream_32.json)
record the earlier variants. The fused ragged implementation is included in
the [44-configuration HumanEval table](../../results/optimization_evolution/20261207_44_config_qwen14b_eager/table_extended.csv):
at batch 16, fused SPLIT gamma 5 reached 211.7 output tokens/s versus 147.0
for AR in that one eager A100 PCIe run. Results depend on batch, gamma, and
hardware; the broader suite also records token-output differences.

## Reproduce

```bash
./modal_runner/run.sh --mode eager \
  --experiment split_attention_ablations,split_view_slice_validation,split_fused_ragged_validation
./modal_runner/run.sh --mode eager \
  --experiment split_full_mask_suite,split_single_stream_32
```
