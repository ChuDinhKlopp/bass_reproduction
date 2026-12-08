# Manual CUDA Graph correctness

## What the experiment does

`manual_cuda_graph_correctness.py` compares manually graphed AR/PAD forwards
with eager outputs and reports capture/replay behavior. It tests an opt-in
optimization path rather than changing the ordinary PAD implementation.

## Results

Historical Modal logs showed exact PAD agreement in the short batch-1 and
batch-4 correctness preflight. Later, longer graph runs exposed output
differences; this preflight alone does not qualify a graph variant for the
main correctness or timing table. The current 44-configuration run used no
manual graph.

## Reproduce

```bash
./modal_runner/run.sh --mode eager --experiment manual_cuda_graph_correctness
```
