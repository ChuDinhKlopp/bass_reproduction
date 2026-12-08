# PAD correctness

## What the experiment does

These controlled cases check speculative acceptance, correction and bonus
tokens, per-request EOS/length stopping, assistant and target K/V state,
right-padding handling, and exact output comparisons. The mismatch scripts
capture first differing logits, masks, positions, and cache geometry.

## Results

[`results/correctness/bass_mismatch_evidence_32.json`](../../results/correctness/bass_mismatch_evidence_32.json)
records 47 mismatch observations: 47 numerically supported, zero unexplained,
and zero structural failures under that evidence protocol. This is a historical
32-prompt result, not a claim that all greedy outputs match token for token.

## Reproduce

```bash
./modal_runner/run.sh --mode eager \
  --experiment acceptance_semantics,assistant_cache_validation,controlled_rejection_eos,pad_remaining_invariants,pad_stopping,padding_warning_regression
./modal_runner/run.sh --mode eager \
  --experiment correctness_bs1,correctness_bs4,correctness_bs8,mismatch_evidence_32
```

The notebook writes diagnostics to `/kaggle/working`; the Modal runner downloads
those artifacts into its run directory.

## Target cache zeroing ablation

`pad_cache_no_zero_ablation` keeps the historical per-layer K/V gather but skips
the following `masked_fill` only for the target cache. It first checks a small
synthetic cache with sentinel values in invalid slots, then compares ordinary
PAD and the variant on four requests over multiple speculative rounds. The
variant deliberately poisons rejected/invalid target K/V before packing and
checks that the poison remains masked. Finally it times the cache pack helper
with and without zeroing on model-shaped CUDA tensors. The normal `pad` method
now uses physical target-cache holes; `pad_cache_packed` selects the historical
gather-and-zero path for direct comparison.

```bash
./modal_runner/run.sh --experiment pad_cache_no_zero_ablation --mode eager
```

The downloaded result is `bass_pad_cache_no_zero_ablation.json` in the run's
output directory. The A100 ablation result is retained under
`modal_runner/output/20261208T020435Z-eager-1648317/`.

## Default target cache layout and physical-hole ablation

`pad_target_cache_holes_validation` keeps rejected target K/V in their original
physical slots and carries a separate target attention mask across rounds.
Committed token IDs and the assistant cache still use the ordinary packed
layout. The experiment compares exact tokens and per-round acceptance against
ordinary PAD on single, mixed, and repeated-prompt batches. It also checks
that the next target forward receives the physical mask and that invalid K/V
remains in the cache. The returned-cache case repacks once at the API boundary.

```bash
./modal_runner/run.sh --experiment pad_target_cache_holes_validation --mode eager
```

The A100 result under `modal_runner/output/20261208T024624Z-eager-1658673/`
passed all three cases. The mixed batch retained 584 physical-hole occurrences
and matched ordinary PAD tokens and acceptance decisions across 14 rounds.
Physical target-cache holes are now the default for PAD and SPLIT because
SPLIT calls the shared PAD decoding loop. `pad_target_cache_holes` remains an
explicit alias of `pad` for older benchmark configurations. The previous
packed behavior remains available as `pad_cache_packed`; the no-zero ablation
also uses that packed layout.

On the 160-task Qwen2.5-14B compiled BS8 run, holes matched packed PAD token
IDs on 129/160 prompts and scored 118/160 versus 116/160 pass@1. The eager
run matched 124/160 and scored 119/160 versus 118/160. These differences
were accepted when promoting the layout; they are not evidence of exact
token equivalence. The first-two-batch trace showed a much smaller target
cache-pack phase but different generated lengths for HumanEval/9 and /12.

Compare the default and historical paths with the timing selector:

```bash
./modal_runner/run.sh --experiment timing_benchmark,humaneval_pass1 --mode compiled
```

The short validation does not establish exact equivalence on every input.
