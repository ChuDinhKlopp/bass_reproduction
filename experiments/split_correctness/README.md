# SPLIT correctness

## What the experiment does

The SPLIT oracles check per-row attention offsets, accepted-token and bonus
semantics, assistant K/V synchronization, invalid-tail isolation, batch
permutation, and output behavior on 32 prompts. They are also reused by the
attention-variant suite.

## Results

The previously saved [full-mask broader suite](../../results/split_full_mask/broader_suite.json)
passed three invariants. Its comparison reported 22 compact-SPLIT versus AR,
24 full-mask-SPLIT versus AR, and 15 full-mask versus compact token-output
mismatches; no nondeterministic or premature outputs were reported. The
first-mismatch experiments investigate those differences separately.

## Reproduce

```bash
./modal_runner/run.sh --mode eager \
  --experiment split_controlled_semantics,split_assistant_cache_validation,split_isolation_invariants,causal_offset_oracle,split_correctness_32
```
