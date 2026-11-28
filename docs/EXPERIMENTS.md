# BASS notebook experiments

Notebook: `hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb`

Implementation source is limited to `bass/`:

```text
bass/
├── __init__.py
├── integration.py
├── pad_assisted_decoding.py
└── split_assisted_decoding.py
```

Experiment-cell sources live in `experiments/`. The historical shortest-prefix
BATCH control lives in `legacy/batch_shortest_prefix_diagnostic.py` and is not
part of the PAD/SPLIT patch.

## Selecting experiments

Edit `ENABLED_EXPERIMENTS` in the notebook's **Experiment control** cell.

```python
# Run one experiment
ENABLED_EXPERIMENTS = {"pad_remaining_invariants"}

# Run several experiments
ENABLED_EXPERIMENTS = {
    "correctness_bs1",
    "case0_diagnostic",
    "pad_stopping",
}

# Run every experiment
ENABLED_EXPERIMENTS = {"all"}

# Run no experiments; only setup and model-loading cells execute
ENABLED_EXPERIMENTS = set()
```

Each controlled cell prints either `RUN EXPERIMENT: <name>` or
`SKIP EXPERIMENT: <name>`.

## Dual-GPU Kaggle run

The notebook automatically enters dual-GPU mode when two CUDA devices are
visible. No manual selector edit is needed:

- physical GPU 0 runs the PAD correctness/invariant suite;
- physical GPU 1 runs the SPLIT correctness/invariant suite in an isolated
  subprocess with independent target and assistant model instances;
- experiment failures are recorded and the remaining selectors continue;
- the GPU 1 log is printed into the notebook log at the end;
- combined machine-readable status is written to
  `/kaggle/working/bass-dual-gpu-result.json`.

The GPU 0 selectors are `acceptance_semantics`,
`assistant_cache_validation`, `controlled_rejection_eos`,
`pad_remaining_invariants`, `pad_stopping`, `correctness_bs1`,
`correctness_bs4`, `correctness_bs8`, `case0_diagnostic`, and
`adaptive_draft_length` and `adaptive_fixed_regression`.

The GPU 1 selectors are `split_controlled_semantics`,
`split_assistant_cache_validation`, `split_isolation_invariants`,
`causal_offset_oracle`, and `split_correctness_32`.

`timing_benchmark` and `split_attention_microbenchmark` are intentionally not
run concurrently. Run each alone on a fixed GPU after correctness, otherwise
cross-GPU activity can contaminate performance measurements.

Environment controls:

```text
BASS_DUAL_GPU=auto   # default: enable when two GPUs are visible
BASS_DUAL_GPU=0      # disable dual mode
BASS_DUAL_GPU=1      # require dual mode; fail setup if fewer than two GPUs
BASS_FAIL_ON_EXPERIMENT_ERROR=1  # make the final notebook cell raise on failures
```

### Latest dual-GPU result — 2026-11-22

Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L51).

- Dual-GPU orchestration worked: PAD ran in the parent on GPU 0 and the
  isolated SPLIT worker ran on physical GPU 1 (`CUDA_VISIBLE_DEVICES=1`, Tesla
  T4).
- PAD controlled semantics, assistant-cache validation, cache fallback,
  invalid-tail isolation, permutation invariance, mixed advancement, and
  stopping tests passed.
- SPLIT controlled semantics, assistant-cache validation, invalid-tail
  isolation, and permutation invariance passed.
- The combined result was `FAIL` because `causal_offset_oracle` and
  `split_correctness_32` raised assertions.
- The causal oracle failed on a physical `Q=2` assistant event whose rows had
  unequal logical query lengths. Its current expectation applies physical
  `Q=2` to every row; per-row query validity must be recorded before this is
  classified as an implementation defect.
- SPLIT was deterministic for all 32 requests and had no premature requests.
  Raw exact-AR results were BS1 `2/8`, BS4 `2/8`, and BS8 `0/16`.
- Six BS8 failures differed first at index 128 with AR length 128 and SPLIT
  physical length 129. These are trailing padding/EOS extraction artifacts,
  not verified logical-token mismatches. The correctness extractor must clamp
  to 128 valid generated tokens before the exact result is finalized.
- `PASS EXPERIMENT: correctness_bs*` means those cells completed; the PAD
  correctness cells report mismatch totals but do not currently assert them.

## Experiment list

| Selector | Purpose |
|---|---|
| `correctness_bs1` | Recovered exact-token correctness suite for the first 8 prompts, run individually at batch size 1. Runs AR, BATCH, and PAD twice. |
| `correctness_bs4` | Recovered exact-token correctness suite for the next 8 prompts, grouped into batches of 4. Runs AR, BATCH, and PAD twice. |
| `correctness_bs8` | Recovered exact-token correctness suite for the final 16 prompts, grouped into batches of 8. Runs AR, BATCH, and PAD twice. |
| `case0_diagnostic` | Compares AR, upstream assisted decoding, BATCH, and PAD at case 0's first mismatch, generated token index 14. Records logits, masks, positions, and cache state. |
| `mismatch_diagnostic` | Runs a two-pass diagnosis on original BS4 cases 12–15: discover each method's first AR mismatch, then recapture only the committing target rounds and compare logits and valid K/V against cached AR and fresh-prefix target forwards. |
| `mismatch_evidence_32` | Runs two-pass PAD/SPLIT diagnosis over all 32 prompts in their original BS1/BS4/BS8 groupings. It records first-mismatch prefixes, target logits and margins, masks/positions/cache lengths and values, plus every target layer's disputed attention query against a per-row float64 reference. |
| `pad_stopping` | Diagnoses physical tensor width versus each request's valid generated-token count, EOS, and 128-token output limit. |
| `acceptance_semantics` | Tests natural correction-token handling, full draft acceptance, bonus-token handling, and post-bonus cache catch-up. |
| `assistant_cache_validation` | Compares synchronized assistant K/V values with fresh per-request assistant forwards and checks invalid packed slots. |
| `sequence_comparison` | Displays generated text and token differences for AR, upstream, BATCH, PAD, and SPLIT at batch sizes 1, 4, and 8. |
| `flow_diagnostic` | Prints upstream, PAD, and SPLIT forward-flow tensor shapes and the SPLIT layer-0 attention inputs and outputs. |
| `controlled_rejection_eos` | Deterministically tests first-draft rejection, accepted-draft EOS, correction-token EOS, and bonus-token EOS. |
| `pad_remaining_invariants` | Tests assistant-cache reset/fresh prefill, invalid target and assistant K/V-tail poisoning, batch-row permutation invariance, and a controlled two-round mixed-advancement batch. |
| `causal_offset_oracle` | Checks actual single-query drafting and multi-query verification masks, PAD/SPLIT attention values, unequal K/V lengths, and the lower-right cached causal offset against an explicit per-request float64 reference. |
| `split_controlled_semantics` | Directly runs SPLIT for first-draft rejection, accepted-draft EOS, correction EOS, bonus EOS, and a non-EOS full-acceptance round followed by cache catch-up. |
| `split_assistant_cache_validation` | Runs the independent assistant K/V value and synchronization oracle while SPLIT attention is active. |
| `split_isolation_invariants` | Runs invalid target/assistant K/V-tail poisoning and batch-row permutation checks while SPLIT is active. |
| `split_correctness_32` | Compares two SPLIT runs for all 32 assignment prompts at batch sizes 1, 4, and 8 against individual target-only AR references. |
| `adaptive_draft_length` | Checks exact BASS Algorithm 1 transitions, correction/bonus exclusion, per-batch reset, changing-gamma traces, and controlled PAD/SPLIT determinism. |
| `adaptive_fixed_regression` | Confirms that omitting the adaptive flag and setting it to `False` produce identical fixed-gamma PAD/SPLIT outputs and no adaptive updates. |
| `adaptive_bs8_benchmark` | Runs the required PAD BS8 fixed-gamma 1–8 development sweep, freezes one gamma per workload, and compares it with Algorithm 1 on 64 test inputs over three repetitions. |
| `split_attention_microbenchmark` | Measures PAD, streamed SPLIT, and sequential per-row reference attention for the assignment KV patterns and query lengths, including numerical error, launch counts, and a custom-CUDA need assessment. |
| `padding_warning_regression` | Forces assistant drafting after one row finishes, verifies its temporary dummy ID/mask and real-mask restoration, then checks that PAD/SPLIT emit no right-padding warning. |
| `timing_benchmark` | Runs AR/PAD/SPLIT timing with the selected profile. `main` is the full assignment protocol; `optimization` keeps all 18 configurations with one batch/repetition; `trace` records CPU/CUDA Chrome traces for the configured batch size in both workloads, semantic speculative-round ranges, and per-request target-step/draft-acceptance accounting. |
| `performance_tables` | Renders the completed 18-row main table and expanded PAD/SPLIT/reference attention table, saves Markdown plus JSON, and emits the main-throughput and attention latency/error figures. |

### Current submission run interface

The committed CLI and JSON configurations are now the stable reproduction
interface. Use `configs/smoke.json`, `configs/main.json`, and
`configs/adaptive.json`; use the notebook selector recorded in
`configs/microbenchmark.json` for the attention-only experiment. The notebook
remains the full diagnostic harness.

### Committed CLI GPU smoke — 2026-11-28

The packaged CLI was run in a fresh subprocess on a Tesla T4 using source
commit `60c1006840b3c69f0ae130f67dcc4d7e92f26601`, Transformers `5.20.2`,
PyTorch `2.11.0+cu130`, BF16 and SDPA. At batch size 4, AR, PAD and SPLIT
produced identical token IDs for all four rows over eight generated tokens.
Evidence: `results/smoke/bass_cli_smoke.json` and
`results/logs/cli-smoke.txt`.

### Latest right-padding warning regression — 2026-11-25

The focused PAD/SPLIT regression passed for both finished and unfinished
shorter rows. PAD and SPLIT each completed two post-EOS rounds with zero
captured warnings, and the complete execution log contained zero occurrences
of Transformers' decoder-only right-padding warning. Evidence:
[20261125-213044.txt](../kaggle-output/20261125-213044.txt#L175).

### Superseded warning-contaminated run — 2026-11-25

The complete 18-configuration protocol, attention microbenchmark, tables and
figures finished successfully. Artifacts: [Table 1 and Table 2](../kaggle-output/20261125-215225-artifacts/bass_performance_tables.md),
[main timing JSON](../kaggle-output/20261125-215225-artifacts/bass_main_timing_results.json),
[throughput figure](../kaggle-output/20261125-215225-artifacts/bass_main_throughput.png),
and [attention figure](../kaggle-output/20261125-215225-artifacts/bass_attention_microbenchmark.png).

These main end-to-end timings are preliminary, not final report values. The run
emitted 12,062 Transformers right-padding warnings, all in BS4/BS8 PAD/SPLIT
generation. Transformers 5.20.2 detects right padding from the final attention-
mask column, so the temporary token-ID substitution validated by the focused
regression did not cover the real active ragged-mask path. Console logging
occurred inside the timed generation boundary and must be removed through a
semantically valid drafting path before rerunning final timing.

Preliminary outcomes:

- PAD exceeded same-batch AR at BS4: `1.079x` for similar inputs and `1.052x`
  for mixed inputs. It reached `0.944x` and `0.950x` at BS8.
- SPLIT remained slower than PAD and AR; its best main speedup was `0.712x` AR
  at BS4 mixed.
- The attention microbenchmark was not affected by generation warnings. SPLIT
  cost `2.814x–3.396x` PAD for mixed K/V lengths and `4.088x–6.128x` PAD for
  uniform lengths, so custom-kernel optimization is recommended if SPLIT
  performance is pursued.

### Final main performance run — 2026-11-26

The main profile completed all 18 configurations on all 64 frozen test inputs
per workload, after one warmup and with three timed repetitions. The log
contains zero decoder-only right-padding warnings. Curated artifacts are
committed under `results/main/`, `results/figures/`, and
`results/logs/main-and-microbenchmark.txt`.

- PAD reached `1.0798x` same-batch AR at BS4 similar and `1.0490x` at BS4
  mixed; it reached `0.9526x` and `0.9504x` at BS8.
- SPLIT remained slower than AR because row compaction and kernel dispatch
  outweighed the saved padded attention work.
- The JSON records GPU/software versions, BF16 precision, seed, frozen-input
  hash, timing boundary, repetitions, throughput, completion time, and peak
  memory.

### BS8 runtime-phase breakdown — recovered from the focused profiler run

The saved PAD/SPLIT traces for both workloads were aggregated into a
[human-readable table](results/bottleneck/bass_runtime_phase_breakdown.md) and
[complete JSON](../results/bottleneck/bass_runtime_phase_breakdown.json).
The table reports first-round prefill-inclusive forwards, later assistant
drafting, later target verification, acceptance/synchronization, cache updates,
and control logic. CUDA synchronization can attribute queued target work to a
later acceptance scope, so these values are explicitly labeled host-scope
attribution rather than additive GPU kernel totals.

### Latest all-32 first-mismatch evidence — 2026-11-25

Evidence: [summary table](../kaggle-output/20261125-204555-artifacts/bass_mismatch_evidence_32.md),
[complete JSON](../kaggle-output/20261125-204555-artifacts/bass_mismatch_evidence_32.json),
and [run log](../kaggle-output/20261125-204555.txt#L1799).

- The collector analyzed 47 first mismatches: 25 PAD and 22 SPLIT.
- Every mismatch had an identical committed AR prefix and valid input-token,
  mask, position, cache-length, and causal-offset geometry.
- All 28 target attention layers were checked at every disputed query. The
  maximum relative L2 error against per-row float64 attention was `0.002304`.
- All valid cache snapshots were shape-comparable with normal cached AR and a
  fresh-prefix replay. The maximum absolute cache difference from AR was
  `0.5`, with median mean-absolute difference `0.006653`.
- All token decisions were BF16 near ties: 42 records had a `0.125` competing
  token gap and five had `0.25`; every gap was only one or two BF16 ULPs.
- The fresh full-prefix execution selected the AR token in 27 records, the
  speculative token in 19, and a third tied candidate in one. This dependence
  on valid execution shape, together with the invariant checks above, supports
  classifying all observed first-token flips as numerical rather than a
  demonstrated PAD/SPLIT state-management defect.

## Recovered historical tests

- `correctness_bs1`, `correctness_bs4`, and `correctness_bs8` were restored from Kaggle notebook version 1.
- `case0_diagnostic` was restored from Kaggle notebook version 5.
- `pad_stopping` was restored from Kaggle notebook version 9.

## Current correctness checklist

Checked items have execution or implementation evidence. Unchecked items are
either prepared but not yet run, or still require implementation/investigation.

### PAD

- [x] Per-request independent advancement. — Selectors: `flow_diagnostic`, `pad_remaining_invariants`
  - Mixed accepted lengths observed, for example `[5, 5, 3, 2]`.
- [x] Correction and bonus-token handling. — Selectors: `acceptance_semantics`, `controlled_rejection_eos`
- [x] Controlled first-draft rejection. — Selector: `controlled_rejection_eos`
- [x] Controlled accepted-draft EOS. — Selector: `controlled_rejection_eos`
- [x] Controlled correction-token EOS. — Selector: `controlled_rejection_eos`
- [x] Controlled bonus-token EOS. — Selector: `controlled_rejection_eos`
  - Latest evidence for the preceding four controlled cases: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L219).
- [x] Full-acceptance cache catch-up into a subsequent round. — Selector: `acceptance_semantics`
- [x] Separate target and assistant caches. — Selectors: `assistant_cache_validation`, `flow_diagnostic`
- [x] Assistant-cache value and synchronization validation. — Selector: `assistant_cache_validation`
  - Six rounds and 3,188,736 valid K/V scalar values checked; invalid slots remained zero.
  - Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L175).
- [x] Per-request EOS and generated-token-limit stopping. — Selectors: `pad_stopping`, `correctness_bs1`, `correctness_bs4`, `correctness_bs8`
  - Valid generated counts were `[128, 121, 128, 128]`; no row stopped before EOS or 128. Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L1570).
- [x] Batched QKV projections, output projections, and FFN. — Selector: `flow_diagnostic`
- [x] Logical position IDs and packed attention masks have expected geometry. — Selectors: `flow_diagnostic`, `pad_remaining_invariants`
- [x] Explicit causal-offset oracle for drafting and verification. — Selector: `causal_offset_oracle`
  - Nineteen cached drafting/verification events passed against the explicit per-request reference. The previously failing physical `Q=2` event correctly used logical query lengths `[2, 1, 1, 2]`. Evidence: [20261125-190022.txt](../kaggle-output/20261125-190022.txt#L149).
- [x] Assistant-cache reset/fresh-prefill fallback test. — Selector: `pad_remaining_invariants`
  - Both the reusable-cache and forced fresh-prefill paths passed. Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L233).
- [x] Invalid K/V-tail poisoning and isolation test. — Selector: `pad_remaining_invariants`
  - Target and assistant invalid tails were poisoned in 234 slots without affecting outputs.
- [x] Batch-row permutation invariance test. — Selector: `pad_remaining_invariants`
  - Permutation `[2, 0, 3, 1]` passed.
- [x] Full controlled mixed batch: first rejection, middle rejection, full acceptance, and early EOS in different rows, checked across two rounds. — Selector: `pad_remaining_invariants`
  - Round accepted lengths were `[1, 3, 5, 2]` then `[5, 5, 5, 0]`.
- [x] Complete 32-input assignment run after the latest fixes. — Selectors: `correctness_bs1`, `correctness_bs4`, `correctness_bs8`
  - All 32 prompts ran twice. PAD was deterministic, but exact AR matching did not pass.
- [x] Resolve or numerically explain the remaining output differences. — Selectors: `mismatch_evidence_32`, `sequence_comparison`, `case0_diagnostic`, `mismatch_diagnostic`, `correctness_bs1`, `correctness_bs4`, `correctness_bs8`
  - Latest evidence-discovery exact-AR results: BS1 `2/8`, BS4 `2/8`, BS8 `3/16`; these raw exact-token differences are numerically classified below.
  - Case 0 again showed identical upstream/BATCH/PAD cache state at their shared path and a divergence from AR consistent with the known execution-shape numerical difference.
  - The all-32 evidence run classified all 25 PAD first mismatches as one- or two-ULP BF16 near-tie flips after all geometry and per-layer attention checks passed. Evidence: [20261125-204555 evidence table](../kaggle-output/20261125-204555-artifacts/bass_mismatch_evidence_32.md).
- [x] Final timing experiments with correctness evidence. — Selector: `timing_benchmark`
  - All 18 configurations completed with three repetitions and zero right-padding warnings. The exact-token flags remain false for BF16 near-tie cases; the linked 32-input evidence classifies those differences rather than hiding them. Evidence: `results/main/bass_main_timing_results.json` and `results/logs/main-and-microbenchmark.txt`.

### SPLIT

- [x] Retains PAD's per-request independent advancement. — Selector: `flow_diagnostic`
- [x] Uses separate per-sequence attention kernel calls. — Selector: `flow_diagnostic`
- [x] Runs row attention kernels concurrently on separate CUDA streams. — Selector: `flow_diagnostic`
- [x] Compacts each row's valid K/V before attention. — Selector: `flow_diagnostic`
- [x] Supports unequal logical K/V lengths. — Selector: `flow_diagnostic`
- [x] Keeps QKV projections, output projections, and FFN batched. — Selector: `flow_diagnostic`
- [x] Uses PAD masks, logical positions, target cache, and assistant-cache management. — Selector: `flow_diagnostic`
- [x] Normal-run EOS/output-limit behavior reaches EOS or 128 valid generated tokens. — Selector: `sequence_comparison`
- [x] Direct SPLIT controlled first-draft rejection test. — Selector: `split_controlled_semantics`
- [x] Direct SPLIT accepted-draft EOS test. — Selector: `split_controlled_semantics`
- [x] Direct SPLIT correction-token EOS test. — Selector: `split_controlled_semantics`
- [x] Direct SPLIT bonus-token EOS test. — Selector: `split_controlled_semantics`
- [x] Direct SPLIT full-acceptance cache-catch-up test. — Selector: `split_controlled_semantics`
  - Evidence for all five controlled cases: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L1645).
- [x] Assistant-cache value oracle while SPLIT is active. — Selector: `split_assistant_cache_validation`
  - Six rounds and 3,188,736 valid K/V scalar values passed; invalid packed slots remained zero. Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L1669).
- [x] Explicit causal-offset oracle. — Selector: `causal_offset_oracle`
  - PAD and SPLIT matched one another while all 19 cached attention events matched the expected per-row causal offset. Relative L2 versus the explicit float64 reference remained approximately `0.0012–0.0016`. Evidence: [20261125-190022.txt](../kaggle-output/20261125-190022.txt#L157).
- [x] Invalid K/V-tail poisoning and isolation test while SPLIT is active. — Selector: `split_isolation_invariants`
  - Target and assistant invalid-tail poisoning passed. Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L1707).
- [x] Batch-row permutation invariance test while SPLIT is active. — Selector: `split_isolation_invariants`
  - Permutation `[2, 0, 3, 1]` passed.
- [x] Complete 32-input assignment run for SPLIT. — Selector: `split_correctness_32`
  - All requests completed twice deterministically with no premature requests, but the exact-AR assertion failed. Evidence: [20261122-134446.txt](../kaggle-output/20261122-134446.txt#L2337).
- [x] Resolve or numerically explain the remaining output differences. — Selectors: `mismatch_evidence_32`, `sequence_comparison`, `mismatch_diagnostic`, `flow_diagnostic`
  - Latest logical-output exact-AR results: BS1 `2/8`, BS4 `2/8`, BS8 `6/16`; the corrected extractor excludes the previously reported 129th physical placeholder.
  - Twenty-two requests differ before index 128 and were subjected to the first-mismatch evidence checks below.
  - The all-32 evidence run subsequently classified all 22 SPLIT first mismatches as one- or two-ULP BF16 near-tie flips after all geometry and per-layer attention checks passed. Evidence: [20261125-204555 evidence table](../kaggle-output/20261125-204555-artifacts/bass_mismatch_evidence_32.md).
- [ ] Optimized custom CUDA implementation, if required for the final performance target. — Selector: `split_attention_microbenchmark`
  - The selector measures whether launch and compaction overhead justify custom CUDA; it does not claim that a custom kernel is implemented.
- [x] Final timing experiments with correctness evidence. — Selector: `timing_benchmark`
  - All 18 configurations completed with three repetitions. SPLIT's exact-token flags and the separate numerical classification are both retained in the curated results; no semantic metric is substituted for the exact check.

### Adaptive draft length

- [x] BASS Algorithm 1 implementation with assignment parameters. — Selector: `adaptive_draft_length`
  - Initial gamma 4, increase 2, decrease parameter 10, and range `[1,8]` are implemented in the shared PAD state flow used by SPLIT.
- [x] Accepted draft counts exclude correction and bonus tokens. — Selector: `adaptive_draft_length`
- [x] One common gamma is used by the active batch. — Selector: `adaptive_draft_length`
- [x] Gamma and Algorithm 1 state reset for every new batch. — Selector: `adaptive_draft_length`
- [x] Readable gamma/acceptance trace is implemented. — Selector: `adaptive_draft_length`
- [x] Pure transitions, controlled rejection/full acceptance, reset, PAD trace, and SPLIT changing-gamma GPU validation. — Selector: `adaptive_draft_length`
  - All controlled and real-generation checks passed. Evidence: [20261125-161737.txt](../kaggle-output/20261125-161737.txt#L161).
- [x] Fixed-gamma outputs unchanged with adaptive mode disabled. — Selector: `adaptive_fixed_regression`
  - Flag-absent and explicit-`False` PAD/SPLIT outputs matched. Evidence: [20261125-161737.txt](../kaggle-output/20261125-161737.txt#L213).
- [x] Required PAD BS8 fixed-gamma development sweep and frozen selection. — Selector: `adaptive_bs8_benchmark`
  - The development sweep selected gamma `1` for similar inputs and gamma `2` for mixed inputs.
- [x] Required PAD BS8 adaptive-versus-selected-fixed test experiment with three timed runs. — Selector: `adaptive_bs8_benchmark`
  - All four test policies were deterministic over three repetitions; timing and gamma tracing were separated. Evidence: [adaptive results](../kaggle-output/20261125-161737-artifacts/bass_adaptive_results.json).

## Suggested focused runs

Acceptance and EOS behavior:

```python
ENABLED_EXPERIMENTS = {
    "acceptance_semantics",
    "controlled_rejection_eos",
}
```

PAD cache and independent-advancement invariants:

```python
ENABLED_EXPERIMENTS = {
    "assistant_cache_validation",
    "pad_remaining_invariants",
}
```

Generated-sequence investigation:

```python
ENABLED_EXPERIMENTS = {
    "correctness_bs1",
    "correctness_bs4",
    "correctness_bs8",
    "sequence_comparison",
}
```

Verbose debugging:

```python
ENABLED_EXPERIMENTS = {
    "case0_diagnostic",
    "pad_stopping",
    "flow_diagnostic",
}
```

Causal-offset correctness:

```python
ENABLED_EXPERIMENTS = {"causal_offset_oracle"}
```

Direct SPLIT boundary and cache checks:

```python
ENABLED_EXPERIMENTS = {
    "split_controlled_semantics",
    "split_assistant_cache_validation",
}
```

Adaptive Algorithm 1 correctness and trace:

```python
ENABLED_EXPERIMENTS = {
    "adaptive_draft_length",
    "adaptive_fixed_regression",
}
```

Required long PAD BS8 adaptive experiment; run alone on one fixed GPU:

```python
ENABLED_EXPERIMENTS = {"adaptive_bs8_benchmark"}
```

SPLIT request isolation and full correctness:

```python
ENABLED_EXPERIMENTS = {
    "split_isolation_invariants",
    "split_correctness_32",
}
```

Attention performance and custom-CUDA need assessment:

```python
ENABLED_EXPERIMENTS = {"split_attention_microbenchmark"}
```

Fast 18-configuration optimization sweep:

```python
ENABLED_EXPERIMENTS = {"padding_warning_regression", "timing_benchmark"}
BASS_TIMING_PROFILE = "optimization"
```

PyTorch trace run:

```python
ENABLED_EXPERIMENTS = {"padding_warning_regression", "timing_benchmark"}
BASS_TIMING_PROFILE = "trace"
BASS_TRACE_BATCH_SIZE = 8
```

For the final assignment run, change `BASS_TIMING_PROFILE` back to `"main"`.
That profile uses all 64 frozen test inputs per workload, one warmup, and three
measured repetitions for every configuration.

The notebook's source-writing, model-loading, generation setup, experiment
control, and recovered correctness-harness definition cells always execute.
Only cells beginning with `%%experiment` are controlled by this selector.
