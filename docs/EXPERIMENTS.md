# BASS notebook experiments

Notebook: `hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb`

Implementation source is limited to `bass/`:

```text
bass/
├── __init__.py
├── cuda_graph_forward.py
├── fixed_width_pad_assisted_decoding.py
├── integration.py
├── pad_assisted_decoding.py
└── split_assisted_decoding.py
```

Experiment-cell sources are grouped by suite in
[`experiments/README.md`](../experiments/README.md), with a purpose, results,
and reproduction command in each suite README. The historical shortest-prefix
BATCH control lives in `legacy/batch_shortest_prefix_diagnostic.py` and is not
part of the PAD/SPLIT patch.

## Current target-cache policy

`pad` and `split` now keep rejected target K/V in physical cache slots and
carry their validity mask across rounds. SPLIT uses the same decoding loop as
PAD and changes only attention dispatch. The timing method
`pad_target_cache_holes` is an alias of default PAD; `pad_cache_packed` runs
the former gather-and-zero layout, and `pad_cache_no_zero_ablation` runs the
former gather layout without zeroing invalid slots. Earlier result tables
predate this default change. The 160-task Qwen2.5-14B HumanEval comparison
found token-level differences between cache holes and packed PAD, so their
pass@1 and timing should be reported alongside the output comparison.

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

## Latest curated Modal HumanEval run

The main [27-configuration table](../results/optimization_evolution/20261208_27_config_qwen14b_eager_holes/table_extended.csv)
uses the first 160 frozen HumanEval tasks with Qwen2.5-14B/0.5B on an A100
SXM4 80GB. It uses greedy BF16 SDPA, batch sizes 4, 8, and 16, fixed
gamma 2–5 for cache-holes PAD and fused SPLIT, 256 maximum output tokens,
one repetition, and eager forwards. Manual CUDA Graph and `torch.compile` are
disabled.
The timing and HumanEval cells write E2E, first/later round, acceptance,
per-token-latency, and pass@1 results. The earlier
[44-configuration eager run](../results/optimization_evolution/20261207_44_config_qwen14b_eager/table_extended.csv)
includes adaptive methods and batch size 2 on an A100 80GB PCIe. It resumed
31 complete configurations and measured the remaining 13.

## Manual CUDA Graph AR/PAD trial

The separate `manual_cuda_graph_correctness` experiment compares compiled
AR/PAD with compiled plus manual graph at batch
size 8 with 32 new tokens, then runs a sampled smoke check. It saves
`/kaggle/working/bass_manual_cuda_graph_correctness.json` and stops if a
greedy token sequence differs or neither target nor assistant graphs replay.
The sampled check records mismatches but does not require identical random
sample paths. It is not selected in the current Modal run.

The timing harness accepts `BASS_TIMING_MANUAL_CUDA_GRAPH=1` for both AR and
PAD. It can capture forwards compiled with `BASS_TIMING_COMPILE_FORWARDS=1`
and `BASS_TIMING_COMPILE_MODE=default`; `reduce-overhead` is not supported in
this combination. Short transformer forwards use private fixed-address K/V
while the generation loops retain their original `DynamicCache`. Prompt
prefill runs outside the manual graph but is compiled when compilation is
enabled. The combined-mode benchmark warms every batch once, including the
partial final batch. If a later sampled path captures a new graph, that
attempt is discarded and the batch is repeated with its original CPU/CUDA RNG
state; only capture-free attempts enter the timing totals. Result JSON records
graph captures, replays, and retries when the trial is selected.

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
| `sequence_comparison` | Compares exact generated token IDs and displays text for AR, BATCH, PAD, fixed-width PAD, and SPLIT on 32 prompts at batch sizes 1, 4, and 8; writes Markdown and JSON artifacts. |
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
| `split_compaction_regression` | Checks shared-index K/V/mask compaction against the previous Boolean-index implementation for batch sizes 1/4/8, query widths 1/5, Boolean/additive masks, and irregular valid columns; requires exact row-attention outputs. |
| `split_attention_ablations` | Historical comparison of full-mask, compacted (`baseline`), zero-copy `view_slice`, native-GQA, and single-stream SPLIT paths against PAD. Checks Boolean/additive attention values, generated token IDs, and short BS4/BS8 similar/mixed attention and end-to-end timings. Writes `bass_split_attention_ablations.json`. |
| `split_view_slice_validation` | Tests contiguous K/V suffix views and irregular-mask fallback, then reruns controlled semantics, invalid-tail isolation, row permutation, and causal-offset oracles under `view_slice`. Reports whether masks were reused across layers. Writes `bass_split_view_slice_validation.json`. |
| `split_single_stream_32` | Checks controlled semantics, invalid-tail isolation, row permutation and causal offsets under `full_mask_single_stream`, then compares its token IDs against multi-stream `full_mask` SPLIT on all 32 prompts at BS1/4/8. Writes `bass_split_single_stream_32.json`. |
| `split_full_mask_mismatch` | Replays the first differing similar-length BS4/BS8 rows for compacted SPLIT, full-mask SPLIT, and PAD. Records target logits, disputed-token gaps, position IDs, valid target K/V, per-layer SPLIT attention versus a float64 reference, and a fresh-prefix target reference. Writes `bass_split_full_mask_mismatch.json`. |
| `split_full_mask_suite` | Runs controlled semantics, assistant K/V values, K/V-tail isolation, row permutation, and causal-offset checks under full-mask SPLIT; compares full-mask, compact SPLIT, and individual AR on 32 prompts at batch sizes 1/4/8. Writes `bass_split_full_mask_suite.json`. |
| `split_full_mask_text_comparison` | Runs the same 32 prompts with individual AR, compact SPLIT, and full-mask SPLIT; prints their generated text with token-ID differences from AR in square brackets and writes side-by-side Markdown plus exact-token JSON. |
| `split_full_mask_cache_diagnostic` | Runs the same assistant K/V oracle under compact and full-mask SPLIT to distinguish a variant-specific failure from a shared one. |
| `padding_warning_regression` | Forces assistant drafting after one row finishes, verifies its temporary dummy ID/mask and real-mask restoration, then checks that PAD/SPLIT emit no right-padding warning. |
| `cli_interface_smoke` | Launches `bass_cli.py smoke` as a subprocess, checks its exit status and JSON output contract, and confirms exact AR/PAD/SPLIT equality for the four-row smoke batch. |
| `qwen3b_focused_timing` | Qwen2.5-3B target and 0.5B assistant on one T4; first 1/4/8 frozen test inputs, similar and mixed workloads, AR/upstream/BATCH/PAD/SPLIT end-to-end throughput, separate target prefill, peak memory, and token agreement. Upstream BS4/BS8 is sequential per request. |
| `unprofiled_first_round_timing` | On one similar-length BS8 frozen batch with a 32-token cap, compares AR, plain PAD, and PAD with first-round CUDA event spans plus an opt-in CPU timer around the acceptance `.item()` call. One warmup and three repetitions per method; no PyTorch Profiler. Writes `bass_unprofiled_first_round_timing.json`. |
| `timing_benchmark` | Configurable AR, PAD, and SPLIT timing with saved per-batch timings, decoded task continuations, and acceptance summaries. The current Modal A100 notebook uses Qwen2.5-14B/0.5B BF16, eager forwards, greedy decoding, the first 160 HumanEval tasks, BS2/4/8/16, 256 output tokens, and one repetition. Fixed PAD and fused SPLIT sweep γ=2/3/4/5; `pad_adaptive` and `split_adaptive` each run once with the BASS rule's initial γ=4. The first assisted round includes drafting and verification. |
| `pad_sampling_oracle` | Checks four different target/assistant categorical distributions and runs a four-request PAD sampling smoke test before timing. |
| `humaneval_pass1` | Runs the official HumanEval 1.0.3 tests against saved AR/PAD completions on CPU after timing, then writes JSON, CSV, and Markdown reports with E2E, prefill, decode throughput and pass@1. It preserves raw generated text and removes Markdown fences and a repeated leading function definition for the evaluator. |
| `two_dataset_trace` | Runs greedy ordinary PAD and shortest-prefix BATCH on frozen XSum and HumanEval with Qwen2.5-7B/0.5B; batch sizes 4/8, draft lengths 2/4/6, one profiled batch per configuration, 128 generated-token cap. Saves separate result JSON, trace ZIP, and per-request accepted-draft lengths for each dataset. HumanEval prompts have natural lengths despite the `similar_ids` field. |
| `gpu_phase_summary` | Streams the trace ZIP to report CPU host ranges, GPU stream annotation intervals, and CUDA kernel execution time assigned to each named phase. Outputs `/kaggle/working/bass_trace_gpu_phase_summary.json` and log lines without loading the full trace into RAM. |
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
- [x] Uses a fused attention launch across rows and heads for supported short CUDA queries. Other shapes use per-row full-mask SDPA on one stream. The former default remains available with `split_attention_ablation("full_mask_single_stream")`. — Selectors: `split_fused_ragged_validation`, `split_fused_profile`
- [x] Keeps the rest of the model batched; concurrent per-row attention streams remain available with `split_attention_ablation("full_mask")`. — Selectors: `split_single_stream_32`, `flow_diagnostic`
- [x] Masks invalid K/V positions in fused and full-mask paths; compaction remains available with `split_attention_ablation("baseline")`. — Selectors: `split_fused_ragged_validation`, `split_single_stream_32`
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
- [x] Select full-mask SPLIT attention over compacted SPLIT, retaining the latter as `baseline`. — Selectors: `split_full_mask_suite`, `split_full_mask_cache_diagnostic`
  - On Qwen2.5-7B/0.5B BF16, controlled token handling, invalid-tail isolation, row permutation and causal-offset checks passed. Full-mask outputs were deterministic and none ended before EOS or 128 tokens.
  - Full-mask and compact SPLIT differed on 15/32 prompts: 0/8 at BS1, 4/8 at BS4, and 11/16 at BS8. Their exact-AR mismatch counts were 24/32 and 22/32, respectively. The new 15 variant differences have not all been classified by first-mismatch numerical evidence. Evidence: [broader_suite.json](../results/split_full_mask/broader_suite.json).
  - The assistant K/V fresh-prefill oracle failed its 0.02 relative-L2 threshold under both compact and full-mask SPLIT, with the same first-round error of 0.0512087. This is a shared unresolved cache-oracle result on this model pair, not evidence of a full-mask-specific failure. Evidence: [cache_comparison.log](../results/split_full_mask/cache_comparison.log).
- [ ] Classify the 15 full-mask versus compact SPLIT first mismatches and resolve the shared 7B assistant-cache oracle failure.
- [x] Validate and time the opt-in `view_slice` and stream variants. — Selectors: `split_view_slice_validation`, `split_attention_ablations`
  - The second A100 run passed controlled semantics, invalid-tail isolation, row permutation, and causal offsets under `view_slice`. The synthetic Boolean/additive attention comparisons had zero relative-L2 error; mask-span reuse recorded 3,682 hits and 154 misses. Evidence: [view_slice_validation.json](../results/split_attention_optimization/view_slice_validation.json).
  - On the 32-token CNN/DailyMail ablation, `view_slice` ranged from 0.99× to 1.10× full-mask throughput, while `full_mask_single_stream` ranged from 1.19× to 1.32× full-mask throughput. Every SPLIT variant remained below PAD. Evidence: [attention_ablations.json](../results/split_attention_optimization/attention_ablations.json).
- [x] Promoted `full_mask_single_stream` after the 32-prompt check; retained as an explicit ablation after fused attention became the default. — Selector: `split_single_stream_32`
  - On Qwen2.5-7B/0.5B BF16, all 32 generated token sequences matched multi-stream `full_mask` exactly at BS1/4/8. The second single-stream run was deterministic for every request; all stopped at EOS or 128 valid tokens. Controlled semantics, invalid-tail isolation, row permutation, and causal-offset checks passed. Evidence: [single_stream_32.json](../results/split_attention_optimization/single_stream_32.json).
  - This is a stream-scheduling optimization, not a change to the 15 previously observed full-mask versus compact-path output differences or the shared 7B assistant-cache oracle failure. The assignment permits a Python loop inside attention and makes multiple CUDA streams optional.
- [x] Promoted `fused_ragged` after the 160-task Qwen2.5-14B HumanEval comparison. At BS4/8/16, its E2E throughput was 1.29×/1.69×/2.03× the former default; exact generated-token agreement was 121/160, 125/160, and 116/160, respectively. Pass@1 was 118/160 vs 119/160, 117/160 vs 118/160, and 118/160 vs 114/160. This promotion accepts those token-level differences. Evidence: `modal_runner/output/20261207T111519Z-eager-1394426/20261207T111519Z-eager-1394426/bass_humaneval_first160_fixed_timing_greedy.csv` and the paired completion JSONL files in the same directory.
- [x] Resolve or numerically explain the remaining output differences. — Selectors: `mismatch_evidence_32`, `sequence_comparison`, `mismatch_diagnostic`, `flow_diagnostic`
  - Latest logical-output exact-AR results: BS1 `2/8`, BS4 `2/8`, BS8 `6/16`; the corrected extractor excludes the previously reported 129th physical placeholder.
  - Twenty-two requests differ before index 128 and were subjected to the first-mismatch evidence checks below.
  - The all-32 evidence run subsequently classified all 22 SPLIT first mismatches as one- or two-ULP BF16 near-tie flips after all geometry and per-layer attention checks passed. Evidence: [20261125-204555 evidence table](../kaggle-output/20261125-204555-artifacts/bass_mismatch_evidence_32.md).
- [ ] Optimized custom CUDA implementation, if required for the final performance target. — Selector: `split_attention_microbenchmark`
  - The selector measures whether launch and compaction overhead justify custom CUDA; it does not claim that a custom kernel is implemented.
- [x] Final timing experiments with correctness evidence. — Selector: `timing_benchmark`
  - All 18 configurations completed with three repetitions. SPLIT's exact-token flags and the separate numerical classification are both retained in the curated results; no semantic metric is substituted for the exact check.

### Adaptive draft length

- The main assignment comparison keeps fixed gamma 4. The current Modal
  HumanEval timing run enables PAD's existing Algorithm 1 with
  `BASS_TIMING_ADAPTIVE_DRAFT_LENGTH=1` and saves per-round gamma changes under
  `adaptive_batches` in its timing JSON. AR remains unchanged.
  Gamma starts at 4, so the rule first changes the *second* speculative round.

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
