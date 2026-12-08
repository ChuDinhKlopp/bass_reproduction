# SPLIT attention optimization

This folder records how we found and reduced SPLIT's attention overhead. It
contains [curated source measurements](source/), CSV tables, and figures. The
7B ablations and 14B fused comparison are **separate experiments**; compare
rates only within the same run.

## How we identified the bottleneck

The first [paired PAD/SPLIT profile](baseline_profile_7b.csv) used Qwen2.5-7B
with a 0.5B assistant, BF16 SDPA, eager execution, and the same first batch of
HumanEval prompts with a 32-token cap. At batch size 8, both methods made 13
target forward calls and accepted 180 of 302 proposed draft tokens. SPLIT
launched **230,058 CUDA kernels**, versus **60,394** for PAD, and recorded
**1,496 ms** of total kernel execution, versus **585 ms** for PAD. Its assistant
drafting scope alone contained 170,623 launches versus PAD's 41,652. Similar
acceptance and forward counts point to attention execution overhead, not extra
rejection or extra speculative rounds, in this profile.

The original [per-row attention path](../../bass/split_assisted_decoding.py)
repeated work for every request and transformer layer:

1. Discover valid columns and copy K, V, and mask with `nonzero` and
   `index_select` (`_split_sdpa_row`, around lines 160–180).
2. Expand grouped K/V heads with two `repeat_interleave` calls (around lines
   185–189).
3. Invoke SDPA for each row, then coordinate row streams and concatenate
   outputs (around lines 195 and 260–330).

The [7B attention microbenchmark](attention_ablations_7b.csv) supports this
diagnosis. For a one-token query with a Boolean mask at similar-length BS8,
the compact attention call took **2.46 ms GPU time**; full-mask attention took
**1.44 ms**, and full-mask on one stream took **0.93 ms**. These are isolated
attention-call times, not full-generation latency.

## What we tried

| Approach | Change to attention path | Observation |
|---|---|---|
| Compact baseline | Discover valid columns and copy per-row K/V/mask; use row streams | Reference for this ablation, but many copies and launches |
| Full mask | Keep rectangular K/V and use the existing mask | Faster than compact on all four 7B conditions; some generated tokens differed |
| K/V view slice | Reuse a contiguous valid K/V suffix as a view | Removed copies where left-packed masks allowed it; 3,682 span-cache hits and 154 misses in validation, but no consistent win over full mask |
| One stream | Submit row SDPA calls on one CUDA stream | Reduced stream coordination cost; full mask plus one stream was the strongest broadly consistent 7B variant |
| Native GQA | Ask SDPA to handle grouped K/V heads | Slower than compact in all four 7B conditions |
| Fused ragged attention | One Triton launch covers rows and query heads for supported short queries; read existing K/V and mask directly | Removed most row-level SDPA and head-expansion launches; faster in the paired 14B run |

The fused implementation is in
[fused_ragged_attention.py](../../bass/fused_ragged_attention.py). The
[dispatch](../../bass/split_assisted_decoding.py) uses it for CUDA FP16/BF16
queries of at most 16 tokens and head width at most 128, with zero dropout;
other shapes fall back to per-row SDPA. Q/K/V projections, cache updates,
output projections, and feed-forward layers remain model operations outside
this attention kernel.

## Results: 7B attention ablations

**Setting:** A100-SXM4-80GB; Qwen2.5-7B-Instruct target and
Qwen2.5-0.5B-Instruct assistant; BF16, eager, fixed draft length γ=4; similar
and mixed prompt batches of 4 or 8; 32-token output cap. One short generation
per condition and variant. Rates below are generated output tokens divided by
synchronized batch elapsed time. Parentheses are speedup over **compact SPLIT
in the same condition**, not over AR or PAD.

[Full ablation table](attention_ablations_7b.csv) ·
[E2E speedup figure](attention_ablations_7b.png)
([SVG](attention_ablations_7b.svg))

| Attention variant | Similar BS4 | Similar BS8 | Mixed BS4 | Mixed BS8 |
|---|---:|---:|---:|---:|
| Compact baseline | 34.2 (1.00×) | 45.9 (1.00×) | 36.6 (1.00×) | 38.6 (1.00×) |
| Full mask | 39.1 (1.14×) | 59.6 (1.30×) | 44.6 (1.22×) | 52.5 (1.36×) |
| K/V view slice | 43.0 (1.26×) | 60.5 (1.32×) | 44.0 (1.20×) | 52.0 (1.35×) |
| Compact, one stream | 40.1 (1.17×) | 53.9 (1.17×) | 39.4 (1.08×) | 46.5 (1.20×) |
| Native GQA | 27.3 (0.80×) | 35.0 (0.76×) | 28.8 (0.79×) | 30.2 (0.78×) |
| Full mask, one stream | 46.6 (1.36×) | 78.4 (1.71×) | 54.9 (1.50×) | 68.1 (1.76×) |
| K/V view, one stream | 49.7 (1.45×) | 75.8 (1.65×) | 53.0 (1.45×) | 62.8 (1.63×) |

PAD in these same four conditions ran at 61.4, 123.7, 66.2, and 99.1 tok/s,
respectively. Thus the 7B SPLIT ablations improved SPLIT while still trailing
PAD in this run. The [32-prompt one-stream check](source/single_stream_32_7b.json)
matched multi-stream full-mask SPLIT on all 32 prompts. The
[broader full-mask check](source/full_mask_broader_suite_7b.json) found 15/32
full-mask versus compact token-sequence differences. Speedups do not establish
exact-token equivalence between all variants.

## Results: fused attention on 14B

The [short-run profile](fused_profile_14b.csv) compared full-mask one-stream
and fused attention on the same 14B/0.5B BF16 eager input batches, fixed γ=4,
32-token cap. At BS8, the total launch count fell from **153,364 to 73,492**
and total CUDA kernel execution from **1,212 to 748 ms**. Within the labeled
attention ranges, GQA expansion fell from 23,040 to 1,152 launches and SDPA
from 61,440 to 3,456; the fused kernel contributed 1,368 launches. Some
fallback SDPA remains. Profile scopes can overlap, so phase times must not be
summed into an E2E time. See the [launch-count figure](fused_kernel_counts_14b.png)
([SVG](fused_kernel_counts_14b.svg)).

The larger [paired generation run](fused_paired_14b.csv) used an
A100-SXM4-80GB, Qwen2.5-14B-Instruct target, 0.5B assistant, BF16 SDPA, eager
execution, fixed γ=3, greedy generation, the first 160 HumanEval tasks, and a
256-token cap. Each pair used the same dataset and batch size; there was one
timed repetition. **Speedup is fused E2E tok/s divided by full-mask one-stream
E2E tok/s at the same batch size.**

[Paired throughput figure](fused_paired_14b.png)
([SVG](fused_paired_14b.svg)) ·
[Full paired table with first/later rates, acceptance, PTL, and pass@1](fused_paired_14b.csv)

| Batch | Full-mask one-stream | Fused ragged | Fused speedup | Pass@1, full-mask → fused |
|---:|---:|---:|---:|---:|
| 4 | 84.4 tok/s | 108.7 tok/s | 1.29× | 119/160 → 118/160 |
| 8 | 103.0 tok/s | 174.2 tok/s | 1.69× | 118/160 → 117/160 |
| 16 | 118.0 tok/s | 239.2 tok/s | 2.03× | 114/160 → 118/160 |

The attention-level causal oracle passed for the fused kernel. The
[short-generation validation](source/fused_validation_14b.json) matched
10/12 full-mask output rows exactly, and the 160-task paired run recorded
121/160, 125/160, and 116/160 exact row matches at BS4/8/16. Pass@1 stayed
close in that run, but exact-token equivalence is **not** established. The
fused path became the SPLIT default with this limitation documented.

## Reproduce

Regenerate all four CSVs and three PNG/SVG figure pairs from the small
[source snapshots](source/) in this folder; this uses CPU only and does not
start a remote GPU run:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
  python results/split_optimization/plot.py
```

The source snapshots preserve the [7B ablation](source/ablation_7b.json),
[7B profile](source/baseline_profile_7b.json),
[14B profile](source/fused_profile_phases_14b.json), and
[14B paired timing](source/fused_paired_timing_14b.csv) and
[pass@1](source/fused_paired_pass1_14b.json) reports. Experiment drivers are
[split_attention_ablations.py](../../experiments/split_attention/split_attention_ablations.py),
[split_fused_profile.py](../../experiments/profiling/split_fused_profile.py),
and [timing_benchmark.py](../../experiments/timing/timing_benchmark.py).
For a new measurement of current fused SPLIT against PAD and AR, use the
[portable benchmark CLI](../../docs/PORTABLE_BENCHMARK.md) and select the
matching model, input, precision, and draft lengths. The historical attention
ablations still use their experiment drivers and saved snapshots above.
