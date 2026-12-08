# PAD target-cache optimization

This folder records how we identified and reduced PAD's target K/V cache work.
It contains [curated source measurements](source/), [CSV tables](paired_throughput_14b.csv),
[figures](paired_throughput_14b.png), and a [local plotting script](plot.py).
Comparisons below use methods measured within the **same run**.

## How we identified the bottleneck

After verification, the original PAD path cropped the target cache, gathered
each row's valid K/V into a left-packed layout, then zeroed invalid slots with
`masked_fill`. This operated on keys and values in every target layer on every
speculative round. The work is in
[`_pad_pack_dynamic_cache()`](../../bass/pad_assisted_decoding.py), called by
the `bass.round.target_cache_pack` phase. Logical token IDs are packed
separately and still need to be aligned for the next round.

The [focused compiled profile](cache_pack_profile_14b.csv) used an A100
SXM4 80GB, Qwen2.5-14B-Instruct target and 0.5B-Instruct assistant, BF16
SDPA, BS8, fixed draft length 4, and two batches comprising the first 16
HumanEval tasks with a 256-token output cap. Values sum the two batches:

| Target-cache layout | Cache-pack CPU scope | Cache-pack CUDA execution | Cache-pack launches |
|---|---:|---:|---:|
| Gather and zero | 1,096.9 ms | 417.9 ms | 34,264 |
| Gather, no zero | 406.5 ms | 238.8 ms | 12,184 |
| Keep physical holes | 38.4 ms | 3.4 ms | 1,020 |

[Cache-pack cost figure](cache_pack_profile_14b.png)
([SVG](cache_pack_profile_14b.svg)). CPU scope time includes submission and
waiting; CUDA time measures kernel execution. They do not add to E2E time.
The holes run generated 1,740 tokens versus 1,658 for each packed variant,
so its E2E duration here is not a same-output speedup measurement.

## What we tried

| Layout | Target cache after a round | Observation |
|---|---|---|
| Gather and zero | Move valid K/V together; set masked slots to zero | Historical reference |
| Gather, no zero | Move valid K/V; leave masked slots nonzero | Removes `masked_fill`; matched packed PAD on 160/160 tasks in both paired runs |
| Keep physical holes | Leave rejected K/V in place; exclude them with a separate target mask on later forwards | Removes repeated target-cache gather and zeroing; short validation passed, longer output differs |

The [no-zero validation](source/no_zero_validation_14b.json) deliberately
poisoned invalid slots and passed a 24-token BS4 generation check. Its
isolated 48-layer, width-256 cache-pack benchmark measured **7.05 ms** with
zeroing and **2.44 ms** without. This is not an E2E generation result. The
[physical-holes validation](source/holes_validation_14b.json) matched the
packed path on three short cases; the mixed BS4 case exercised 584 physical
hole occurrences and nonzero invalid values.

The current code sets `PAD_KEEP_TARGET_CACHE_HOLES=True`: method `pad` uses
physical holes, and SPLIT shares that PAD target-cache pipeline. In the
**historical paired runs below**, `pad` meant gather and zero. The old path
is now selectable as `pad_cache_packed` in
[timing_benchmark.py](../../experiments/timing/timing_benchmark.py).

## Results: paired 160-task HumanEval runs

Each run used an A100 SXM4 80GB, Qwen2.5-14B-Instruct target and 0.5B
assistant, BF16 SDPA, greedy generation, BS8, fixed draft length 4, the
first 160 HumanEval tasks, a 256-token output cap, and **one timed
repetition**. Compiled and eager results are separate. Parentheses are E2E
speedup over AR in that run. The [full paired table](paired_throughput_14b.csv)
also includes first/later throughput, acceptance, First/Last/All mean
per-token latency (PTL), exact-token counts, and speedup over packed PAD.

[Paired throughput figure](paired_throughput_14b.png)
([SVG](paired_throughput_14b.svg)).

| Forward mode | Method | E2E tok/s (vs AR) | Accepted length | Pass@1 | All mean PTL | Exact vs packed PAD |
|---|---|---:|---:|---:|---:|---:|
| Compiled | AR | 129.3 (1.00×) | — | 117/160 | 34.24 ms/token | — |
| Compiled | Gather and zero | 139.7 (1.08×) | 3.108 | 116/160 | 33.76 ms/token | 160/160 |
| Compiled | Gather, no zero | 148.9 (1.15×) | 3.108 | 116/160 | 31.70 ms/token | 160/160 |
| Compiled | Keep physical holes | 155.3 (1.20×) | 3.095 | 118/160 | 30.71 ms/token | 129/160 |
| Eager | AR | 110.7 (1.00×) | — | 118/160 | 40.26 ms/token | — |
| Eager | Gather and zero | 172.3 (1.56×) | 3.137 | 118/160 | 28.08 ms/token | 160/160 |
| Eager | Gather, no zero | 175.2 (1.58×) | 3.137 | 118/160 | 27.70 ms/token | 160/160 |
| Eager | Keep physical holes | 174.2 (1.57×) | 3.097 | 119/160 | 27.01 ms/token | 124/160 |

No-zero improved over packed PAD by **1.07×** in compiled mode and **1.02×**
in eager mode. Holes improved by **1.11×** and **1.01×**, respectively; in
the eager run, no-zero was slightly faster than holes. Holes differed from
packed PAD on 31 compiled and 36 eager tasks. Similar pass@1 is not proof of
exact-token equivalence. These are one-repetition results for this workload.

## Current default check

The later [current-default eager run](source/current_default_eager_14b.csv)
used the same GPU, models, precision, dataset subset, and 256-token cap. Its
BS8, fixed-length-4 subset recorded:

| Method | E2E tok/s (vs AR) | Accepted length | Pass@1 | All mean PTL |
|---|---:|---:|---:|---:|
| AR | 111.0 (1.00×) | — | 118/160 | 40.12 ms/token |
| PAD, holes default | 172.5 (1.55×) | 3.097 | 119/160 | 27.25 ms/token |
| Fused SPLIT, holes pipeline | 192.9 (1.74×) | 3.101 | 116/160 | 25.51 ms/token |

This run did not measure packed PAD; use the paired tables for cache-layout
comparisons. Its source table also contains other batch sizes and lengths.

## Reproduce

Regenerate the two CSV tables and both PNG/SVG figure pairs from the source
snapshots. This command uses CPU only and starts no remote job:

```bash
uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
  python results/pad_optimization/plot.py
```

Source run IDs: compiled paired `20261208T031119Z-compiled-1664229`, eager
paired `20261208T035245Z-eager-1676956`, compiled profile
`20261208T040835Z-compiled-1682091`, and current-default eager
`20261208T045234Z-eager-1694326`. Timing and pass@1 snapshots are separate;
[token agreement](source/token_agreement_compiled_14b.json) was derived from
saved task completions. Drivers are
[cache_zero_ablation.py](../../experiments/pad_correctness/cache_zero_ablation.py),
[cache_holes_ablation.py](../../experiments/pad_correctness/cache_holes_ablation.py),
and [timing_benchmark.py](../../experiments/timing/timing_benchmark.py). For a
new measurement of the current cache-holes PAD against AR and fused SPLIT,
use the [portable benchmark CLI](../../docs/PORTABLE_BENCHMARK.md). The
historical packed and no-zero ablations remain documented by their saved
snapshots and experiment drivers above.
