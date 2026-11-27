# BASS paper summary and reproduction design note

## Paper summary

Qian et al. introduce **Batched Attention-optimized Speculative Sampling
(BASS)** to extend speculative decoding from one sequence to a batch of
independently advancing sequences [1]. In ordinary autoregressive decoding,
the target model produces one token per request and step. This repeatedly
loads model weights and KV-cache data while performing relatively little
computation, so GPU compute capacity is underused. Single-request speculative
decoding improves utilization by asking a smaller draft model for several
candidate tokens and verifying them in one target-model forward pass. Its
parallelism, however, is limited to the draft window.

A direct batched implementation introduces a new problem. Different requests
accept different consecutive prefixes of their drafts. If the entire batch is
forced to advance by the shortest accepted prefix, the probability that every
row accepts another token decreases rapidly with batch size. Allowing each row
to advance independently preserves useful accepted work, but produces unequal
logical sequence and KV-cache lengths. Standard transformer kernels expect
rectangular tensors, especially at the attention boundary.

The paper proposes two attention strategies for this ragged state:

- **BASS-PAD** pads K, V and attention-probability tensors to the longest row
  and executes batched attention. It avoids extra per-row launches but performs
  work on masked padding.
- **BASS-SPLIT** launches attention computation separately for each request at
  its valid KV length. It avoids padded attention work but pays indexing and
  kernel-launch overhead. The row kernels may execute concurrently.

Both strategies apply during assistant drafting and target verification. Only
attention becomes length-aware: QKV projection, attention output projection
and feed-forward layers remain normally batched so their parameter reads are
shared. The paper expects PAD to be attractive when row lengths are similar
and SPLIT to become more attractive as length disparity grows.

BASS also introduces an adaptive common draft length. Let `x_i` be the number
of accepted draft tokens for active request `i`. If any request accepts the
entire current draft, Algorithm 1 increases the next draft length. Otherwise,
it decreases the length by an amount based on the current length and whether
the previous update was also a decrease, while never dropping below one or the
largest `x_i`. The objective is to exploit periods of strong target–assistant
agreement without repeatedly generating drafts that will be rejected. The
paper reports substantial improvements using custom CUDA kernels and an A100,
but matching its maximum speedup is not a requirement of this reproduction.

## Reproduction design

This implementation uses Hugging Face Transformers `5.20.2`, PyTorch
`2.11.0`, Qwen2.5-1.5B-Instruct as the target and Qwen2.5-0.5B-Instruct as the
assistant. It deliberately preserves the upstream `_assisted_decoding` order:

```text
assistant candidates -> target verification -> acceptance -> token/KV commit
-> generation-state update -> stopping
```

The patch reuses `GenerationMixin`, `AssistedCandidateGenerator`,
`DynamicCache`, Qwen model forwards, RoPE/GQA code, stopping criteria and SDPA.
The original code is the batched control flow, per-request cache management,
PAD/SPLIT attention integration, adaptive rule and validation harnesses.

### PAD

`_pad_assisted_decoding` replaces scalar single-request state with per-request
vectors for accepted matches, committed output counts and finished status. A
single target forward still verifies the common physical draft width, but each
row commits its own consecutive matches plus the target correction or bonus
token. Valid tokens are then stably packed into a rectangular tensor with all
invalid storage slots on the left. Attention masks record physical validity,
while position IDs are computed from each row's cumulative valid-token count,
so RoPE positions follow logical history rather than storage columns.

Target KV entries produced for rejected candidates are rolled back and packed
with the same row validity. The assistant retains a separate cache. After the
target decision, its K/V tensors are synchronized to the committed per-row
history; if safe reuse cannot be established, the cache is dropped and the
next assistant call performs a fresh prefill. Requests stop independently when
they commit EOS or reach 128 valid generated tokens. Physical tensor width is
never used as a request's generated-token count.

### SPLIT

`_split_assisted_decoding` delegates all acceptance, packing, cache and
stopping behavior to PAD and changes only Qwen attention. QKV projections are
computed for the full batch. At the SDPA boundary, each row selects its valid
K/V columns, expands grouped-query heads as required, and launches a per-row
SDPA operation on a CUDA stream. Row outputs are restored to one rectangular
batched tensor before the output projection and FFN. This demonstrates the
paper's attention isolation without running the whole model once per request.
Unlike the paper's optimized CUDA implementation, the reproduction uses
PyTorch boolean indexing and a Python launch loop and retains rectangular KV
storage; these choices are correct but expensive.

### Adaptive draft length

The paper's transition rule is inserted after per-request acceptance, using
accepted **draft** counts only—correction and bonus tokens do not affect
`x_i`. The assignment-specific parameters are initial length 4, increase 2,
decrease parameter 10, and bounds `[1, 8]`. Draft length and the consecutive-
decrease state reset for every new batch. PAD and SPLIT share this control
path.

## Validation and measured outcome

Controlled tests cover first-token rejection, accepted-draft/correction/bonus
EOS, full-acceptance cache catch-up, assistant-cache values, poisoned invalid
KV tails, row permutation, causal offsets, independent advancement and
per-request limits. A GPU CLI smoke test at batch size 4 produced exact AR,
PAD and SPLIT token IDs for all rows. The larger 32-input diagnostic retained
all exact-token mismatches and inspected their first differing decision. The
committed prefixes and mask/position/cache geometry agreed; disputed logits
were BF16 near ties of one or two ULPs, and per-layer attention agreed with a
float64 row reference. These differences are reported rather than replaced by
semantic-similarity metrics.

On the final Tesla T4 experiment, PAD exceeded same-batch AR at batch size 4:
`28.61` versus `26.50` output tokens/s for similar lengths (`1.080x`) and
`19.07` versus `18.18` for mixed lengths (`1.049x`). At batch size 8 it reached
about `0.95x` AR. SPLIT was slower in every main configuration; at batch size 8
it achieved `18.75` tokens/s on similar inputs and `14.09` on mixed inputs.
Profiling attributes this to per-layer row compaction, GQA expansion, Python
stream management and many small attention launches. The adaptive experiment
selected fixed `gamma=1` for similar inputs and `gamma=2` for mixed inputs;
Algorithm 1 reached `0.759x` and `0.841x` of those selected fixed policies,
respectively. Thus this reproduction supports the paper's systems insight—
independent advancement is feasible, and padding versus launch cost determines
the useful attention strategy—while also showing that an unoptimized SPLIT
path and a generic adaptive heuristic need not improve performance on a
smaller model and T4 GPU.

## Reference

[1] H. Qian et al., “BASS: Batched Attention-optimized Speculative Sampling,”
arXiv:2404.15778, 2024.
