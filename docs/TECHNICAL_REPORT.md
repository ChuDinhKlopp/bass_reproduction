# BASS Reproduction: Batched Assisted Speculative Decoding in Hugging Face Transformers

**Technical report — November 2026**

## Abstract

This project reproduces the core batching mechanisms of *BASS: Batched Attention-optimized Speculative Sampling* inside Hugging Face Transformers. The implementation preserves the upstream `GenerationMixin.generate()` and assisted-decoding control flow while adding two decoding methods. **BASS-PAD** allows every request to accept and commit a different number of speculative tokens, then repacks token and key/value (KV) state into a common rectangular batch. **BASS-SPLIT** reuses the complete PAD control path while keeping projections and FFN batched. Its current default uses fused ragged attention for supported short CUDA queries and full-mask per-row SDPA as a fallback. The former full-mask single-stream default, compact K/V, and concurrent-stream variants remain available for comparison. A bounded implementation of the paper's adaptive draft-length rule is also included.

The reproduction uses Qwen2.5-1.5B-Instruct as the target and Qwen2.5-0.5B-Instruct as the assistant on one NVIDIA Tesla T4. Controlled tests validate rejection, correction, bonus and EOS paths, independent advancement, cache synchronization, causal offsets, invalid-tail isolation and batch permutation. The remaining exact-token differences from target-only autoregressive (AR) decoding occur at one- or two-ULP BF16 logit ties after all structural invariants pass. In the 18-configuration timing experiment, PAD reaches 1.080× AR throughput at batch size four on similar-length inputs and 1.049× on mixed lengths. SPLIT is correct but slower because Python row compaction, stream submission and multiple attention launches cost more than the padded work they remove on this implementation and GPU.

## 1. System and upstream execution flow

The target model and tokenizer are `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; the assistant is `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`. Experiments use PyTorch 2.11.0+cu130, Transformers 5.20.2, BF16, SDPA, static batches, greedy decoding, seed 1234 and a 128-token generation limit.

The implementation deliberately retains the upstream assisted-decoding sequence. `generate()` validates inputs and generation configuration, prepares model inputs and cache state, selects a decoding mode, constructs an `AssistedCandidateGenerator`, and dispatches into an assisted-decoding loop. Each speculative round then (1) asks the assistant for draft candidates, (2) prepares the committed prefix plus candidates for the target, (3) runs one target verification forward, (4) counts the consecutive draft matches, (5) commits matching drafts plus one correction or bonus token, (6) crops cache entries belonging to rejected candidates, and (7) updates generation state and stopping criteria.

The upstream routine uses scalar lengths and one batch-wide match count, which is appropriate for one request but cannot represent independent acceptance in a ragged batch. The reproduction therefore changes only the state that must become per-request and the operations that must preserve each row's logical history. Candidate generation, target model forward functions, model projections, Transformers cache types and normal output/stopping infrastructure remain in place.

<figure>
<img src="report_assets/pad_execution_flow.png" alt="PAD execution flow" />
<figcaption>Figure 1. PAD follows the upstream assisted-decoding loop. Gray blocks are preserved Hugging Face operations, blue blocks adapt upstream operations to per-request state, and green blocks are PAD-specific additions.</figcaption>
</figure>

## 2. BASS-PAD implementation

PAD initializes vector state for the batch: `unfinished_sequences[B]`, `generated_counts[B]`, per-row valid lengths and `n_matches[B]`. A round still uses one common physical draft width, bounded by the largest remaining budget among active rows. Finished rows remain in the static batch but are masked and cannot advance.

After target verification, PAD computes consecutive matches independently for every row. If row *i* matches `m_i` draft tokens, it commits those `m_i` drafts and exactly one target-selected token: a correction after rejection or a bonus after full acceptance. EOS and each row's remaining generation budget clip the committed block. This preserves speculative decoding's token-selection rule while allowing accepted lengths such as `[5, 4, 2, 1]` in one round.

Different accepted lengths introduce holes when the new blocks are appended to already left-padded prefixes. `_pad_pack_ids()` performs a stable pack: valid tokens keep their order and every invalid slot moves to the left. The resulting `input_ids[B,W]` and `attention_mask[B,W]` are rectangular, but the mask expresses each row's true history. Logical position IDs are regenerated from the packed mask rather than from physical columns.

Target verification temporarily appends the full candidate width to every row, so the returned target cache contains valid and rejected positions. `_pad_pack_dynamic_cache()` applies the committed validity mask to every layer's K/V tensors and packs valid entries into the common width. The assistant cache requires a separate synchronization step because it describes assistant drafting rather than target verification: rejected draft entries and the last accepted draft are removed as required, retained entries are packed, and the next assistant call replays the uncached accepted tail plus correction/bonus token. A fresh-prefill fallback is used when safe synchronization cannot be guaranteed.

Finally, PAD replaces the temporary uniform generation mask with the packed mask, updates model kwargs, increments `generated_counts` by each row's valid committed count, and clears `unfinished_sequences[i]` only when row *i* commits EOS or reaches 128 generated tokens. Physical tensor width is never used as a per-request stopping count.

<figure>
<img src="report_assets/pad_commit_pack.png" alt="PAD commit and left-pack example" />
<figcaption>Figure 2. Four rows commit different token counts. Appending creates right-side holes; stable packing moves all invalid slots left while preserving each request's token order.</figcaption>
</figure>

## 3. BASS-SPLIT and adaptive drafting

SPLIT is intentionally not a second decoding engine. `_split_assisted_decoding()` temporarily registers a Qwen attention implementation and delegates the entire generation loop to `_pad_assisted_decoding()`. It therefore inherits PAD's per-request acceptance, token packing, cache rollback, assistant synchronization, masks, position IDs and stopping behavior.

Only SDPA changes. Q, K and V projections remain batched. For each row, SPLIT selects the mask-visible K/V columns, expands grouped-query heads, and launches one SDPA operation on a row-specific CUDA stream. After joining the streams, row outputs are concatenated back into `[B,Hq,Q,D]`; output projection and feed-forward layers continue as ordinary batched operations. This realizes the paper's logical separation of unequal K/V lengths without changing the surrounding model forward.

<figure>
<img src="report_assets/split_attention_data_transformation.png" alt="SPLIT attention data transformation" />
<figcaption>Figure 3. SPLIT compacts each row's valid K/V, executes per-row SDPA calls, restores a rectangular output, and leaves the remaining transformer computation batched.</figcaption>
</figure>

The adaptive draft rule is inserted after acceptance and before the next candidate-generation call. A new batch begins with common draft length γ=4 and state `s=0`. The update uses accepted *draft* tokens only; correction and bonus tokens indicate progress but do not inflate assistant quality. If at least one active request fully accepts γ drafts, γ increases by two up to eight and `s` resets. Otherwise γ decreases according to the paper's bounded rule, never below the best observed acceptance and never below one. The resulting scalar is assigned to the candidate generator for the next round. Tokens, masks, caches and positions are untouched by this policy update.

<figure>
<img src="report_assets/adaptive_draft_algorithm.png" alt="Adaptive draft-length algorithm" />
<figcaption>Figure 4. Bounded batch-level adaptation of the common draft length from per-request accepted-draft counts.</figcaption>
</figure>

## 4. Experimental method and correctness

CNN/DailyMail source records were frozen once with complete chat-template token IDs. The file contains 16 development and 64 test records, each represented in a similar-length workload of about 512 tokens and a mixed workload cycling through about 128, 256, 640 and 1024 tokens. Freezing IDs removes repeated dataset scans and tokenizer drift. The main experiment evaluates AR, PAD and SPLIT at batch sizes 1, 4 and 8 for both workloads: 18 configurations, one warmup and three timed repetitions on all 64 test inputs per workload. Timing starts before target prefill with fresh caches and ends after synchronized batch completion. Reported metrics include committed output tokens/s, completion time, peak allocated GPU memory and padding fraction.

Correctness testing combines natural prompts with controlled cases. The suite forces first-draft and middle rejection, full acceptance, accepted-draft EOS, correction-token EOS, bonus-token EOS and output limits. It checks full-acceptance cache catch-up, assistant cache values over multiple rounds, fresh-prefill fallback, unequal K/V lengths, single-query drafting, multi-query verification, explicit lower-right causal offsets, poisoned invalid K/V tails, row permutation and mixed outcomes in the same batch.

The 32-prompt diagnostic found 47 first mismatches against target-only AR: 25 PAD and 22 SPLIT. Every mismatch had the same committed prefix and valid token/mask/position/cache geometry. All 28 target attention layers were compared at the disputed query with a per-row float64 attention reference; the maximum relative L2 error was 0.002304. Every decision was a BF16 near tie: 42 competing-token gaps were 0.125 and five were 0.25, equal to only one or two BF16 ULPs at the corresponding scale. A fresh full-prefix replay selected the AR token in 27 cases, the speculative token in 19 and a third tied candidate in one. The dependence on valid execution shape, together with passing geometry and cache oracles, classifies these differences as finite-precision argmax changes rather than a demonstrated PAD/SPLIT state-management defect.

## 5. Performance results and analysis

| Workload | Batch | AR tok/s | PAD tok/s (×AR) | SPLIT tok/s (×AR) |
|---|---:|---:|---:|---:|
| Similar | 1 | 24.091 | 13.032 (0.541×) | 11.823 (0.491×) |
| Similar | 4 | 26.501 | 28.615 (1.080×) | 16.483 (0.622×) |
| Similar | 8 | 40.750 | 38.819 (0.953×) | 18.753 (0.460×) |
| Mixed | 1 | 23.524 | 12.581 (0.535×) | 11.476 (0.488×) |
| Mixed | 4 | 18.181 | 19.073 (1.049×) | 12.781 (0.703×) |
| Mixed | 8 | 23.688 | 22.512 (0.950×) | 14.094 (0.595×) |

<figure>
<img src="../results/figures/bass_main_throughput.png" alt="Main throughput results" />
<figcaption>Figure 5. Median committed output throughput; error bars show the range across three repetitions.</figcaption>
</figure>

PAD provides a small gain at batch size four but does not surpass AR at batch size eight. The failure is not caused by draft quality alone. In the focused batch-eight trace, PAD and SPLIT reduce logical target steps from 128 to 41–43 and generate about 3.0–3.12 tokens per logical target step. Draft acceptance is 52–57%. Thus speculative decoding successfully removes target iterations, but each speculative round adds assistant generation, wider target verification and cache/mask packing.

| Method | Workload | Round scope | First round, prefill-inclusive | Later drafting | Later verification | Acceptance / synchronization | Cache + control |
|---|---|---:|---:|---:|---:|---:|---:|
| PAD | Similar | 9.32 s | 39.4% | 18.2% | 5.3% | 33.7% | 3.3% |
| SPLIT | Similar | 21.71 s | 20.6% | 47.3% | 16.3% | 14.2% | 1.6% |
| PAD | Mixed | 17.50 s | 46.5% | 9.2% | 2.5% | 38.5% | 3.3% |
| SPLIT | Mixed | 26.51 s | 57.3% | 28.7% | 11.5% | 1.7% | 0.8% |

The table reports host-side `record_function` attribution. The first assistant and target forwards are combined because they include prompt prefill plus the first draft and verification. CUDA is asynchronous, so a synchronizing acceptance operation can inherit target work enqueued by the preceding scope; these columns are therefore diagnostic attribution rather than independent GPU kernel totals. Even with that limitation, the comparison localizes SPLIT's extra time to the drafting and verification scopes, while cache packing and Python control remain small.

SPLIT additionally pays for Python indexing, one attention launch per row, CUDA stream submission/join and output concatenation. The attention microbenchmark makes this cost explicit. At batch eight, Q=1, PAD takes 974 μs on uniform K/V and 1876 μs on mixed K/V, whereas SPLIT takes 5986 and 5991 μs. Q=5 shows the same pattern. SPLIT exactly matches the per-row attention oracle; PAD's maximum microbenchmark relative L2 difference is about 9.2×10⁻⁵, but PAD is far faster because it executes one fused batched SDPA call.

<figure>
<img src="../results/figures/bass_attention_microbenchmark.png" alt="PAD and SPLIT attention microbenchmark" />
<figcaption>Figure 6. Attention latency and numerical error for batch sizes four/eight, query lengths one/five and uniform/mixed K/V lengths.</figcaption>
</figure>

The adaptive development sweep selects fixed γ=1 for similar inputs and γ=2 for mixed inputs. On the held-out test, the selected fixed policies reach 37.23 and 21.56 tokens/s; Algorithm 1 reaches 28.25 and 18.13 tokens/s, or 0.759× and 0.841× the fixed policies. The adaptive mechanism is implemented and validated, but its parameters are not optimal for this model pair and T4 execution regime.

<figure>
<img src="../results/figures/adaptive_results.png" alt="Adaptive draft results" />
<figcaption>Figure 7. Fixed-γ development sweep, held-out fixed-versus-adaptive comparison and representative γ traces.</figcaption>
</figure>

## 6. Conclusion

The reproduction implements PAD and SPLIT as surgical extensions of Hugging Face assisted decoding rather than replacement engines. PAD demonstrates correct independent request advancement, packed target and assistant caches, logical positions and per-request stopping. SPLIT demonstrates the intended per-sequence attention semantics while retaining batched projections and feed-forward work. The experiments show a narrow PAD throughput win at batch size four and a clear SPLIT dispatch bottleneck on T4. The most direct next optimization is a fused/custom ragged attention kernel that removes Python row slicing and per-row launch overhead; adaptive drafting should then be retuned jointly with the kernel and model pair. The negative performance result is still informative: reducing decoder steps is necessary, but not sufficient, when the cost of each speculative round grows faster than the work eliminated.

## References

1. Qian et al., “BASS: Batched Attention-optimized Speculative Sampling,” 2024.
2. Hugging Face Transformers 5.20.2, `GenerationMixin` and assisted candidate-generation implementation.
3. Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct model repositories, pinned revisions listed above.
4. CNN/DailyMail 3.0.0 dataset.
