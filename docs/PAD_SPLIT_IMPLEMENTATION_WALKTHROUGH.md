# PAD and SPLIT implementation walkthrough

This document explains the current PAD and SPLIT implementations by following the control flow of Hugging Face Transformers' upstream `_assisted_decoding`. At each point where PAD or SPLIT differs, it describes:

1. the upstream behavior;
2. the input to the changed block;
3. the output from the changed block;
4. how those inputs or outputs differ from upstream; and
5. what the changed code does.

The implementation discussed here is in:

- `bass/pad_assisted_decoding.py`
- `bass/split_assisted_decoding.py`
- `bass/integration.py`
- the synchronized `%%writefile` cells in `hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb`

The upstream reference is the unmodified `_assisted_decoding` from the pinned
Transformers 5.20.2 installation. The notebook no longer copies
`transformers/generation/utils.py` or `candidate_generator.py`; its integration
context temporarily replaces only the model class's `_assisted_decoding`
method. The historical shortest-prefix BATCH control is isolated in
`legacy/batch_shortest_prefix_diagnostic.py` and is not part of the PAD/SPLIT
patch.

## 1. Scope and terminology

The current implementation targets:

- decoder-only Qwen2.5 models;
- greedy decoding;
- one target tokenizer shared with the assistant;
- fixed assistant draft length, normally `gamma = 4`, or the opt-in BASS
  Algorithm 1 common adaptive length;
- full-attention `DynamicCache` layers;
- 2-D attention masks;
- independently advancing requests in PAD and SPLIT.

The following symbols are used throughout:

| Symbol | Meaning |
|---|---|
| `B` | Batch size. |
| `S` | Physical width of the rectangular committed-token tensor. |
| `gamma` | Common number of assistant draft tokens for the active batch; fixed at 4 by default or adaptive in `[1,8]`. |
| `x_i` | Accepted assistant draft tokens for row `i`, excluding correction and bonus tokens. |
| `s` | Algorithm 1 decrease-state scalar, either 0 or 1. |
| `T` | Physical KV-cache width. |
| `L_i` | Logical valid-token length for row `i`. |
| `m_i` | Number of consecutive accepted assistant draft tokens for row `i`. |
| `a_i` | Number of tokens committed in the current round, normally `m_i + 1`. |
| `V` | Vocabulary size, 151,936 in the diagnostic run. |

PAD and SPLIT execute the same ordered decoding loop shown below; “state
machine” here describes control flow, not a Python object. SPLIT is currently
PAD plus a different attention backend:

```text
candidate generation
    -> target verification
    -> per-row acceptance
    -> token and KV repacking
    -> assistant-cache synchronization
    -> per-row stopping
```

PAD runs one rectangular SDPA operation with masks. SPLIT keeps PAD's
`input_ids`, attention/position tensors, target and assistant caches,
`generated_counts`, `n_matches`, and `unfinished_sequences`, but removes
invalid KV columns immediately before SDPA and launches one attention operation
per row.

This is an important implementation detail: current SPLIT has compact per-row attention computation, but it does **not** yet have a permanently ragged or paged KV storage format. Boolean indexing creates the compact row tensors at the attention boundary.

## 2. Concrete diagnostic used in this document

The examples below come from Kaggle version 18:

- log: `kaggle-output/version-18/bass-pad-batch-correctness.log`
- target: Qwen2.5-1.5B-Instruct;
- assistant: Qwen2.5-0.5B-Instruct;
- PAD/SPLIT batch size: 4;
- upstream batch size: 1, because upstream rejects larger batches;
- fixed draft length: 4;
- diagnostic generation limit: 8;
- recorded PAD/SPLIT rounds: first two.

The four padded prompts began with physical width 20 and logical lengths:

```text
[10, 20, 8, 12]
```

Their initial mask was therefore equivalent to:

```text
row 0: 0000000000 1111111111
row 1: 1111111111 1111111111
row 2: 000000000000 11111111
row 3: 00000000   111111111111
```

The exact runtime evidence begins near line 315 of the version-18 log for upstream, line 913 for PAD, line 6773 for SPLIT, and line 12629 for SPLIT attention.

## 3. Upstream flow at a glance

Upstream `_assisted_decoding` performs the following flow. The pinned package
implementation lives at `transformers/generation/utils.py::_assisted_decoding`.
The repository's line-addressable source-derived mirror is
`legacy/batch_shortest_prefix_diagnostic.py::_batch_speculative_decoding`;
its only relevant difference here is that the upstream batch-size guard is
commented out so the historical BATCH diagnostic can run.

1. Validate cache support and create the candidate generator. —
   `legacy/batch_shortest_prefix_diagnostic.py:195-223`
2. Reject `batch_size > 1`. —
   `legacy/batch_shortest_prefix_diagnostic.py:246-250` (lines 248-249 are
   commented only in the local BATCH mirror; upstream executes this guard.)
3. Ask the assistant for `gamma` candidate tokens. —
   `legacy/batch_shortest_prefix_diagnostic.py:305-323`
4. Prepare target-model inputs for the committed prefix plus candidates. —
   `legacy/batch_shortest_prefix_diagnostic.py:330-353`
5. Run one target forward and retain `gamma + 1` verification logits. —
   `legacy/batch_shortest_prefix_diagnostic.py:355-366`
6. Find one scalar consecutive-match count. —
   `legacy/batch_shortest_prefix_diagnostic.py:398-403`
7. Commit matching drafts plus one target correction or bonus token, then
   enforce output-length/EOS limits. —
   `legacy/batch_shortest_prefix_diagnostic.py:400-420`
8. Append committed tokens directly to `input_ids`. —
   `legacy/batch_shortest_prefix_diagnostic.py:427-431`
9. Crop rejected target KV positions with one scalar crop amount. —
   `legacy/batch_shortest_prefix_diagnostic.py:433-437`
10. Call `candidate_generator.update_candidate_strategy`, update
    `model_kwargs` through `_update_model_kwargs_for_generation`, and update
    `unfinished_sequences` with `stopping_criteria`. —
    `legacy/batch_shortest_prefix_diagnostic.py:439-498`

The PAD implementation preserves this ordering. Its changes are concentrated
in the per-row variables (`unfinished_sequences`, `generated_counts`,
`n_matches`, and `accepted_lengths`), token/mask packing, target and assistant
cache management, and stopping blocks. SPLIT adds one more change inside the
model's attention call.

---

## 4. Entry checks and initial generation variables

### 4.1 Upstream

Upstream initializes these concrete variables and explicitly rejects a batch:

```python
batch_size, cur_len = input_ids.shape[:2]
if batch_size > 1:
    raise ValueError("assisted generate is only supported for batch_size = 1")
unfinished_sequences = torch.ones(batch_size, ...)
n_matches = 0
```

Input:

- `input_ids: [1, S]`;
- one target `DynamicCache`;
- scalar logical/physical length `S`.

Output variables:

- `unfinished_sequences: LongTensor[1]`, whose value is 1 while the request is active and 0 after it finishes;
- `n_matches: int`, the number of consecutive assistant candidates retained in the current/previous round;
- no per-request generated-token counter is necessary because physical width equals logical width.

### 4.2 PAD patch

Source: `bass/pad_assisted_decoding.py:267-378` for scope checks, candidate
generator construction, and initialization; the variables below are created
at lines 362-378.

PAD first narrows the supported execution scope, then initializes the following
named variables. There is no aggregate PAD state object; the implementation
passes and updates these variables directly.

```python
batch_size, cur_len = input_ids.shape[:2]
unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
max_new_tokens = int(generation_config.max_new_tokens)
generated_counts = torch.zeros(batch_size, dtype=torch.long, device=input_ids.device)
n_matches = torch.zeros(batch_size, dtype=torch.long, device=input_ids.device)
```

| Variable | Type/shape | Exact meaning |
|---|---|---|
| `batch_size` | Python `int` | Number of request rows `B`. |
| `cur_len` | Python `int` | Current physical width `S` of `input_ids`; not a per-row logical length. |
| `unfinished_sequences` | `LongTensor[B]` | 1 for a request that may still commit output; 0 after committed EOS or its own output limit. |
| `max_new_tokens` | Python `int` | Common configured per-request output-token limit. |
| `generated_counts` | `LongTensor[B]` | Number of valid generated tokens committed after each row's prompt. |
| `n_matches` | `LongTensor[B]` | Phase-dependent working variable. It starts at zero, temporarily holds the consecutive draft-match count at line 558, then is overwritten at line 588 with `max(accepted_lengths - 1, 0)` for target-cache cropping and the uncached-final-token convention. After clipping it is not, by itself, the authoritative accepted-draft metric. |

The accepted-draft metric has separate names later in the loop:
`raw_n_matches: LongTensor[B]` snapshots the consecutive matches before
EOS/output-limit clipping, while `accepted_draft_counts: LongTensor[B]` applies
that clipping and is the value consumed by adaptive Algorithm 1. This
distinction matters when the final committed token is an accepted draft EOS.

It also removes stock EOS and maximum-length criteria from the criteria evaluated against physical width:

```python
remaining_stopping_criteria = StoppingCriteriaList(
    criterion
    for criterion in stopping_criteria
    if not isinstance(criterion, (MaxLengthCriteria, EosTokenCriteria))
)
```

Changed input:

- upstream expects `[1, S]`;
- PAD accepts `[B, S]` plus a row-specific 2-D validity mask `[B, S]`.

Changed output:

- `unfinished_sequences: [B]` instead of a single effective flag;
- `generated_counts: [B]` instead of deriving generated length from tensor width;
- `n_matches: [B]` instead of a scalar.

Why this is required:

Once rows accept different numbers of tokens, `input_ids.shape[1]` is only a physical storage width. It cannot determine how many generated tokens belong to each row.

Observed round-0 values:

```text
input_ids shape       [4, 20]
generated_counts      [0, 0, 0, 0]
unfinished_sequences  [1, 1, 1, 1]
target cache length   0
```

### 4.3 Logical position IDs

Source: `bass/pad_assisted_decoding.py:49-52`.

```python
valid = attention_mask.to(torch.bool)
position_ids = (valid.long().cumsum(dim=-1) - 1).masked_fill(~valid, 0)
```

Input:

- physical validity mask `[B, S]`.

Output:

- logical RoPE positions `[B, S]`;
- valid tokens count upward independently in each row;
- padding positions receive zero.

Difference from upstream:

Upstream batch size 1 normally uses one contiguous position range. PAD must distinguish physical cache slots from each row's logical token positions.

For initial logical lengths `[10,20,8,12]`, the last valid position IDs were `[9,19,7,11]`, even though every row had physical width 20.

### 4.4 SPLIT patch

SPLIT does not change this initialization. `_split_assisted_decoding` delegates
to PAD, so it uses the same `input_ids: LongTensor[B,S]`,
`model_kwargs["attention_mask"]: LongTensor[B,S]`,
`model_kwargs["position_ids"]: LongTensor[B,S]`, `n_matches: LongTensor[B]`,
`generated_counts: LongTensor[B]`, and `unfinished_sequences: LongTensor[B]`.

---

## 5. Candidate generation

### 5.1 Upstream

Upstream calls the candidate generator with one sequence:

```python
candidate_input_ids, candidate_logits = candidate_generator.get_candidates(input_ids)
candidate_length = candidate_input_ids.shape[1] - input_ids.shape[1]
```

Observed upstream first assistant forwards:

```text
prompt forward: input [1,10], cache 0 -> 10
draft step 1:  input [1,1],  cache 10 -> 11
draft step 2:  input [1,1],  cache 11 -> 12
draft step 3:  input [1,1],  cache 12 -> 13
```

The fourth draft token is returned as the assistant's uncached final output token, which is why the assistant cache ends at prompt length plus `gamma - 1`.

### 5.2 PAD draft-budget patch

Source: `bass/pad_assisted_decoding.py:397-416`.

Upstream's candidate generator normally derives its limit from one physical input length and one scalar target maximum length. PAD instead calculates the largest remaining valid-token budget among active rows:

```python
remaining_tokens = (max_new_tokens - generated_counts).clamp(min=0)
active_remaining = remaining_tokens[unfinished_sequences.bool()]
max_draft_tokens = min(
    int(candidate_generator.num_assistant_tokens),
    int(active_remaining.max().item()),
)
candidate_generator.main_model_max_length = cur_len + max_draft_tokens + 1
```

Input:

- `generated_counts: [B]`;
- `unfinished_sequences: [B]`;
- configured draft length.

Output:

- one uniform draft window for the current batched assistant call;
- its size is safe for the largest active per-row remaining budget.

Difference from upstream:

- upstream budget is tied to one sequence's physical width;
- PAD's generated-token budget is per row, while the chosen draft-window width remains uniform so assistant QKV/FFN work stays batched.

Observed values:

```text
round 0 remaining tokens  [8,8,8,8] -> max draft 4
round 1 remaining tokens  [3,3,5,6] -> max draft 4
```

#### 5.2.1 Finished-row assistant seed

Source: `bass/pad_assisted_decoding.py`, helpers
`_pad_assistant_seed_ids` and `_pad_assistant_seed_attention_mask`, plus the
candidate-generator call in `_pad_assisted_decoding`.

Once one request finishes, PAD/SPLIT keep its row in the rectangular batch
while other requests continue. Its physical rightmost slot is an invalid PAD
placeholder:

```text
input_ids       [B,T]  row i ends with pad_token_id
attention_mask  [B,T]  row i ends with 0
finished_mask   [B]    row i is True
```

Transformers 5.20.2's generic decoder-only `generate()` warning examines the
final attention-mask column. It therefore reports a retained finished row as
right padding even though that row can no longer commit output. Passing the
real finished-row mask directly to assistant generation produced one warning
per subsequent speculative round.

Before calling the unchanged candidate generator, PAD/SPLIT replace the ignored
final ID with an in-vocabulary non-PAD value and temporarily mark that dummy
slot visible in the assistant-only mask:

```python
assistant_seed_input_ids = _pad_assistant_seed_ids(
    input_ids,
    old_attention_mask,
    previous_finished,
    pad_token_id,
    assistant_model.config.vocab_size,
)
assistant_seed_attention_mask = _pad_assistant_seed_attention_mask(
    candidate_generator.assistant_kwargs["attention_mask"],
    previous_finished,
)
candidate_generator.assistant_kwargs["attention_mask"] = assistant_seed_attention_mask
try:
    candidate_input_ids, candidate_logits = candidate_generator.get_candidates(
        assistant_seed_input_ids
    )
finally:
    candidate_generator.assistant_kwargs["attention_mask"] = real_assistant_mask
```

Output:

- `assistant_seed_input_ids: [B,T]`, identical to `input_ids` except at the
  masked right edge of already-finished rows;
- `assistant_seed_attention_mask: [B,T]`, identical to the real assistant mask
  except that the finished row's dummy tail is temporarily `1`;
- the original committed `input_ids`, attention mask, target cache, and
  assistant cache are not mutated;
- candidates from already-finished rows remain uncommittable because their
  accepted length is forced to zero;
- `_pad_sync_assistant_cache()` uses the real committed mask and excludes the
  temporary dummy K/V before the next round.

Difference from upstream:

- upstream has no retained finished rows during single-request assisted
  decoding and passes `input_ids` directly;
- PAD/SPLIT preserve the upstream candidate-generator call but sanitize the
  semantically ignored finished-row placeholder presented to its nested
  `generate()` call.

This is not logger suppression: active request IDs, masks, positions, and K/V
values are unchanged. Only a finished row receives temporary dummy work, whose
output and cache tail are discarded. Selector `padding_warning_regression`
forces an early EOS row, proves that another assistant draft occurs afterward,
and asserts zero right-padding warnings for both PAD and SPLIT.

### 5.3 PAD candidate output

The candidate-generator API itself remains the upstream API. Its tensors become batched:

```text
candidate_input_ids  upstream [1, S+4]
candidate_input_ids  PAD      [4, 24] in round 0
candidate_logits     PAD      [4, 4, 151936]
assistant cache      PAD      [4, 2, 23, 64]
```

Round-0 draft IDs were:

```text
row 0 [11631, 46444, 374,   264]
row 1 [ 2014,  8253, 279,  2790]
row 2 [ 9926,  2251, 19257, 311]
row 3 [  572,   304, 264,  1584]
```

The assistant's attention mask and position IDs remain aligned with the committed prefix. Candidate tokens are appended by the assistant's own generation process.

### 5.4 SPLIT difference during drafting

SPLIT uses the same candidate generator and the same assistant cache synchronization as PAD. The difference occurs inside each assistant attention layer: assistant QKV projections remain batched, then attention is split per row. Section 11 describes that block.

---

## 6. Preparing target verification inputs

### 6.1 Upstream

Upstream shallow-copies the `model_kwargs` dictionary into `candidate_kwargs`,
extends `candidate_kwargs["attention_mask"]` and
`candidate_kwargs["position_ids"]` to the candidate width, and asks
`prepare_inputs_for_generation` to select the uncached token IDs:

```python
candidate_kwargs = copy.copy(model_kwargs)
candidate_kwargs = _prepare_attention_mask(candidate_kwargs, candidate_input_ids.shape[1], ...)
candidate_kwargs = _prepare_position_ids(candidate_kwargs, new_length, ...)
model_inputs = self.prepare_inputs_for_generation(
    candidate_input_ids,
    next_sequence_length=candidate_length + 1,
    ...,
)
```

Input:

- committed sequence plus four drafts;
- `model_kwargs["past_key_values"]`, whose layer K/V tensors have shape
  `[1,Hkv,T,D]` and one shared valid cache length `T`;
- `model_kwargs["attention_mask"]: [1,S]` and, when present,
  `model_kwargs["position_ids"]: [1,S]`.

Output:

- on the first iteration, the complete prompt-plus-draft sequence;
- on subsequent iterations, the uncached last committed token plus four draft tokens;
- positions corresponding to those tokens.

Observed upstream:

```text
first target verification: input [1,14], cache 0, logits [1,5,V]
later verification:        input [1,3],  cache 14, logits [1,3,V]
```

The later query length was three because the short diagnostic ended near its output limit.

### 6.2 PAD patch

PAD preserves the upstream calls. The changed inputs are
`candidate_kwargs["attention_mask"]: [B,S+gamma]`, derived from the packed
per-row validity mask, and `candidate_kwargs["position_ids"]: [B,S+gamma]`,
whose valid entries contain row-specific logical positions.

Round 0, before a target cache existed:

```text
model_input_ids  [4,24]
attention_mask   [4,24]
position_ids     [4,24]
target cache     length 0
```

Round 1, with a target cache of physical width 24:

```text
model_input_ids  [4,5]
attention_mask   [4,29]
position_ids     [4,5]
target cache     [4,2,24,128]
```

Round-1 query position IDs were:

```text
row 0 [14,15,16,17,18]
row 1 [24,25,26,27,28]
row 2 [10,11,12,13,14]
row 3 [13,14,15,16,17]
```

Input difference from upstream:

- upstream has one contiguous logical history;
- PAD has one shared physical cache width but different row-specific valid histories and RoPE positions.

Output difference from upstream:

- the query block is still rectangular and batched;
- its `position_ids` differ by row;
- its full attention mask includes each row's packed history validity.

### 6.3 SPLIT patch

There is no decoder-level difference here. SPLIT passes exactly the PAD-prepared `model_inputs` to Qwen. The difference begins after Qwen computes batched Q, K, and V.

---

## 7. Target verification forward and logits

### 7.1 Upstream

```python
outputs = self(**model_inputs)
new_logits = outputs.logits[:, -candidate_length - 1:].float()
```

Input:

- one target query block;
- one target cache.

Output:

- `gamma + 1` target distributions: one for each draft token and one possible bonus token;
- target cache containing every candidate position processed by the verification forward.

### 7.2 PAD

PAD leaves this block structurally unchanged. The target forward remains one batched model call.

Observed round 0:

```text
raw logits           [4,5,151936]
verification logits  [4,5,151936]
target layer-0 KV    [4,2,24,128]
```

Observed round 1:

```text
query input           [4,5]
verification logits   [4,5,151936]
target cache length   24 -> 29
target layer-0 KV     [4,2,29,128]
```

The QKV projections, output projections, and FFNs are still ordinary batched Qwen operations.

### 7.3 SPLIT

SPLIT also leaves the decoder-level forward call unchanged. It registers `bass_split` as the model's attention implementation while the PAD flow runs:

```python
config._attn_implementation = "bass_split"
return _pad_assisted_decoding(...)
```

The previous attention implementation is restored in `finally`, so target and assistant configuration changes do not leak into later generation calls.

The actual attention difference is described in Section 11.

---

## 8. Acceptance, correction, bonus, EOS, and budget

### 8.1 Upstream scalar acceptance

Upstream calculates one scalar because batch size is one:

```python
candidate_new_tokens = candidate_input_ids[:, cur_len:]
n_matches = (
    (~(candidate_new_tokens == selected_tokens[:, :-1])).cumsum(dim=-1) < 1
).sum()
valid_tokens = selected_tokens[:, :n_matches + 1]
```

Input:

- candidates `[1,gamma]`;
- target selections `[1,gamma+1]`.

Output:

- scalar `n_matches`;
- rectangular valid tokens `[1,n_matches+1]`.

### 8.2 PAD per-row acceptance tensors

Source: `bass/pad_assisted_decoding.py:555-593`.

```python
matches = candidate_new_tokens == selected_tokens[:, :-1]
n_matches = ((~matches).cumsum(dim=-1) == 0).sum(dim=-1)
accepted_lengths = n_matches + 1
```

The implementation then snapshots and reuses names explicitly as follows:

| Variable | Type/shape | Meaning at this point in the round |
|---|---|---|
| `matches` | `BoolTensor[B,gamma]` | Whether each assistant draft equals the target argmax at that position. |
| initial `n_matches` | `LongTensor[B]` | Consecutive `True` prefix length in `matches`. |
| `raw_n_matches` | `LongTensor[B]` | Snapshot of that consecutive prefix before EOS/output-limit clipping. |
| `accepted_lengths` | `LongTensor[B]` | Number of tokens actually committed this round, including a correction or bonus when present and clipped at EOS/limit. |
| `accepted_draft_counts` | `LongTensor[B]` or `None` | Accepted assistant drafts only; used by adaptive Algorithm 1. |
| final `n_matches` | `LongTensor[B]` | `max(accepted_lengths - 1, 0)`, used for cache crop/packing under the uncached-final-token convention. |
| `accepted_valid` | `BoolTensor[B,max_accepted]` | Valid positions in rectangular `valid_tokens`. |
| `valid_tokens` | `LongTensor[B,max_accepted]` | Committed tokens, with PAD in invalid rectangular tail slots. |

Input:

- candidates `[B,gamma]`;
- target selections `[B,gamma+1]`.

Output:

- final cache-management `n_matches: [B]`;
- actual per-row progress `accepted_lengths: [B]`;
- rectangular `valid_tokens: [B,max(accepted_lengths)]`, with invalid tails replaced by PAD;
- `accepted_valid` marks which entries are real commits.

Round-0 evidence:

```text
candidate row 0 [11631,46444,374,264]
target row 0    [11631,46444,374,264,15811]

candidate row 1 [2014,8253,279,2790]
target row 1    [2014,8253,279,2790,1372]

candidate row 2 [9926,2251,19257,311]
target row 2    [9926,2251,323,311,279]

candidate row 3 [572,304,264,1584]
target row 3    [572,14453,264,47235,315]

raw n_matches     [4,4,2,1]
accepted_lengths  [5,5,3,2]
```

Interpretation:

- rows 0 and 1 fully accepted four drafts, then committed the target bonus;
- row 2 accepted two drafts, rejected `19257`, and committed target correction `323`;
- row 3 accepted one draft, rejected `304`, and committed target correction `14453`.

This is independent advancement: the batch commits 5, 5, 3, and 2 tokens in one verification round.

### 8.3 Per-row budget clipping

Upstream uses physical width:

```python
tokens_budget = generation_config.max_length - input_ids.shape[1]
valid_tokens = valid_tokens[:, :tokens_budget]
```

PAD uses each row's generated count:

```python
remaining_tokens = (max_new_tokens - generated_counts).clamp(min=0)
accepted_lengths = torch.minimum(accepted_lengths, remaining_tokens)
```

Input difference:

- upstream receives one scalar remaining width;
- PAD receives `[B]` remaining valid-token counts.

Output difference:

- one row can be clipped without reducing another row's accepted block.

Round-1 evidence:

```text
remaining budget     [3,3,5,6]
raw n_matches         [2,4,4,3]
accepted before cap   [3,5,5,4]
accepted after cap    [3,3,5,4]
```

Row 1 had full draft acceptance but only three output slots remained, so its commit was clipped to three. The stored draft-match count was recomputed to two, preserving the uncached-final-token convention.

### 8.4 Per-row EOS clipping

Upstream squeezes the batch dimension and searches one token vector. PAD instead builds a per-row valid proposal mask, locates each row's first verified EOS, and applies a row-specific minimum:

```python
eos_found = torch.isin(selected_tokens, eos_token_id) & proposed_valid
first_eos = eos_found.long().argmax(dim=-1) + 1
accepted_lengths = torch.where(
    eos_found.any(dim=-1),
    torch.minimum(accepted_lengths, first_eos),
    accepted_lengths,
)
```

Finished rows are assigned zero accepted length:

```python
accepted_lengths = torch.where(previous_finished, 0, accepted_lengths)
```

SPLIT does not change acceptance, budget, or EOS handling; it inherits this PAD block.

---

## 9. Committing and packing token rows

### 9.1 Upstream direct append

```python
input_ids = torch.cat((input_ids, valid_tokens), dim=-1)
```

Because upstream has one row, physical width and logical length remain identical.

### 9.2 PAD rectangular append and stable packing

Source: `bass/pad_assisted_decoding.py:114-119` for `_pad_pack_ids` and lines
643-654 for its use in the main loop.

PAD first forms an unpacked rectangle:

```python
unpacked_input_ids = torch.cat((input_ids, valid_tokens), dim=-1)
unpacked_mask = torch.cat((old_attention_mask, accepted_valid), dim=-1)
```

Rows with shorter accepted blocks have masked PAD entries on the right. `_pad_pack_ids` then moves invalid positions to the left while preserving chronological order among valid tokens:

```python
order = valid_mask.long().argsort(dim=-1, stable=True)
packed_valid = valid_mask.gather(1, order)
packed_ids = input_ids.gather(1, order).masked_fill(~packed_valid, pad_token_id)
```

Input:

- IDs `[B,S+max(a_i)]`;
- validity mask with row-specific accepted tails.

Output:

- packed IDs with common physical width;
- left-padding followed by a contiguous chronological valid suffix in every row.

Round-0 evidence:

```text
old physical width      20
maximum accepted length 5
new physical width      25
logical additions       [5,5,3,2]
```

Rows 2 and 3 gained extra left PAD slots so their valid suffixes still end at the common physical right edge.

### 9.3 Already-finished rows

When other rows continue, an already-finished row receives no new valid token. PAD shifts that row and places one masked placeholder at the physical end. This keeps the invariant:

```text
target cache width == input_ids width - 1
```

The placeholder is storage only. Its mask is zero, it does not increment `generated_counts`, and it is excluded from output extraction.

### 9.4 SPLIT

SPLIT inherits exactly the same ID and mask packing. It does not maintain a separate ragged token container.

---

## 10. Target KV cropping and repacking

### 10.1 Upstream scalar crop

```python
number_of_tokens_to_crop = candidate_length - n_matches
outputs.past_key_values.crop(-number_of_tokens_to_crop)
```

Input:

- one cache containing all verified candidates;
- scalar accepted-draft count.

Output:

- one contiguous cache ending after accepted draft tokens;
- the correction or bonus token remains uncached for the next round.

### 10.2 PAD shared crop plus per-row validity

PAD cannot crop each row's rectangular cache to a different physical width. It keeps the maximum accepted draft prefix across rows:

```python
number_of_tokens_to_crop = candidate_length - int(n_matches.max().item())
outputs.past_key_values.crop(-number_of_tokens_to_crop)
```

It then describes which remaining slots are valid for each row:

```python
cache_valid_before_pack = torch.cat(
    (
        old_attention_mask,
        arange(n_matches.max()) < n_matches[:, None],
    ),
    dim=-1,
)
```

Finally `_pad_pack_dynamic_cache` applies the same stable chronology-preserving order to every layer's keys and values along temporal dimension `-2`:

```python
gather_index = order[:, None, :, None].expand(...)
packed = states.gather(-2, gather_index)
layer.keys = layer.keys.masked_fill(~packed_valid[:, None, :, None], 0)
layer.values = layer.values.masked_fill(~packed_valid[:, None, :, None], 0)
```

Input:

- target KV `[B,Hkv,T,D]` containing candidate positions;
- per-row accepted draft counts `[B]`;
- old validity mask.

Output:

- rectangular packed KV `[B,Hkv,T_kept,D]`;
- chronological valid keys/values right-aligned consistently with packed token IDs;
- invalid slots exactly zero;
- packed cache-valid mask.

Round-0 evidence:

```text
candidate length       4
n_matches              [4,4,2,1]
max n_matches          4
physical crop amount   0
target cache shape     [4,2,24,128]
valid cached counts    [14,24,10,13]
committed ID width     25
target cache width     24
```

Even though no physical tail was cropped, rows 2 and 3 had rejected candidate slots removed logically by packing and zero masking.

The runtime invariant is checked after every round:

```python
T = outputs.past_key_values.get_seq_length()
if T != new_cur_len - 1 or not torch.equal(
    cached_valid, packed_attention_mask[:, :T]
):
    raise RuntimeError(...)
```

### 10.3 Moving RoPE-encoded keys

Packing moves already-rotated keys between physical tensor slots. It does not recompute RoPE. This is correct only because:

- each key remains paired with its original token and value;
- stable packing preserves token chronology;
- future query `position_ids` are computed from logical valid-token counts rather than physical indices.

### 10.4 SPLIT

Current SPLIT uses the same packed rectangular cache. It changes how this cache is consumed by attention, not how it is stored or repacked.

---

## 11. SPLIT attention patch

This is the only algorithmic difference between current PAD and SPLIT.

### 11.1 Upstream/PAD attention input

Qwen computes Q, K, and V projections in batch. PAD's normal SDPA receives rectangular tensors and a mask:

```text
Q      [B,Hq,Q,D]
K,V    [B,Hkv,T,D]
mask   [B,1,Q,T]
```

One SDPA invocation performs attention for all rows, including arithmetic over padded KV columns that the mask later suppresses.

### 11.2 Registering the SPLIT backend

Source: `bass/split_assisted_decoding.py`, lines 170-172.

```python
ALL_ATTENTION_FUNCTIONS.register("bass_split", split_sdpa_attention_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register("bass_split", sdpa_mask)
```

Input:

- stock Qwen attention dispatch;
- stock Hugging Face causal-mask construction.

Output:

- mask semantics remain the SDPA semantics used by upstream;
- Qwen dispatches the actual attention operation to `split_sdpa_attention_forward`.

This avoids replacing Qwen layers or projections.

### 11.3 Selecting valid KV columns per row

Source: `_valid_attention_columns` and `_split_sdpa_row`, lines 36-89.

For one row, SPLIT determines which key columns are visible to at least one query:

```python
valid_columns = allowed.any(dim=-2)
row_key = row_key[:, :, valid_columns, :]
row_value = row_value[:, :, valid_columns, :]
row_mask = row_mask[..., valid_columns]
```

Input:

- one row view of rectangular Q/K/V;
- one row's causal-plus-padding mask.

Output:

- unchanged query tensor;
- compact K and V containing no fully masked physical columns;
- matching compact attention mask;
- one row's SDPA output.

Difference from PAD:

- PAD passes physical width `T` to one batched SDPA call;
- SPLIT passes logical compact widths `T_i` to separate SDPA calls.

Target round-0 evidence:

```text
Q rectangular shape       [4,12,24,128]
K/V rectangular shape     [4,2,24,128]
mask shape                [4,1,24,24]
compact K lengths         [14,24,12,16]
attention output shape    [4,24,12,128]
```

The compact lengths include each prompt plus all four verification candidates. They differ because initial prompt lengths were `[10,20,8,12]`.

Target round-1 evidence:

```text
Q shape                   [4,12,5,128]
rectangular K/V           [4,2,29,128]
mask                      [4,1,5,29]
compact K lengths         [19,29,15,18]
output                    [4,5,12,128]
```

Assistant prefill evidence:

```text
Q                         [4,14,20,64]
rectangular K/V           [4,2,20,64]
compact K lengths         [10,20,8,12]
output                    [4,20,14,64]
```

### 11.4 Grouped-query attention

Qwen has more query heads than KV heads. Transformers' masked SDPA path repeats KV heads rather than relying on CUDA's masked-GQA support. SPLIT mirrors that behavior per row:

```python
groups = module.num_key_value_groups
row_key = row_key.repeat_interleave(groups, dim=1)
row_value = row_value.repeat_interleave(groups, dim=1)
```

This keeps the output head layout identical to the ordinary Qwen SDPA interface.

### 11.5 Concurrent CUDA streams

Source: `bass/split_assisted_decoding.py:129-167`.

```python
main_stream = torch.cuda.current_stream(query.device)
streams = _split_streams(query.device, batch_size)

for row, stream in enumerate(streams):
    stream.wait_stream(main_stream)
    with torch.cuda.stream(stream):
        outputs[row] = _split_sdpa_row(...)

for stream in streams:
    main_stream.wait_stream(stream)

result = torch.cat(outputs, dim=0)
```

Input:

- Q/K/V projections already produced on the main stream;
- one independent attention problem per row.

Output:

- one row output per CUDA stream;
- concatenated `[B,Q,Hq,D]` output returned to Qwen;
- Qwen's output projection and FFN continue as ordinary batched operations.

The CPU loop submits asynchronous work. `wait_stream` establishes dependencies from batched QKV projection to row attention and from all row attention operations back to the batched output projection. `record_stream` protects tensor lifetime across stream boundaries.

Version-18 events report `execution: "4_cuda_streams"` for target and assistant calls.

### 11.6 Current SPLIT performance limitation

The original per-row SDPA path is a functional PyTorch realization. The current
default uses a fused Triton attention kernel for supported short CUDA queries:

- `fused_ragged` reads masked rectangular K/V across rows and heads in one launch;
- long queries and unsupported shapes fall back to full-mask per-row SDPA on one stream;
- the optional `baseline` path compacts each row at every layer;
- the fallback path still launches per-row attention kernels;
- the compacted path allocates new K/V tensors;
- KV remains physically rectangular between attention calls.

The fused kernel improves the measured SPLIT throughput, while its token output
can differ from the full-mask path.

The full-mask path was selected earlier after an A100 ablation showed higher
throughput than the compacted path. `split_attention_ablation("full_mask_single_stream")`
selects that former default. `split_attention_ablation("full_mask")`
restores separate concurrent streams. Both paths process masked physical K/V
width. On Qwen2.5-7B/0.5B BF16 the full-mask path
differs from compact SPLIT on 15 of 32 correctness prompts; these differences
remain to be classified individually. The compacted path is selected with
`split_attention_ablation("baseline")`.

The opt-in `view_slice` path checks once per shared attention mask whether
each row's valid keys form a contiguous suffix. For such rows it passes
K/V and mask views to per-row SDPA without explicit K/V copies in Python;
the SDPA backend may still materialize an internal copy. Irregular rows keep
the full masked width. The check transfers one small span record per mask to
the CPU; the record is reused across layers and cleared at the next model
forward. This also supports PyTorch inference tensors, which have no version
counter. The
`full_mask_single_stream` and `view_slice_single_stream` ablations isolate
stream overhead. The A100 view-slice validation passed controlled semantics,
invalid-tail isolation, permutation, and causal-offset checks. Its 32-token
ablation showed only 0.99×–1.10× the full-mask throughput. In contrast,
`full_mask_single_stream` measured 1.19×–1.32× multi-stream full-mask throughput
across similar and mixed BS4/BS8 in a 32-token, one-repetition ablation. A
subsequent 128-token A100 check found exact agreement with the multi-stream
full-mask path on all 32 prompts at BS1/4/8, with deterministic outputs,
correct EOS/length stops, and passing controlled, isolation and causal-offset
checks. It served as the default until `fused_ragged` was promoted. The fused
path keeps projections and FFN batched and replaces the per-row attention
launches with one launch for supported short queries. On 160 Qwen2.5-14B
HumanEval tasks, it reached 1.29×, 1.69×, and 2.03× the former default's E2E
throughput at BS4, BS8, and BS16. Exact generated-token agreement was 121/160,
125/160, and 116/160, respectively; pass@1 was close. The multi-stream and
full-mask single-stream paths remain available for comparison.

### 11.7 Measured bottleneck mapping for one speculative round

Here a *round* means all work from one committed prefix to the next committed
prefix: assistant drafting, target verification, acceptance, token/cache
packing, assistant synchronization, and stopping. It is broader than one
`model.forward()` call.

The trace profile now places `torch.profiler.record_function` ranges around the
complete speculative round and each stage below. Profiling is disabled by
default and enabled only while `BASS_TIMING_PROFILE=trace`, so these labels do
not alter correctness or final timing runs. The next GPU trace will expose the
following ranges directly in Perfetto:

```text
bass.speculative_round
bass.round.draft_budget
bass.round.assistant_drafting
bass.round.target_input_prep
bass.round.target_verification
bass.round.verification_logits
bass.round.acceptance
bass.round.token_pack
bass.round.target_cache_pack
bass.round.candidate_strategy
bass.round.generation_update
bass.round.assistant_cache_sync
bass.round.stopping
```

SPLIT additionally labels `row_compaction`, `gqa_expand`, `sdpa`,
`stream_submit`, `stream_join`, and `output_concat` under the `bass.split.*`
prefix. Existing operator-level evidence remains valid; exact semantic-stage
durations require rerunning the trace selector with this instrumentation.

| Round stage | Current cost or evidence | Walkthrough section | Code responsible |
|---|---|---|---|
| Draft-budget calculation | Reductions followed by `.item()` choose one physical draft width and introduce a possible CPU/GPU synchronization. | Section 5.2 | `remaining_tokens`, `active_remaining.max().item()`, and `main_model_max_length`. |
| Assistant drafting | Runs the smaller assistant through up to `gamma` cached decode steps and updates its independent cache. This cost is paid even when target calls are reduced. | Sections 5.3 and 5.4 | `candidate_generator.get_candidates(...)`; SPLIT also replaces assistant attention. |
| Target verification forward | Batched GEMM/matmul for projections, FFN, LM head, and math-SDPA; verification processes up to `gamma+1=5` query positions rather than AR's cached `Q=1`. | Sections 7.2, 7.3, and 11.1 | Stock Qwen `self(**model_inputs)` plus PAD or SPLIT attention. |
| Acceptance/EOS/limit calculation | Elementwise equality, prefix reductions, EOS search, and construction of `accepted_lengths`/`accepted_valid`. Usually smaller than model and cache work, but not yet isolated by a semantic range. | Sections 8.2–8.4 | `matches`, `cumsum`, `sum`, `torch.isin`, `argmax`, and `torch.minimum`. |
| Committed-token packing | Stable sort/gather produces rectangular `input_ids` and `packed_attention_mask`; finished rows also execute `torch.where`. | Sections 9.2 and 9.3 | `_pad_pack_ids` and finished-row placeholder handling. |
| Target-cache crop and repack | Every target layer gathers K and V along time and zeroes invalid slots. This creates memory traffic and many gather/masked-fill kernels outside `self(**model_inputs)`. | Section 10.2 | `past_key_values.crop` and `_pad_pack_dynamic_cache`. |
| Candidate/model-kwargs update | Multiple `max().item()` calls select scalar physical widths; the HF helper extends common-width tensors before PAD replaces the mask and positions. | Section 12.2 | `update_candidate_strategy`, `_update_model_kwargs_for_generation`, `_pad_position_ids`. |
| Assistant-cache synchronization | Reconstructs per-row valid assistant history and repacks every assistant K/V layer, or drops the assistant cache and forces a later full prefill. | Section 13.2 | `_pad_sync_assistant_cache` and `_pad_pack_dynamic_cache`. |
| Per-row stopping | Updates `generated_counts` and `unfinished_sequences`; converting device reductions to Python loop decisions can synchronize. | Section 14.2 | EOS checks, output-limit comparison, retained criteria, and `this_peer_finished`. |
| SPLIT valid-column selection | Per-row boolean indexing invokes `aten::nonzero` and `aten::index` before every row/layer SDPA. In BS8 mixed these accumulated 13.25 s and 13.99 s respectively (nested profiler durations; do not add them as wall time). | Section 11.3 | `_valid_attention_columns` and boolean K/V/mask indexing. |
| SPLIT GQA/attention/dispatch | Repeats K/V heads, launches one math-SDPA per row, synchronizes row streams, and concatenates outputs. BS8 mixed recorded 433,134 CUDA-runtime events versus 50,708 for PAD. | Sections 11.4–11.6 | `repeat_interleave`, row SDPA, stream operations, and `torch.cat`. |

For PAD, the current trace says dense model work is the largest GPU component,
while cache packing and scalar synchronization are the main independent-
advancement overhead candidates between forwards. For SPLIT, per-row valid-KV
selection and launch/synchronization overhead are already demonstrated major
costs in addition to all PAD round costs.

### 11.8 Decoding-step and draft-quality accounting

The trace experiment now records, for every request:

- generated valid tokens;
- logical target-verification steps while that request was active;
- actual committed advancement in every step;
- accepted and proposed draft-token totals;
- draft acceptance rate;
- tokens per logical target step and step reduction relative to one-token AR.

AR has `logical_target_steps == generated_tokens` and therefore exactly one
token per target step. For PAD/SPLIT, one active speculative round is one
logical target-verification step for that request. The accounting asserts:

```text
sum(advancement_per_step) == generated_tokens
```

It also reports physical batched target-forward calls separately. A high draft
acceptance rate and `tokens_per_logical_target_step > 1` prove that speculative
decoding reduces target steps; poor throughput must then be localized within
the semantic round ranges. Values near one token per target step together with
low draft acceptance instead identify assistant quality as the first
bottleneck. This metric concerns target verification: assistant drafting still
executes assistant-model forwards and is measured separately by
`bass.round.assistant_drafting`.

---

## 12. Candidate-strategy, `model_kwargs`, mask, and position update

### 12.1 Upstream

Upstream has one scalar match count:

```python
candidate_generator.update_candidate_strategy(input_ids, new_logits, n_matches)
model_kwargs = self._update_model_kwargs_for_generation(
    outputs,
    model_kwargs,
    num_new_tokens=n_matches + 1,
)
```

### 12.2 PAD

The fixed assistant schedule does not adapt per row, so PAD supplies the largest retained match count to the existing scalar API:

```python
candidate_generator.update_candidate_strategy(
    input_ids, new_logits, int(n_matches.max().item())
)
```

It calls `_update_model_kwargs_for_generation` with the largest committed block
so that the returned `model_kwargs` receives `outputs.past_key_values` and a
physical mask extension of `max_accepted` columns:

```python
num_new_tokens = max_accepted
```

It then replaces the helper's ordinary all-valid mask extension with the exact
per-row validity tensor `packed_attention_mask` and recomputes the explicitly
named `model_kwargs["position_ids"]` tensor:

```python
model_kwargs["attention_mask"] = packed_attention_mask
model_kwargs["position_ids"] = _pad_position_ids(packed_attention_mask)
```

Input difference:

- upstream has one logical and physical increment;
- PAD has per-row logical increments but one maximum physical increment.

Output difference:

- `input_ids: LongTensor[B,new_S]` has the common physical width `new_S`;
- `model_kwargs["past_key_values"]` has physical width `new_S - 1` under the
  uncached-final-token convention;
- `model_kwargs["attention_mask"]: LongTensor[B,new_S]` marks each row's valid
  committed IDs;
- `model_kwargs["position_ids"]: LongTensor[B,new_S]` stores each row's logical
  RoPE positions.

Round-0 output:

```text
input_ids width       25
target cache width    24
logical additions     [5,5,3,2]
logical positions end [14,24,10,13]
```

SPLIT inherits these four concrete tensor updates unchanged.

### 12.3 BASS Algorithm 1 adaptive draft length

Source: `bass/pad_assisted_decoding.py:55-111` for the adaptive helper and
lines 698-733 for the candidate-strategy update.

Adaptive mode is opt-in on the target generation configuration:

```python
generation_config.bass_adaptive_draft_length = True
```

The assistant's Hugging Face schedule remains `"constant"`. This prevents the
unrelated upstream heuristic from updating the same candidate-generator
field. Fixed mode does not enter the new branch.

Immediately after creating the upstream `AssistedCandidateGenerator`, every
new batch initializes these two local variables:

```python
current_draft_length = 4
adaptive_state = 0
candidate_generator.num_assistant_tokens = current_draft_length
```

Both values live only inside one `_pad_assisted_decoding` call. They are not
written back to `assistant_model.generation_config`, so a new batch always
starts from `gamma=4, s=0`.

Before candidate generation, the current gamma is consumed by the existing
PAD draft-budget block:

```python
max_draft_tokens = min(current_draft_length, active_remaining.max())
```

The common requested gamma is a Python integer. `generated_counts: [B]`,
`remaining_tokens: [B]`, and `unfinished_sequences: [B]` remain the existing
per-request tensors. Output-limit clipping may make the final physical draft
shorter than gamma, but does not introduce per-request draft lengths.

After target verification and per-row EOS/limit clipping, the Algorithm 1
inputs are derived without counting correction or bonus progress:

```python
accepted_draft_counts = torch.minimum(raw_n_matches, accepted_lengths)
accepted_draft_counts = accepted_draft_counts.masked_fill(previous_finished, 0)
```

Input and output contracts:

| Value | Type/shape | Range or example |
|---|---|---|
| `current_draft_length` | Python `int` | `[1,8]`, initially 4 |
| `adaptive_state` | Python `int` | 0 or 1, initially 0 |
| `raw_n_matches` | `LongTensor[B]` | accepted draft prefix before EOS/limit clipping |
| `accepted_lengths` | `LongTensor[B]` | actual progress including correction or bonus |
| `accepted_draft_counts` | `LongTensor[B]` | `x_i`, accepted drafts only |
| `active_mask` | `BoolTensor[B]` | rows active at round start |
| `next_draft_length` | Python `int` | common next gamma in `[1,8]` |
| `next_state` | Python `int` | 0 after growth, otherwise 1 |

For example:

```text
raw_n_matches        [0,2,4,2]
accepted_lengths     [1,3,5,2]
accepted drafts x_i  [0,2,4,2]
```

The correction in row 0 and bonuses in the full-acceptance rows are excluded.
An accepted draft EOS is retained because `min(raw_n_matches,
accepted_lengths)` includes the verified EOS draft but excludes any token
after it.

The update is inserted at upstream section 5, where
`candidate_generator.update_candidate_strategy` already runs:

```python
if max(x_i for active rows) == current_draft_length:
    next_draft_length = min(current_draft_length + 2, 8)
    next_state = 0
else:
    decreased = current_draft_length - ceil(current_draft_length / 10) - adaptive_state
    next_draft_length = max(1, max_active_x_i, decreased)
    next_state = 1
```

Only `candidate_generator.num_assistant_tokens` for the next round is changed.
The committed `input_ids`, target/assistant cache tensors, attention masks,
position IDs, `generated_counts`, and `unfinished_sequences` from the current
round are untouched.

`PAD_FLOW_TRACE` emits an `adaptive_draft_update` record containing the round,
`current_draft_length` and `adaptive_state` before and after,
`raw_n_matches: [B]`, `accepted_lengths: [B]`,
`accepted_draft_counts: [B]`, active mask, maximum accepted draft count and
the increase/decrease branch. SPLIT needs no duplicate rule: its attention
wrapper delegates to the same PAD variables and update code.

---

## 13. Assistant-cache synchronization

### 13.1 Upstream

`AssistedCandidateGenerator` owns a cache separate from the target cache. In upstream batch-size-1 operation, its `_update_past_and_masks` crops a scalar cache length before the next assistant generation call.

### 13.2 PAD patch

Source: `bass/pad_assisted_decoding.py:198-243`.

The assistant's cache convention differs from the target's. After drafting, it normally contains the previous input plus all drafted tokens except the final draft token. PAD checks this expected geometry:

```python
assistant_cache.get_seq_length()
    == prior_length + candidate_length - 1
```

When reusable, it:

1. builds a source-validity mask from the old committed mask plus accepted cached drafts;
2. computes how many valid cached tokens each row needs for the next call;
3. keeps the earliest required valid tokens in chronological order;
4. packs every assistant K/V layer to `new_length - 2`;
5. installs the committed mask and logical position IDs.

If cache width, mask counts, or required prefix counts are inconsistent, it
drops only `candidate_generator.assistant_kwargs["past_key_values"]`. The next
assistant call performs a correct full prefill instead of reusing that cache.

Input:

- assistant cache after drafting;
- old committed mask;
- candidate length;
- accepted draft counts `[B]`;
- new committed mask.

Output:

- separately packed assistant cache or no assistant cache if reuse was rejected;
- assistant attention mask and position IDs aligned with committed IDs.

Round-0 evidence:

```text
target cache     [4,2,24,128], physical length 24
assistant cache  [4,2,23,64],  physical length 23
committed IDs    physical width 25
```

The different head dimensions and lengths demonstrate that these are separate model caches, not aliases.

Independent value validation in version 14 compared 3,188,736 valid assistant K/V scalar values against fresh per-request forwards:

```text
worst relative-L2 difference  0.0194606
worst cosine similarity       0.9998120
invalid packed-slot maximum   0.0
```

### 13.3 SPLIT

SPLIT uses the same synchronization logic. On the next assistant call, its attention backend removes the invalid physical KV columns before each row's SDPA operation.

---

## 14. Per-request stopping

### 14.1 Upstream

```python
unfinished_sequences &= ~stopping_criteria(input_ids, scores)
```

This is valid for one row because physical width equals generated length.

### 14.2 PAD patch

PAD increments actual committed counts:

```python
generated_counts = generated_counts + accepted_lengths
```

It marks a row finished if a committed valid token contains EOS:

```python
eos_in_valid = torch.isin(valid_tokens, eos_token_id) & accepted_valid
unfinished_sequences &= ~eos_in_valid.any(dim=-1)
```

It separately enforces each row's output limit:

```python
unfinished_sequences &= generated_counts < max_new_tokens
```

Only remaining non-length/non-EOS criteria are evaluated afterward.

Input:

- accepted valid tokens and validity mask;
- generated counts `[B]`;
- unfinished flags `[B]`.

Output:

- independently updated unfinished flags;
- batch loop ends only when all rows are finished.

After the diagnostic's second round:

```text
generated_counts      [8,8,8,6]
unfinished_sequences  [0,0,0,1]
```

The first three rows reached their own eight-token limits. Row 3 remained active with two valid-token slots left, even though physical tensor width had advanced by the faster rows.

SPLIT inherits this stopping block unchanged.

---

## 15. Output collection and return

The public return type remains the upstream return type: either a token tensor or a standard generation output object.

Internally, PAD/SPLIT keep a rectangular physical tensor. Consumers must distinguish:

- tokenizer-added initial left PAD;
- masked internal storage PAD;
- legitimate generated tokens;
- PAD after committed EOS.

The correctness harness extracts each row's original valid prompt, then takes committed generated tokens through EOS or the per-row generation limit.

For optional `scores`, logits, attentions, and hidden states, PAD uses the
maximum physical addition for tuple shape compatibility. These optional outputs
are less thoroughly validated than committed token IDs, target/assistant K/V
tensors, and their validity masks and should not be treated as a fully ragged
public representation.

## 16. Diagnostic-only patches

The following observers do not change normal generation when left as `None`:

- `PAD_ASSISTED_DECODING_TRACE`: correction/bonus acceptance evidence;
- `PAD_ASSISTANT_CACHE_TRACE`: assistant-cache value validation;
- `PAD_FLOW_TRACE`: stage-by-stage snapshots of named IDs, masks, positions,
  counters, and cache objects;
- `SPLIT_ATTENTION_TRACE`: per-layer SPLIT attention shapes and compact lengths.

The notebook's final focused diagnostic cell is sourced from:

```text
split_pad_flow_diagnostic_cell.py
```

It records upstream batch-size-1 forward I/O, the first two PAD and SPLIT rounds at batch size 4, and at most 16 layer-0 SPLIT attention events. Full logits and KV values are deliberately not printed.

## 17. What is shared and what differs

| Stage | Upstream | PAD | SPLIT |
|---|---|---|---|
| Candidate generator API | One request | Rectangular batch | Same as PAD |
| Draft length | Scalar | Fixed common window or Algorithm 1 common adaptive window, clipped by active budgets | Same as PAD |
| Target forward | One request | One rectangular batched forward | Same model call as PAD |
| QKV projection | Normal | Batched | Batched |
| Attention | One SDPA | One masked rectangular SDPA | One fused Triton kernel for supported short CUDA queries; full-mask SDPA per row on fallback; compact K/V and concurrent streams remain optional |
| Output projection/FFN | Normal | Batched | Batched |
| Acceptance/cache count | `n_matches: int` | `n_matches: LongTensor[B]` | Same named tensor as PAD |
| Commit length | Scalar | Independent per row | Same as PAD |
| Token storage | Contiguous | Packed rectangular | Same as PAD |
| Target KV storage | Contiguous | Packed rectangular with zero invalid slots | Same as PAD |
| Assistant KV | Scalar crop | Per-row-valid packed synchronization | Same as PAD |
| Position IDs | One contiguous range | Logical positions per row | Same as PAD |
| Stopping | Physical width/EOS | Per-row valid generated count/EOS | Same as PAD |

## 18. Current correctness and limitations

The document describes implemented mechanics, not a claim that every generated sequence matches target-only AR.

From the version-16 comparison panel:

| Batch size | BATCH exact AR | PAD exact AR | SPLIT exact AR |
|---:|---:|---:|---:|
| 1 | 0/1 | 0/1 | 0/1 |
| 4 | 2/4 | 1/4 | 1/4 |
| 8 | 2/8 | 1/8 | 3/8 |

At batch size 1, upstream, BATCH, PAD, and SPLIT all first differ from individual target-only AR at token 14 and agree with each other. That mismatch has quantitative evidence consistent with different BF16 execution shapes near a target-logit decision boundary.

At larger batch sizes, SPLIT sometimes matches AR when PAD does not and sometimes diverges at a different point. Those SPLIT-versus-PAD differences have not yet all been classified as numerical execution-shape effects versus implementation defects.

Known implementation limitations include:

- greedy decoding only;
- full-attention `DynamicCache` only;
- no custom CUDA kernel;
- full-width masked per-row attention by default, with optional K/V compaction;
- Python CUDA-stream launch loop;
- rectangular cache storage retained in SPLIT;
- no demonstrated performance gain yet;
- fallback assistant-cache reset is correct by construction but has less direct test coverage than the reuse path;
- optional score/attention/hidden-state output semantics are not fully ragged.

Adaptive Algorithm 1 is implemented and has a controlled PAD/SPLIT test, but
the required development gamma sweep and final adaptive performance experiment
still need GPU results. The notebook exposes three separate selectors:

- `adaptive_draft_length` for Algorithm 1 transitions, explicit
  rejection/full-acceptance accounting, reset, PAD tracing and SPLIT
  changing-gamma correctness;
- `adaptive_fixed_regression` for flag-absent versus explicit-false fixed
  gamma outputs;
- `adaptive_bs8_benchmark` for the required PAD BS8 development sweep and
  frozen test comparison. Its trace is collected outside measured regions.

## 19. Core invariants

The implementation relies on these invariants:

1. The target chooses every committed token.
2. `accepted_lengths[i]` counts valid commits, never physical PAD slots.
3. The final committed correction/bonus token remains uncached until the next target forward.
4. `target_cache_width == physical_input_width - 1` after each round.
5. Packed token, mask, key, and value chronology agree.
6. Invalid cached K/V slots are zero and masked.
7. Position IDs count logical valid history, not physical slots.
8. Target and assistant caches are distinct and independently synchronized.
9. A request stops only at committed EOS, its own generated-token limit, or another explicitly retained stopping criterion.
10. SPLIT changes only attention computation; QKV projections, output
    projections, FFNs, acceptance, `input_ids`, `model_kwargs`, cache packing,
    counters, and stopping variables remain batched PAD behavior.
11. Adaptive mode uses one common gamma for all active rows and resets gamma and `s` for every new batch.
12. Algorithm 1 consumes accepted draft counts only; correction and bonus tokens never contribute to `x_i`.
