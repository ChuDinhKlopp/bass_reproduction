import copy

import torch
import torch.nn.functional as F

import bass.split_assisted_decoding as causal_split_module
from bass.integration import same_tokenizer_validation


CAUSAL_ORACLE_PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe latency and throughput.",
    "Continue: When the laboratory door opened, the robot",
]
CAUSAL_ORACLE_MAX_NEW_TOKENS = 12
CAUSAL_ORACLE_MAX_QUERY = 5  # gamma + correction/bonus token
causal_records = []


def _causal_allowed(mask):
    if mask.dtype == torch.bool:
        return mask
    threshold = torch.finfo(mask.dtype).min / 2
    return torch.isfinite(mask) & (mask > threshold)


def _logical_query_validity(allowed_counts, visible_counts):
    """Return the valid trailing query suffix for every ragged batch row.

    HF may materialize a common physical Q for the batch even when a row has
    fewer logical queries. Fully masked padding queries can then be unmasked by
    SDPA's unattended-row workaround, so they may appear to see every key.
    Valid lower-right causal queries form the trailing suffix whose final query
    sees every valid key and whose preceding counts increase by exactly one.
    """

    query_valid = torch.zeros_like(allowed_counts, dtype=torch.bool)
    query_valid[:, -1] = allowed_counts[:, -1] == visible_counts
    for position in range(allowed_counts.shape[1] - 2, -1, -1):
        query_valid[:, position] = query_valid[:, position + 1] & (
            allowed_counts[:, position] + 1 == allowed_counts[:, position + 1]
        )
    if not query_valid[:, -1].all():
        raise AssertionError(
            "Final physical query must attend through each row's final valid key; "
            f"actual={allowed_counts[:, -1].tolist()} visible={visible_counts.tolist()}"
        )
    return query_valid


@torch.inference_mode()
def _explicit_attention_reference(query, key, value, mask):
    """Float64 per-request attention using exactly the visible logical K/V."""

    allowed = _causal_allowed(mask)
    groups = query.shape[1] // key.shape[1]
    rows = []
    for row in range(query.shape[0]):
        visible = allowed[row].any(dim=-2).squeeze(0)
        row_query = query[row : row + 1].double()
        row_key = key[row : row + 1, :, visible, :].double()
        row_value = value[row : row + 1, :, visible, :].double()
        row_mask = allowed[row : row + 1, :, :, visible]
        if groups > 1:
            row_key = row_key.repeat_interleave(groups, dim=1)
            row_value = row_value.repeat_interleave(groups, dim=1)
        scores = torch.matmul(row_query, row_key.transpose(-1, -2)) * (query.shape[-1] ** -0.5)
        scores = scores.masked_fill(~row_mask, -torch.inf)
        output = torch.matmul(torch.softmax(scores, dim=-1), row_value)
        rows.append(output.transpose(1, 2).float())
    return torch.cat(rows, dim=0)


@torch.inference_mode()
def _validate_causal_event(event):
    if event["layer_idx"] != 0:
        return

    query = event["query"]
    key = event["key"]
    value = event["value"]
    mask = event["attention_mask"]
    output = event["output"]
    query_length = int(query.shape[-2])

    # Initial padded prefills contain invalid query rows and are not the
    # cached drafting/verification offset cases targeted by this oracle.
    if mask is None or query_length > CAUSAL_ORACLE_MAX_QUERY:
        return

    role = "target" if event["hidden_size"] == model.config.hidden_size else "assistant"
    allowed = _causal_allowed(mask)
    allowed_counts = allowed.sum(dim=-1).squeeze(1)  # [B, Q]
    visible_counts = allowed.any(dim=-2).sum(dim=-1).squeeze(1)  # [B]
    query_valid = _logical_query_validity(allowed_counts, visible_counts)
    logical_query_lengths = query_valid.sum(dim=-1)

    # Lower-right causal alignment is per request. Physical Q can exceed a
    # row's logical Q because PAD/SPLIT retain a rectangular batch. Validate
    # only the valid trailing suffix; padded query outputs are never consumed.
    expected_counts_by_row = []
    for row in range(query.shape[0]):
        valid_positions = query_valid[row].nonzero().flatten()
        logical_query_length = int(valid_positions.numel())
        expected_counts = (
            visible_counts[row]
            - logical_query_length
            + torch.arange(1, logical_query_length + 1, device=query.device)
        )
        actual_counts = allowed_counts[row, valid_positions]
        assert torch.equal(actual_counts, expected_counts), (
            f"{role} physical_Q={query_length} row={row} logical_Q={logical_query_length}: "
            f"causal offset mismatch; actual={actual_counts.tolist()} "
            f"expected={expected_counts.tolist()}"
        )
        expected_counts_by_row.append(expected_counts.detach().cpu().tolist())

    explicit = _explicit_attention_reference(query, key, value, mask)

    # PAD-equivalent rectangular SDPA on the same Q/K/V and mask.
    groups = query.shape[1] // key.shape[1]
    pad_key = key.repeat_interleave(groups, dim=1) if groups > 1 else key
    pad_value = value.repeat_interleave(groups, dim=1) if groups > 1 else value
    pad_output = F.scaled_dot_product_attention(
        query,
        pad_key,
        pad_value,
        attn_mask=mask,
        dropout_p=0.0,
        scale=query.shape[-1] ** -0.5,
        is_causal=False,
    ).transpose(1, 2).contiguous()

    # Invalid physical query rows are storage padding. Excluding them prevents
    # SDPA's arbitrary unattended-row output from affecting the value oracle.
    split_float = output.float()[query_valid]
    explicit_float = explicit.float()[query_valid]
    pad_float = pad_output.float()[query_valid]
    relative_l2_split = float(
        (split_float - explicit_float).norm().div(explicit_float.norm().clamp_min(1e-12)).item()
    )
    relative_l2_pad = float(
        (pad_float - explicit_float).norm().div(explicit_float.norm().clamp_min(1e-12)).item()
    )
    split_pad_relative_l2 = float(
        (split_float - pad_float).norm().div(pad_float.norm().clamp_min(1e-12)).item()
    )
    assert relative_l2_split <= 0.02
    assert relative_l2_pad <= 0.02
    assert split_pad_relative_l2 <= 0.02

    record = {
        "role": role,
        "query_length": query_length,
        "logical_query_lengths": logical_query_lengths.detach().cpu().tolist(),
        "valid_query_positions": query_valid.detach().cpu().tolist(),
        "physical_key_length": int(key.shape[-2]),
        "valid_key_lengths": visible_counts.detach().cpu().tolist(),
        "allowed_key_counts": allowed_counts.detach().cpu().tolist(),
        "expected_valid_key_counts": expected_counts_by_row,
        "split_vs_reference_relative_l2": relative_l2_split,
        "pad_vs_reference_relative_l2": relative_l2_pad,
        "split_vs_pad_relative_l2": split_pad_relative_l2,
        "execution": event["execution"],
    }
    causal_records.append(record)
    print("CAUSAL ORACLE EVENT:", record)


causal_config = copy.deepcopy(target_cfg)
causal_config.max_new_tokens = CAUSAL_ORACLE_MAX_NEW_TOKENS
causal_config.do_sample = False
causal_config.num_assistant_tokens = 4
causal_inputs = tokenizer(CAUSAL_ORACLE_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)

old_causal_trace = causal_split_module.SPLIT_ATTENTION_TRACE
causal_split_module.SPLIT_ATTENTION_TRACE = _validate_causal_event
try:
    torch.manual_seed(SEED)
    with patched_decoder(_split_assisted_decoding), same_tokenizer_validation(
        model, assistant_model, tokenizer, assistant_tokenizer,
        encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
    ):
        causal_output = model.generate(
            **causal_inputs,
            generation_config=causal_config,
            assistant_model=assistant_model,
        )
finally:
    causal_split_module.SPLIT_ATTENTION_TRACE = old_causal_trace

assert causal_records, "No cached attention events were checked"
assert any(record["role"] == "assistant" and record["query_length"] == 1 for record in causal_records), (
    "No single-query assistant drafting event was checked"
)
assert any(record["role"] == "target" and record["query_length"] > 1 for record in causal_records), (
    "No multi-query target verification event was checked"
)
assert any(len(set(record["valid_key_lengths"])) > 1 for record in causal_records), (
    "Oracle did not exercise unequal per-request KV lengths"
)
print("EXPLICIT CAUSAL-OFFSET ORACLE: PASS")
print("validated cached attention events:", len(causal_records))
