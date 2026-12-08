"""Independent-advancement BASS-PAD decoding on Hugging Face generation.

Only the changed assisted-decoding control flow and its token/cache packing
helpers live here; all unchanged generation infrastructure comes from the
pinned Transformers package.
"""

import copy
import math
import time
from typing import Optional

import torch
from transformers.cache_utils import Cache, StaticCache
from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
    MTPCandidateGenerator,
    _prepare_attention_mask,
    _prepare_position_ids,
    _prepare_token_type_ids,
)
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria, StoppingCriteriaList
from transformers.generation.utils import (
    ALL_CACHE_NAMES,
    GenerateDecoderOnlyOutput,
    GenerateEncoderDecoderOutput,
    _split_model_outputs,
)

# Typing shortcut matching Transformers generation outputs.
GenerateNonBeamOutput = GenerateDecoderOnlyOutput | GenerateEncoderDecoderOutput

# Optional, test-only observers. Normal generation pays no tensor-copy cost.
PAD_ASSISTED_DECODING_TRACE = None
PAD_ASSISTANT_CACHE_TRACE = None
PAD_FLOW_TRACE = None
PAD_PROFILE_RANGES = False
PAD_ACCEPTANCE_ITEM_OBSERVER = None
# Opt-in ablation: keep invalid target K/V values after gathering. The mask
# must exclude these slots in every subsequent target attention call.
PAD_SKIP_TARGET_CACHE_ZEROING = False
# Keep rejected target K/V in physical slots and mask them during subsequent
# target forwards. Assistant IDs and cache stay left-packed. SPLIT shares this
# decoder and therefore uses the same default target-cache layout.
PAD_KEEP_TARGET_CACHE_HOLES = True

BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH = 4
BASS_ADAPTIVE_DRAFT_INCREASE = 2
BASS_ADAPTIVE_DECREASE_PARAMETER = 10
BASS_ADAPTIVE_MIN_DRAFT_LENGTH = 1
BASS_ADAPTIVE_MAX_DRAFT_LENGTH = 8


def _pad_speculative_sampling(candidate_input_ids, candidate_logits, candidate_length, new_logits):
    """Apply upstream rejection sampling independently to each PAD request.

    The two Qwen models can have different padded embedding widths despite
    sharing token IDs. Missing assistant vocabulary entries have zero mass.
    """
    batch_size = new_logits.shape[0]
    p = new_logits.softmax(dim=-1)
    selected = torch.zeros((batch_size, candidate_length + 1), dtype=torch.long, device=new_logits.device)
    if candidate_length == 0 or candidate_logits is None:
        selected[:, 0] = torch.multinomial(p[:, 0, :], 1).squeeze(1)
        return selected, torch.zeros(batch_size, dtype=torch.long, device=new_logits.device)

    q = candidate_logits.float().softmax(dim=-1)
    common_width = max(p.shape[-1], q.shape[-1])
    if p.shape[-1] < common_width:
        p = torch.nn.functional.pad(p, (0, common_width - p.shape[-1]))
    if q.shape[-1] < common_width:
        q = torch.nn.functional.pad(q, (0, common_width - q.shape[-1]))
    drafts = candidate_input_ids[:, -candidate_length:]
    q_draft = q[:, :candidate_length].gather(-1, drafts.unsqueeze(-1)).squeeze(-1)
    p_draft = p[:, :candidate_length].gather(-1, drafts.unsqueeze(-1)).squeeze(-1)
    accepted = torch.rand_like(q_draft) * q_draft <= p_draft
    n_matches = ((~accepted).cumsum(dim=-1) == 0).sum(dim=-1)

    row = torch.arange(batch_size, device=new_logits.device)
    target_next = p[row, n_matches]
    assistant_next = q[row, n_matches.clamp(max=candidate_length - 1)]
    residual = (target_next - assistant_next).clamp_min(0)
    residual_sum = residual.sum(dim=-1, keepdim=True)
    correction = torch.where(
        (n_matches < candidate_length)[:, None] & (residual_sum > 0),
        residual / residual_sum.clamp_min(torch.finfo(residual.dtype).tiny),
        target_next,
    )
    next_token = torch.multinomial(correction, 1).squeeze(1)
    selected[:, :candidate_length] = drafts
    selected.scatter_(1, n_matches[:, None], next_token[:, None])
    return selected, n_matches


def _pad_profile_start(name: str):
    """Open a trace-only ``record_function`` range without changing hot-path nesting."""
    if not PAD_PROFILE_RANGES:
        return None
    profile_range = torch.profiler.record_function(name)
    profile_range.__enter__()
    return profile_range


def _pad_profile_end(profile_range) -> None:
    if profile_range is not None:
        profile_range.__exit__(None, None, None)


# BASS PAD FIX helpers. The main decoding loop below retains the upstream section order.


def _pad_position_ids(attention_mask: torch.Tensor) -> torch.LongTensor:
    """Logical (non-pad) token positions, independent of physical KV slots."""
    valid = attention_mask.to(torch.bool)
    return (valid.long().cumsum(dim=-1) - 1).masked_fill(~valid, 0)


def _bass_update_draft_length(
    draft_length: int,
    state: int,
    accepted_draft_counts: torch.LongTensor,
    active_mask: torch.BoolTensor,
) -> tuple[int, int]:
    """Apply BASS Algorithm 1 to one common active-batch draft length."""

    if accepted_draft_counts.ndim != 1:
        raise ValueError("accepted_draft_counts must have shape [B]")
    if active_mask.shape != accepted_draft_counts.shape:
        raise ValueError("active_mask must have the same shape as accepted_draft_counts")
    if state not in (0, 1):
        raise ValueError("BASS adaptive state must be 0 or 1")
    if not BASS_ADAPTIVE_MIN_DRAFT_LENGTH <= draft_length <= BASS_ADAPTIVE_MAX_DRAFT_LENGTH:
        raise ValueError("draft_length is outside the assignment range [1, 8]")

    active_counts = accepted_draft_counts[active_mask]
    if active_counts.numel() == 0:
        raise ValueError("BASS adaptive update requires at least one active request")
    maximum_accepted = int(active_counts.max().item())
    if maximum_accepted < 0 or maximum_accepted > draft_length:
        raise ValueError(
            f"accepted draft count {maximum_accepted} is outside [0, {draft_length}]"
        )

    if maximum_accepted == draft_length:
        return (
            min(
                draft_length + BASS_ADAPTIVE_DRAFT_INCREASE,
                BASS_ADAPTIVE_MAX_DRAFT_LENGTH,
            ),
            0,
        )

    decreased = (
        draft_length
        - math.ceil(draft_length / BASS_ADAPTIVE_DECREASE_PARAMETER)
        - state
    )
    return max(BASS_ADAPTIVE_MIN_DRAFT_LENGTH, maximum_accepted, decreased), 1


def _bass_accepted_draft_counts(
    raw_n_matches: torch.LongTensor,
    accepted_lengths: torch.LongTensor,
    previous_finished: torch.BoolTensor,
) -> torch.LongTensor:
    """Return Algorithm 1 x_i, excluding correction and bonus progress."""

    if raw_n_matches.ndim != 1:
        raise ValueError("raw_n_matches must have shape [B]")
    if accepted_lengths.shape != raw_n_matches.shape:
        raise ValueError("accepted_lengths must have the same shape as raw_n_matches")
    if previous_finished.shape != raw_n_matches.shape:
        raise ValueError("previous_finished must have the same shape as raw_n_matches")
    return torch.minimum(raw_n_matches, accepted_lengths).masked_fill(previous_finished, 0)


def _pad_pack_ids(input_ids: torch.LongTensor, valid_mask: torch.Tensor, pad_token_id: int):
    """Stable left-pack of a rectangular batch of token IDs and its validity mask."""
    order = valid_mask.long().argsort(dim=-1, stable=True)
    packed_valid = valid_mask.gather(1, order)
    packed_ids = input_ids.gather(1, order).masked_fill(~packed_valid, pad_token_id)
    return packed_ids, packed_valid


def _pad_assistant_seed_ids(
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor,
    finished_mask: torch.BoolTensor,
    pad_token_id: int,
    vocab_size: int,
) -> torch.LongTensor:
    """Hide masked right-edge PAD placeholders from HF's padding heuristic.

    PAD/SPLIT retain finished rows in the rectangular physical batch. Their
    final uncached slot is masked and contains ``pad_token_id``. Replace that
    ignored ID only in the temporary input passed to assistant generation. The
    committed IDs, real mask, and both caches remain unchanged.
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("assistant seed IDs and attention mask must have shape [B, T]")
    if finished_mask.shape != input_ids.shape[:1]:
        raise ValueError("finished_mask must have shape [B]")
    trailing_masked = finished_mask & ~attention_mask[:, -1].bool()
    if not trailing_masked.any():
        return input_ids
    if vocab_size < 2:
        raise ValueError("assistant vocabulary must contain a non-PAD placeholder token")
    placeholder_id = 0 if pad_token_id != 0 else 1
    assistant_input_ids = input_ids.clone()
    assistant_input_ids[trailing_masked, -1] = placeholder_id
    return assistant_input_ids


def _pad_assistant_seed_attention_mask(
    attention_mask: torch.Tensor,
    finished_mask: torch.BoolTensor,
) -> torch.Tensor:
    """Temporarily expose finished rows' ignored dummy tail to HF `generate()`.

    Transformers 5.20 diagnoses right padding from the final attention-mask
    column. A finished PAD/SPLIT row deliberately has a masked dummy tail while
    other requests continue. Candidate tokens from that row are never committed,
    and `_pad_sync_assistant_cache()` later repacks the assistant cache using the
    real committed mask, excluding this temporary dummy state.
    """

    if attention_mask.ndim != 2:
        raise ValueError("assistant attention mask must have shape [B, T]")
    if finished_mask.shape != attention_mask.shape[:1]:
        raise ValueError("finished_mask must have shape [B]")
    trailing_finished = finished_mask & ~attention_mask[:, -1].bool()
    if not trailing_finished.any():
        return attention_mask
    temporary_mask = attention_mask.clone()
    temporary_mask[trailing_finished, -1] = 1
    return temporary_mask


def _pad_pack_dynamic_cache(
    cache: Cache,
    valid_mask: torch.Tensor,
    output_length: int | None = None,
    *,
    zero_invalid: bool = True,
):
    """Stable left-pack DynamicCache K/V on T=-2; optionally zero invalid slots.

    `valid_mask` describes the *current physical layout*. No RoPE is recomputed:
    the cached keys retain their original logical position encodings.
    """
    if not hasattr(cache, "layers") or not cache.layers:
        raise ValueError("PAD FIX requires a layer-based DynamicCache")
    if valid_mask.ndim != 2:
        raise ValueError("cache validity mask must have shape [B, T]")
    batch, source_length = valid_mask.shape
    if output_length is None:
        output_length = source_length
    if output_length < 0:
        raise ValueError("output_length must be nonnegative")
    order = valid_mask.long().argsort(dim=-1, stable=True)
    packed_valid = valid_mask.gather(1, order)
    for layer in cache.layers:
        if getattr(layer, "is_sliding", False) or not getattr(layer, "is_croppable", True):
            raise NotImplementedError("PAD FIX currently supports full-attention DynamicLayer only")
        if not getattr(layer, "is_initialized", False):
            raise ValueError("PAD FIX expects initialized DynamicLayer K/V")
        for name in ("keys", "values"):
            states = getattr(layer, name)
            if states.ndim != 4 or states.shape[0] != batch or states.shape[-2] != source_length:
                raise ValueError(f"{name} has shape {states.shape}, mask has shape {valid_mask.shape}")
            gather_index = order[:, None, :, None].expand(-1, states.shape[1], -1, states.shape[-1])
            packed = states.gather(-2, gather_index)
            if output_length < source_length:
                packed = packed[:, :, -output_length:, :] if output_length else packed[:, :, :0, :]
            elif output_length > source_length:
                extra = packed.new_zeros((batch, states.shape[1], output_length - source_length, states.shape[-1]))
                packed = torch.cat((extra, packed), dim=-2)
            setattr(layer, name, packed)
    if output_length < source_length:
        packed_valid = packed_valid[:, -output_length:] if output_length else packed_valid[:, :0]
    elif output_length > source_length:
        packed_valid = torch.cat((packed_valid.new_zeros((batch, output_length - source_length)), packed_valid), dim=-1)
    if zero_invalid:
        for layer in cache.layers:
            layer.keys = layer.keys.masked_fill(~packed_valid[:, None, :, None], 0)
            layer.values = layer.values.masked_fill(~packed_valid[:, None, :, None], 0)
    return packed_valid


def _pad_sync_assistant_cache(candidate_generator, old_mask: torch.Tensor,
                              candidate_length: int, n_matches: torch.Tensor,
                              committed_mask: torch.Tensor):
    """Align assistant cache with committed prefix for the next `generate()`.

    The assistant caches all of the old input plus every drafted token except
    its last one. Keep each row's earliest already-computed valid K/V so that
    it corresponds to committed_ids[:, :new_length-2]. Any unexpected cache
    geometry triggers a safe full assistant prefill next iteration.
    """
    kwargs = candidate_generator.assistant_kwargs
    assistant_device = candidate_generator.assistant_model.device
    prior_length = old_mask.shape[-1]
    new_length = committed_mask.shape[-1]
    prefix_length = max(new_length - 2, 0)
    assistant_cache = kwargs.get("past_key_values")
    can_reuse = (
        assistant_cache is not None
        and prefix_length > 0
        and hasattr(assistant_cache, "layers")
        and assistant_cache.get_seq_length() == prior_length + max(candidate_length - 1, 0)
    )
    if can_reuse:
        cached_drafts = max(candidate_length - 1, 0)
        draft_valid = torch.arange(cached_drafts, device=old_mask.device)[None, :] < n_matches[:, None]
        source_mask = torch.cat((old_mask.bool(), draft_valid), dim=-1)
        required_counts = committed_mask[:, :prefix_length].sum(dim=-1)
        # We need the *first* `required_counts` valid source tokens for each row.
        kept_mask = source_mask & (source_mask.long().cumsum(dim=-1) <= required_counts[:, None])
        if not torch.equal(kept_mask.sum(dim=-1), required_counts):
            can_reuse = False
        else:
            try:
                _pad_pack_dynamic_cache(
                    assistant_cache,
                    kept_mask.to(candidate_generator.assistant_model.device),
                    output_length=prefix_length,
                )
            except (ValueError, NotImplementedError):
                can_reuse = False
    if not can_reuse:
        kwargs.pop("past_key_values", None)  # correct but slower: full assistant prefill
    kwargs["attention_mask"] = committed_mask.to(device=assistant_device)
    kwargs["position_ids"] = _pad_position_ids(committed_mask).to(device=assistant_device)
    # CandidateGenerator._update_past_and_masks() can now reuse the packed cache
    # with target_cache_size = new_length - 2, or prefill when it was reset.


def _pad_assisted_decoding(
        self: "GenerativePreTrainedModel",
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool = False,
        streamer: Optional["BaseStreamer"] = None,
        inputs_tensor: torch.Tensor | None = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        assistant_tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        bass_fixed_width: bool = False,
        **model_kwargs,
) -> GenerateNonBeamOutput | torch.LongTensor:
    
    """Hugging Face assisted-decoding flow with per-sequence PAD acceptance.

    Preserves draft -> verify -> accept -> crop -> update. Full-attention,
    decoder-only DynamicCache and same-tokenizer assistance only.
    """

    # The cache must be dynamic for assisted generation, and the check must happen AFTER preparing cache
    if not model_kwargs["use_cache"]:
        raise ValueError("assisted generate requires `use_cache=True`")
    if (
        generation_config.cache_implementation in ["static", "hybrid", "sliding_window"]
        or type(model_kwargs.get("past_key_values")) is StaticCache
    ):
        raise ValueError("assisted generate is not supported with Static cache classes`")
    
    # BASS PAD FIX: first implementation targets decoder-only, full-attention,
    # same-tokenizer assisted generation with a DynamicCache.
    if self.config.is_encoder_decoder:
        raise NotImplementedError("PAD FIX currently supports decoder-only models")
    if generation_config.assistant_ensemble_weight is not None:
        raise NotImplementedError("PAD FIX does not yet implement assistant ensembling")
    if streamer is not None and input_ids.shape[0] != 1:
        raise NotImplementedError("Batch streaming is not supported by PAD FIX")
    if generation_config.pad_token_id is None:
        raise ValueError("PAD FIX requires a pad_token_id")
    pad_token_id = int(generation_config.pad_token_id)
    if model_kwargs.get("attention_mask") is None:
        model_kwargs["attention_mask"] = torch.ones_like(input_ids, dtype=torch.long)
    if model_kwargs["attention_mask"].shape != input_ids.shape:
        raise ValueError("Expected 2D attention_mask aligned with input_ids")
    committed_attention_mask = model_kwargs["attention_mask"]
    if model_kwargs.get("position_ids") is None:
        model_kwargs["position_ids"] = _pad_position_ids(model_kwargs["attention_mask"])
    if model_kwargs.get("token_type_ids") is not None:
        raise NotImplementedError("PAD FIX token_type_ids repacking is not implemented")
    if model_kwargs.get("cache_position") is not None:
        raise NotImplementedError("PAD FIX expects DynamicCache to infer physical cache_position")
    if model_kwargs.get("inputs_embeds") is not None:
        raise NotImplementedError("PAD FIX currently requires input_ids instead of inputs_embeds")

    # Same tensor the stopping criteria are built from
    eos_token_id = getattr(generation_config, "_eos_token_tensor", None)
    
    # Make sure we can record past on the cache
    cache = model_kwargs.get("past_key_values")
    if cache is None:
        raise RuntimeError("assisted decoding requires a cache")
    cache.activate_past_recording()
    
    # Get the candidate generator, given the parameterization
    candidate_generator = self._get_candidate_generator(
        generation_config=generation_config,
        input_ids=input_ids,
        inputs_tensor=inputs_tensor,
        assistant_model=assistant_model,
        logits_processor=logits_processor,
        target_tokenizer=tokenizer,
        assistant_tokenizer=assistant_tokenizer,
        model_kwargs=model_kwargs,
    )
    if type(candidate_generator) is not AssistedCandidateGenerator:
        raise NotImplementedError("PAD FIX currently requires AssistedCandidateGenerator (same tokenizer)")
    if candidate_generator.assistant_generation_config.num_assistant_tokens_schedule != "constant":
        raise ValueError("Set assistant_model.generation_config.num_assistant_tokens_schedule = 'constant'")
    if candidate_generator.assistant_generation_config.assistant_confidence_threshold != 0:
        raise ValueError("Set assistant_model.generation_config.assistant_confidence_threshold = 0.0")
    adaptive_draft_length = bool(
        getattr(generation_config, "bass_adaptive_draft_length", False)
    )
    if adaptive_draft_length:
        current_draft_length = BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH
        adaptive_state = 0
        candidate_generator.num_assistant_tokens = current_draft_length
    else:
        current_draft_length = int(candidate_generator.num_assistant_tokens)
        adaptive_state = 0
    # init values
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    
    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None
    
    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )
    
    # BASS PAD FIX: batch remains rectangular; every row has its own
    # acceptance length, while each KV layer maintains a common physical T.
    batch_size, cur_len = input_ids.shape[:2]
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    if generation_config.max_new_tokens is None:
        raise NotImplementedError("PAD FIX currently requires max_new_tokens for per-request length accounting")
    max_new_tokens = int(generation_config.max_new_tokens)
    generated_counts = torch.zeros(batch_size, dtype=torch.long, device=input_ids.device)
    # PAD handles EOS and output length against each row's valid committed
    # tokens. The stock criteria inspect rectangular physical width instead.
    remaining_stopping_criteria = StoppingCriteriaList(
        criterion
        for criterion in stopping_criteria
        if not isinstance(criterion, (MaxLengthCriteria, EosTokenCriteria))
    )
    this_peer_finished = False
    is_first_iteration = True
    outputs = None
    n_matches = torch.zeros(batch_size, device=input_ids.device, dtype=torch.long)

    flow_trace = PAD_FLOW_TRACE
    if flow_trace is not None:
        flow_trace(
            {
                "stage": "init",
                "round": -1,
                "input_ids": input_ids.detach(),
                "attention_mask": model_kwargs["attention_mask"].detach(),
                "position_ids": model_kwargs.get("position_ids"),
                "target_cache": model_kwargs.get("past_key_values"),
                "max_new_tokens": max_new_tokens,
                "adaptive_draft_length": adaptive_draft_length,
                "draft_length": current_draft_length,
                "adaptive_state": adaptive_state,
            }
        )

    iter = 0
    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        round_profile = _pad_profile_start(
            "bass.speculative_round.first" if iter == 0 else "bass.speculative_round.later"
        )
        cur_len = input_ids.shape[1]
        # Snapshot the committed state before generating and verifying candidates.
        old_attention_dtype = model_kwargs["attention_mask"].dtype
        old_target_attention_mask = model_kwargs["attention_mask"].to(torch.bool)
        old_attention_mask = committed_attention_mask.to(torch.bool)
        if old_attention_mask.shape != old_target_attention_mask.shape:
            raise RuntimeError("PAD target mask and committed IDs have different physical widths")
        previous_finished = unfinished_sequences == 0

        # AssistedCandidateGenerator normally derives its draft allowance from
        # physical input width and the target's scalar max_length. PAD instead
        # drafts for the largest remaining per-request budget in the active batch.
        phase_profile = _pad_profile_start("bass.round.draft_budget")
        remaining_tokens = (max_new_tokens - generated_counts).clamp(min=0)
        active_remaining = remaining_tokens[unfinished_sequences.bool()]
        max_draft_tokens = min(
            int(candidate_generator.num_assistant_tokens),
            int(active_remaining.max().item()) if active_remaining.numel() else 0,
        )
        if max_draft_tokens == 0:
            _pad_profile_end(phase_profile)
            _pad_profile_end(round_profile)
            break
        candidate_generator.main_model_max_length = cur_len + max_draft_tokens + 1
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "round_start",
                    "round": iter,
                    "input_ids": input_ids.detach(),
                    "attention_mask": old_attention_mask.detach(),
                    "target_attention_mask": old_target_attention_mask.detach(),
                    "position_ids": model_kwargs.get("position_ids"),
                    "generated_counts": generated_counts.detach(),
                    "unfinished_sequences": unfinished_sequences.detach(),
                    "remaining_tokens": remaining_tokens.detach(),
                    "max_draft_tokens": max_draft_tokens,
                    "draft_length": current_draft_length,
                    "adaptive_state": adaptive_state,
                    "target_cache": model_kwargs.get("past_key_values"),
                }
            )
        
        #  1. Fetch candidate sequences from a `CandidateGenerator` and move to the correct device
        # Finished rows remain physically present while active rows continue.
        # Their ignored dummy tail is temporarily made non-PAD and visible only
        # inside assistant `generate()`. The real committed mask is restored
        # immediately afterward and drives assistant-cache synchronization.
        phase_profile = _pad_profile_start("bass.round.assistant_drafting")
        assistant_seed_input_ids = _pad_assistant_seed_ids(
            input_ids,
            old_attention_mask,
            previous_finished,
            pad_token_id,
            int(candidate_generator.assistant_model.config.vocab_size),
        )
        assistant_kwargs = candidate_generator.assistant_kwargs
        real_assistant_mask = assistant_kwargs.get("attention_mask")
        if real_assistant_mask is None or real_assistant_mask.shape != input_ids.shape:
            raise RuntimeError("Assistant attention mask is not aligned with committed input IDs")
        assistant_seed_attention_mask = _pad_assistant_seed_attention_mask(
            real_assistant_mask,
            previous_finished.to(real_assistant_mask.device),
        )
        assistant_kwargs["attention_mask"] = assistant_seed_attention_mask
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "assistant_seed_input",
                    "round": iter,
                    "input_ids": assistant_seed_input_ids.detach(),
                    "committed_attention_mask": real_assistant_mask.detach(),
                    "assistant_seed_attention_mask": assistant_seed_attention_mask.detach(),
                    "previous_finished": previous_finished.detach(),
                }
            )
        try:
            if candidate_generator.requires_model_outputs:
                candidate_input_ids, candidate_logits = candidate_generator.get_candidates(
                    assistant_seed_input_ids,
                    model_kwargs=model_kwargs,
                    model_outputs=outputs,
                    is_first_iteration=is_first_iteration,
                    n_last_matches=n_matches,
                )
            else:
                candidate_input_ids, candidate_logits = candidate_generator.get_candidates(
                    assistant_seed_input_ids
                )
        finally:
            candidate_generator.assistant_kwargs["attention_mask"] = real_assistant_mask
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "assistant_seed_restore",
                    "round": iter,
                    "assistant_attention_mask": candidate_generator.assistant_kwargs[
                        "attention_mask"
                    ].detach(),
                    "committed_attention_mask": real_assistant_mask.detach(),
                    "previous_finished": previous_finished.detach(),
                }
            )
        candidate_input_ids = candidate_input_ids.to(self.device)
        if candidate_logits is not None:
            candidate_logits = candidate_logits.to(self.device)
    
        candidate_length = candidate_input_ids.shape[1] - input_ids.shape[1]
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "candidate_output",
                    "round": iter,
                    "candidate_input_ids": candidate_input_ids.detach(),
                    "candidate_logits_shape": None if candidate_logits is None else tuple(candidate_logits.shape),
                    "candidate_length": candidate_length,
                    "assistant_cache": candidate_generator.assistant_kwargs.get("past_key_values"),
                    "assistant_attention_mask": candidate_generator.assistant_kwargs.get("attention_mask"),
                    "assistant_position_ids": candidate_generator.assistant_kwargs.get("position_ids"),
                }
            )
        
    
        # 2. Use the original model to obtain the next token logits given the candidate sequence. We obtain
        # `candidate_length + 1` relevant logits from this process: in the event that all candidates are correct,
        # we use this forward pass to also pick the subsequent logits in the original model.
    
        # 2.1. Prepare the model inputs
        phase_profile = _pad_profile_start("bass.round.target_input_prep")
        candidate_kwargs = copy.copy(model_kwargs)
        candidate_kwargs = _prepare_attention_mask(
            candidate_kwargs, candidate_input_ids.shape[1], self.config.is_encoder_decoder
        )
        candidate_kwargs = _prepare_token_type_ids(candidate_kwargs, candidate_input_ids.shape[1])
        if (position_ids := candidate_kwargs.get("position_ids")) is not None and candidate_length > 0:
            new_length = candidate_length + position_ids.shape[-1]
            candidate_kwargs = _prepare_position_ids(candidate_kwargs, new_length, self.config.is_encoder_decoder)
    
        next_sequence_length = candidate_length + 1 if not is_first_iteration else None
        model_inputs = self.prepare_inputs_for_generation(
            candidate_input_ids,
            next_sequence_length=next_sequence_length,
            is_first_iteration=is_first_iteration,
            **candidate_kwargs,
        )
    
        if "logits_to_keep" in model_inputs:
            model_inputs["logits_to_keep"] = candidate_length + 1
    
        # We usually need to force returning hidden_states and some others if the candidate_generator requires the model's outputs
        if candidate_generator.requires_model_outputs:
            model_inputs |= candidate_generator.model_kwargs_overrides
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "target_verification_input",
                    "round": iter,
                    "model_input_ids": model_inputs.get("input_ids"),
                    "attention_mask": model_inputs.get("attention_mask"),
                    "position_ids": model_inputs.get("position_ids"),
                    "cache_position": model_inputs.get("cache_position"),
                    "target_cache": model_inputs.get("past_key_values"),
                    "candidate_length": candidate_length,
                }
            )
    
        # 2.2. Run a forward pass on the candidate sequence
        phase_profile = _pad_profile_start("bass.round.target_verification")
        outputs = self(**model_inputs)
        _pad_profile_end(phase_profile)
    
        # 2.3. Process the new logits
        # .float() is needed to retain precision for later logits manipulations
        phase_profile = _pad_profile_start("bass.round.verification_logits")
        new_logits = outputs.logits[:, -candidate_length - 1 :].to(
            dtype=torch.float32, device=input_ids.device
        )  # excludes the input prompt if present
        next_token_logits = new_logits.clone()
        if len(logits_processor) > 0:
            for i in range(candidate_length + 1):
                new_logits[:, i, :] = logits_processor(candidate_input_ids[:, : cur_len + i], new_logits[:, i, :])
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "target_verification_output",
                    "round": iter,
                    "raw_logits_shape": tuple(outputs.logits.shape),
                    "verification_logits_shape": tuple(new_logits.shape),
                    "target_cache": outputs.past_key_values,
                }
            )
    
        # 3. Per-row speculative acceptance, then the unchanged PAD commit path.
        phase_profile = _pad_profile_start("bass.round.acceptance")
        candidate_new_tokens = candidate_input_ids[:, cur_len:]
        if generation_config.do_sample:
            selected_tokens, n_matches = _pad_speculative_sampling(
                candidate_input_ids, candidate_logits, candidate_length, new_logits
            )
        else:
            selected_tokens = new_logits.argmax(dim=-1)
            matches = candidate_new_tokens == selected_tokens[:, :-1]
            n_matches = ((~matches).cumsum(dim=-1) == 0).sum(dim=-1)
        trace_callback = PAD_ASSISTED_DECODING_TRACE
        raw_n_matches = (
            n_matches.clone()
            if adaptive_draft_length or trace_callback is not None or flow_trace is not None
            else None
        )

        # BASS PAD FIX: lengths and EOS are per sequence, NOT per batch.
        accepted_lengths = n_matches + 1
        remaining_tokens = (max_new_tokens - generated_counts).clamp(min=0)
        accepted_lengths = torch.minimum(accepted_lengths, remaining_tokens)
        positions = torch.arange(selected_tokens.shape[1], device=input_ids.device)[None, :]
        proposed_valid = positions < accepted_lengths[:, None]
        if eos_token_id is not None:
            eos_found = torch.isin(selected_tokens, eos_token_id.to(selected_tokens.device)) & proposed_valid
            first_eos = eos_found.long().argmax(dim=-1) + 1
            accepted_lengths = torch.where(
                eos_found.any(dim=-1), torch.minimum(accepted_lengths, first_eos), accepted_lengths
            )
        accepted_lengths = torch.where(previous_finished, 0, accepted_lengths)
        accepted_draft_counts = None
        if adaptive_draft_length:
            # Algorithm 1 consumes accepted *draft* tokens only. Correction
            # and bonus tokens are progress, but are not part of x_i.
            accepted_draft_counts = _bass_accepted_draft_counts(
                raw_n_matches,
                accepted_lengths,
                previous_finished,
            )
        n_matches = (accepted_lengths - 1).clamp(min=0)
        if bass_fixed_width:
            # Keep the verification width. Rejected drafts become masked
            # physical slots; per-row accepted_lengths still controls progress.
            commit_width = candidate_length + 1
            cached_draft_width = candidate_length
        else:
            max_accepted_tensor = accepted_lengths.max()
            item_observer = PAD_ACCEPTANCE_ITEM_OBSERVER
            if item_observer is None:
                commit_width = int(max_accepted_tensor.item())
            else:
                item_start_ns = time.perf_counter_ns()
                commit_width = int(max_accepted_tensor.item())
                item_observer(time.perf_counter_ns() - item_start_ns)
            if commit_width == 0:
                _pad_profile_end(phase_profile)
                _pad_profile_end(round_profile)
                break
            # n_matches = clamp(accepted_lengths - 1, min=0), so reuse
            # the scalar already read for the physical token width.
            cached_draft_width = commit_width - 1
        accepted_valid = positions[:, :commit_width] < accepted_lengths[:, None]
        valid_tokens = selected_tokens[:, :commit_width].masked_fill(~accepted_valid, pad_token_id)
        _pad_profile_end(phase_profile)

        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "per_row_acceptance",
                    "round": iter,
                    "candidate_length": candidate_length,
                    "candidate_tokens": candidate_new_tokens.detach(),
                    "selected_tokens": selected_tokens.detach(),
                    "raw_n_matches": raw_n_matches.detach() if raw_n_matches is not None else n_matches.detach(),
                    "accepted_lengths": accepted_lengths.detach(),
                    "accepted_valid": accepted_valid.detach(),
                    "committed_tokens": valid_tokens.detach(),
                }
            )

        if trace_callback is not None:
            commit_kinds = []
            for row in range(batch_size):
                accepted = int(accepted_lengths[row].item())
                raw_matches = int(raw_n_matches[row].item())
                if previous_finished[row] or accepted == 0:
                    kind = "finished"
                elif accepted < raw_matches + 1:
                    kind = "truncated"
                elif raw_matches == candidate_length:
                    kind = "bonus"
                else:
                    kind = "correction"
                commit_kinds.append(kind)
            trace_callback(
                {
                    "round": iter,
                    "candidate_length": candidate_length,
                    "candidate_tokens": candidate_new_tokens.detach().cpu().clone(),
                    "selected_tokens": selected_tokens.detach().cpu().clone(),
                    "raw_n_matches": raw_n_matches.detach().cpu().clone(),
                    "committed_n_matches": n_matches.detach().cpu().clone(),
                    "accepted_lengths": accepted_lengths.detach().cpu().clone(),
                    "committed_tokens": valid_tokens.detach().cpu().clone(),
                    "commit_kinds": commit_kinds,
                    "generated_counts_before": generated_counts.detach().cpu().clone(),
                }
            )
        # 4. Update variables according to the number of matching assistant tokens. Remember: the token generated
        # by the model after the last candidate match is also valid, as it is generated from a correct sequence.
        # Because of this last token, assisted generation search reduces to a normal greedy search/sample if there
        # is no match.
    
        # 4.1. Get the valid continuation, after the matching tokens
        # BASS PAD FIX: keep the upstream append, then stable-pack the whole row.
        phase_profile = _pad_profile_start("bass.round.token_pack")
        unpacked_input_ids = torch.cat((input_ids, valid_tokens), dim=-1)
        unpacked_mask = torch.cat((old_attention_mask, accepted_valid), dim=-1)
        input_ids, packed_attention_mask = _pad_pack_ids(unpacked_input_ids, unpacked_mask, pad_token_id)
        if bass_fixed_width or previous_finished.any():
            # Already-finished rows have no uncached bonus. Preserve cache/ID
            # prefix alignment by putting a single masked placeholder at the end.
            shifted_ids = torch.cat((input_ids[:, 1:], input_ids.new_full((batch_size, 1), pad_token_id)), dim=-1)
            shifted_mask = torch.cat((packed_attention_mask[:, 1:], packed_attention_mask.new_zeros((batch_size, 1))), dim=-1)
            input_ids = torch.where(previous_finished[:, None], shifted_ids, input_ids)
            packed_attention_mask = torch.where(previous_finished[:, None], shifted_mask, packed_attention_mask)
        new_cur_len = input_ids.shape[1]
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "token_pack_output",
                    "round": iter,
                    "unpacked_input_ids": unpacked_input_ids.detach(),
                    "unpacked_mask": unpacked_mask.detach(),
                    "packed_input_ids": input_ids.detach(),
                    "packed_attention_mask": packed_attention_mask.detach(),
                    "previous_finished": previous_finished.detach(),
                }
            )
        if streamer is not None:
            streamer.put(valid_tokens.cpu())

        # 4.2. Discard past key values relative to unused assistant tokens if any.
        # BASS PAD FIX: keep the longest accepted draft prefix in the shared T;
        # rejected candidates for the other rows are masked and then left-packed.
        phase_profile = _pad_profile_start("bass.round.target_cache_pack")
        number_of_tokens_to_crop = candidate_length - cached_draft_width
        if number_of_tokens_to_crop:
            outputs.past_key_values.crop(-number_of_tokens_to_crop)
        cache_valid_before_pack = torch.cat(
            (old_target_attention_mask if PAD_KEEP_TARGET_CACHE_HOLES else old_attention_mask,
             torch.arange(cached_draft_width, device=input_ids.device)[None, :] < n_matches[:, None]),
            dim=-1,
        )
        cached_valid = (
            cache_valid_before_pack
            if PAD_KEEP_TARGET_CACHE_HOLES
            else _pad_pack_dynamic_cache(
                outputs.past_key_values,
                cache_valid_before_pack,
                zero_invalid=not PAD_SKIP_TARGET_CACHE_ZEROING,
            )
        )
        T = outputs.past_key_values.get_seq_length()
        expected_cache_mask = packed_attention_mask[:, :T]
        aligned = (
            torch.equal(cached_valid.sum(dim=-1), expected_cache_mask.sum(dim=-1))
            if PAD_KEEP_TARGET_CACHE_HOLES
            else torch.equal(cached_valid, expected_cache_mask)
        )
        if T != new_cur_len - 1 or not aligned:
            raise RuntimeError("PAD FIX cache / committed token alignment failed")
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "target_cache_pack_output",
                    "round": iter,
                    "tokens_cropped": number_of_tokens_to_crop,
                    "n_matches": n_matches.detach(),
                    "cache_valid_before_pack": cache_valid_before_pack.detach(),
                    "cached_valid_after_pack": cached_valid.detach(),
                    "target_cache": outputs.past_key_values,
                }
            )

        # 5. Update the candidate generation strategy if needed. The HF
        # schedule stays constant; optional BASS Algorithm 1 updates the one
        # common draft length from the full per-request acceptance vector.
        phase_profile = _pad_profile_start("bass.round.candidate_strategy")
        candidate_generator.update_candidate_strategy(input_ids, new_logits, cached_draft_width)
        if adaptive_draft_length:
            draft_length_before = current_draft_length
            adaptive_state_before = adaptive_state
            current_draft_length, adaptive_state = _bass_update_draft_length(
                current_draft_length,
                adaptive_state,
                accepted_draft_counts,
                ~previous_finished,
            )
            candidate_generator.num_assistant_tokens = current_draft_length
            if flow_trace is not None:
                active_counts = accepted_draft_counts[~previous_finished]
                flow_trace(
                    {
                        "stage": "adaptive_draft_update",
                        "round": iter,
                        "gamma_before": draft_length_before,
                        "state_before": adaptive_state_before,
                        "raw_n_matches": raw_n_matches.detach(),
                        "accepted_lengths": accepted_lengths.detach(),
                        "accepted_draft_counts": accepted_draft_counts.detach(),
                        "active_mask": (~previous_finished).detach(),
                        "maximum_accepted_drafts": int(active_counts.max().item()),
                        "branch": (
                            "increase"
                            if int(active_counts.max().item()) == draft_length_before
                            else "decrease"
                        ),
                        "gamma_after": current_draft_length,
                        "state_after": adaptive_state,
                    }
                )
        _pad_profile_end(phase_profile)

        # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
        phase_profile = _pad_profile_start("bass.round.generation_update")
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
            num_new_tokens=commit_width,
        )
        # BASS PAD FIX: override the upstream all-ones mask extension with the
        # actual packed validity mask and per-row logical RoPE positions.
        committed_attention_mask = packed_attention_mask.to(dtype=old_attention_dtype)
        target_attention_mask = (
            torch.cat((cached_valid, packed_attention_mask[:, -1:]), dim=-1)
            if PAD_KEEP_TARGET_CACHE_HOLES else packed_attention_mask
        )
        model_kwargs["attention_mask"] = target_attention_mask.to(dtype=old_attention_dtype)
        model_kwargs["position_ids"] = _pad_position_ids(target_attention_mask)
        _pad_profile_end(phase_profile)
        phase_profile = _pad_profile_start("bass.round.assistant_cache_sync")
        _pad_sync_assistant_cache(
            candidate_generator,
            old_mask=old_attention_mask,
            candidate_length=candidate_length,
            n_matches=n_matches,
            committed_mask=packed_attention_mask,
        )
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "generation_state_output",
                    "round": iter,
                    "input_ids": input_ids.detach(),
                    "attention_mask": model_kwargs["attention_mask"].detach(),
                    "committed_attention_mask": committed_attention_mask.detach(),
                    "position_ids": model_kwargs["position_ids"].detach(),
                    "target_cache": model_kwargs.get("past_key_values"),
                    "assistant_cache": candidate_generator.assistant_kwargs.get("past_key_values"),
                    "assistant_attention_mask": candidate_generator.assistant_kwargs.get("attention_mask"),
                    "assistant_position_ids": candidate_generator.assistant_kwargs.get("position_ids"),
                }
            )
        assistant_cache_trace = PAD_ASSISTANT_CACHE_TRACE
        if assistant_cache_trace is not None:
            target_cache_key = next(key for key in ALL_CACHE_NAMES if key in model_kwargs)
            assistant_cache_trace(
                {
                    "round": iter,
                    "candidate_generator": candidate_generator,
                    "target_cache": model_kwargs[target_cache_key],
                    "committed_input_ids": input_ids.detach(),
                    "committed_mask": packed_attention_mask.detach(),
                    "n_matches": n_matches.detach(),
                    "accepted_lengths": accepted_lengths.detach(),
                }
            )
        if synced_gpus and this_peer_finished:
            _pad_profile_end(round_profile)
            continue

        # Store scores, attentions and hidden_states when required
        # Assistant: modified to append one tuple element per token, as in the other generation methods.
        if return_dict_in_generate:
            newly_added_length = commit_width
            if output_scores:
                scores += tuple(new_logits[:, i, :] for i in range(newly_added_length))
            if output_logits:
                raw_logits += tuple(next_token_logits[:, i, :] for i in range(newly_added_length))
    
            newly_added_length = new_cur_len if is_first_iteration else newly_added_length
            if output_attentions:
                if self.config.is_encoder_decoder:
                    cross_attentions = _split_model_outputs(
                        cross_attentions, outputs.cross_attentions, cur_len, newly_added_length
                    )
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.decoder_attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
                # some (V)LLMs have hard requirement on SDPA and thus never return attn
                elif outputs.attentions[0] is not None:
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
            if output_hidden_states:
                if self.config.is_encoder_decoder:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.decoder_hidden_states, cur_len, newly_added_length
                    )
                else:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.hidden_states, cur_len, newly_added_length
                    )

        phase_profile = _pad_profile_start("bass.round.stopping")
        generated_counts = generated_counts + accepted_lengths
        # PAD FIX: EOS can occur before a row's right-padded accepted tail.
        # The normal last-token stopping check alone would miss that EOS.
        if eos_token_id is not None:
            eos_in_valid = torch.isin(valid_tokens, eos_token_id.to(valid_tokens.device)) & accepted_valid
            unfinished_sequences = unfinished_sequences & ~eos_in_valid.any(dim=-1).long()
        unfinished_sequences = unfinished_sequences & (generated_counts < max_new_tokens).long()
        if len(remaining_stopping_criteria) > 0:
            unfinished_sequences = unfinished_sequences & ~remaining_stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        _pad_profile_end(phase_profile)
        if flow_trace is not None:
            flow_trace(
                {
                    "stage": "stopping_output",
                    "round": iter,
                    "generated_counts": generated_counts.detach(),
                    "unfinished_sequences": unfinished_sequences.detach(),
                    "this_peer_finished": bool(this_peer_finished),
                }
            )
        is_first_iteration = False
        iter += 1
        _pad_profile_end(round_profile)
    
    if streamer is not None:
        streamer.end()
    
    if (
        isinstance(candidate_generator, AssistedCandidateGenerator)
        and not isinstance(candidate_generator, MTPCandidateGenerator)
        and candidate_generator.assistant_model.generation_config.num_assistant_tokens_schedule == "heuristic"
    ):
        candidate_generator.assistant_model.generation_config.num_assistant_tokens = (
            candidate_generator.num_assistant_tokens
        )
    if return_dict_in_generate:
        cache = None
        if any(cache_key in model_kwargs for cache_key in ALL_CACHE_NAMES):
            cache_key = next(cache_key for cache_key in ALL_CACHE_NAMES if cache_key in model_kwargs)
            cache = model_kwargs[cache_key]
        if PAD_KEEP_TARGET_CACHE_HOLES and cache is not None:
            cache_length = cache.get_seq_length()
            if model_kwargs["attention_mask"].shape[-1] != cache_length + 1:
                raise RuntimeError("PAD target cache cannot be aligned for return")
            final_mask = _pad_pack_dynamic_cache(
                cache, model_kwargs["attention_mask"][:, :cache_length].bool(),
            )
            if not torch.equal(final_mask, committed_attention_mask[:, :cache_length].bool()):
                raise RuntimeError("PAD returned target cache does not match committed IDs")
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
    else:
        return input_ids
