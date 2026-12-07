"""BASS-SPLIT attention on top of the validated PAD decoding flow.

QKV projections, cache updates, output projections, and FFNs remain batched in
the stock Qwen2 forward. The default fused attention path handles rows and
heads in one Triton launch for supported short CUDA queries. Longer queries
use per-request full-mask SDPA on one stream. Other attention paths remain
available as ablations.
"""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bass.pad_assisted_decoding import _pad_assisted_decoding


_SPLIT_STREAMS: dict[tuple[str, int | None], list[torch.cuda.Stream]] = {}
SPLIT_ATTENTION_TRACE = None
SPLIT_PROFILE_RANGES = False
SPLIT_ATTENTION_ABLATION = "fused_ragged"
_SPLIT_ATTENTION_ABLATIONS = {
    "baseline", "full_mask", "view_slice", "native_gqa", "single_stream",
    "full_mask_single_stream", "view_slice_single_stream", "fused_ragged",
}
_SPLIT_SLICE_SPANS: dict[
    int, tuple[weakref.ReferenceType[torch.Tensor], int | None, tuple[int | None, ...]]
] = {}
SPLIT_SLICE_CACHE_STATS = {"hits": 0, "misses": 0, "fallback_rows": 0}


@contextmanager
def split_attention_ablation(variant: str):
    """Temporarily select an attention path; fused_ragged is default."""
    if variant not in _SPLIT_ATTENTION_ABLATIONS:
        raise ValueError(f"Unknown SPLIT attention ablation: {variant}")
    global SPLIT_ATTENTION_ABLATION
    previous = SPLIT_ATTENTION_ABLATION
    SPLIT_ATTENTION_ABLATION = variant
    try:
        yield
    finally:
        SPLIT_ATTENTION_ABLATION = previous


def _split_profile_start(name: str):
    if not SPLIT_PROFILE_RANGES:
        return None
    profile_range = torch.profiler.record_function(name)
    profile_range.__enter__()
    return profile_range


def _split_profile_end(profile_range) -> None:
    if profile_range is not None:
        profile_range.__exit__(None, None, None)


def _split_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    key = (device.type, device.index)
    streams = _SPLIT_STREAMS.setdefault(key, [])
    if len(streams) < count:
        with torch.cuda.device(device):
            streams.extend(torch.cuda.Stream(device=device) for _ in range(count - len(streams)))
    return streams[:count]


def _valid_attention_columns(row_mask: torch.Tensor) -> torch.BoolTensor:
    """K/V columns visible to at least one query in this row."""
    if row_mask.dtype == torch.bool:
        allowed = row_mask
    else:
        # HF additive masks use zero for allowed entries and the finite dtype
        # minimum for masked entries. This also handles an actual -inf mask.
        threshold = torch.finfo(row_mask.dtype).min / 2
        allowed = torch.isfinite(row_mask) & (row_mask > threshold)
    return allowed.any(dim=-2).squeeze(0).squeeze(0)


def _split_slice_starts(attention_mask: torch.Tensor) -> tuple[int | None, ...]:
    """Find zero-copy left-packed K/V suffixes once per shared forward mask."""
    key = id(attention_mask)
    cached = _SPLIT_SLICE_SPANS.get(key)
    if cached is not None and cached[0]() is attention_mask and cached[1] is None:
        # Treat inference masks as immutable within one model forward. Avoid
        # probing their missing version counter at every attention layer.
        SPLIT_SLICE_CACHE_STATS["hits"] += 1
        return cached[2]
    try:
        version = attention_mask._version
    except RuntimeError:
        # Tensors created in torch.inference_mode() have no version counter.
        # The model-forward pre-hooks below clear this cache before reuse.
        version = None
    if (
        cached is not None
        and cached[0]() is attention_mask
        and cached[1] == version
    ):
        SPLIT_SLICE_CACHE_STATS["hits"] += 1
        return cached[2]

    SPLIT_SLICE_CACHE_STATS["misses"] += 1
    if attention_mask.dtype == torch.bool:
        allowed = attention_mask
    else:
        threshold = torch.finfo(attention_mask.dtype).min / 2
        allowed = torch.isfinite(attention_mask) & (attention_mask > threshold)
    visible = allowed.any(dim=(1, 2))  # [B, K], across heads and queries
    width = visible.shape[-1]
    lengths = visible.sum(dim=-1)
    starts = width - lengths
    suffix = torch.arange(width, device=attention_mask.device)[None, :] >= starts[:, None]
    contiguous = (visible == suffix).all(dim=-1) & (lengths > 0)
    metadata = torch.stack((starts, contiguous.long()), dim=-1).cpu().tolist()
    spans = tuple(int(start) if valid else None for start, valid in metadata)
    SPLIT_SLICE_CACHE_STATS["fallback_rows"] += sum(start is None for start in spans)

    def remove(ref, cache_key=key):
        entry = _SPLIT_SLICE_SPANS.get(cache_key)
        if entry is not None and entry[0] is ref:
            _SPLIT_SLICE_SPANS.pop(cache_key, None)

    _SPLIT_SLICE_SPANS[key] = (
        weakref.ref(attention_mask, remove), version, spans
    )
    return spans


def _split_clear_slice_spans(_model, _args, _kwargs):
    """Keep cached spans within one model forward, including inference tensors."""
    _SPLIT_SLICE_SPANS.clear()


def _split_sdpa_row(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    row: int,
    dropout: float,
    scaling: float | None,
    slice_starts: tuple[int | None, ...] | None = None,
) -> torch.Tensor:
    row_query = query[row : row + 1]
    row_key = key[row : row + 1]
    row_value = value[row : row + 1]
    row_mask = None

    phase_profile = _split_profile_start("bass.split.row_compaction")
    if attention_mask is not None:
        row_mask = attention_mask[row : row + 1]
        if SPLIT_ATTENTION_ABLATION in {"view_slice", "view_slice_single_stream"}:
            if slice_starts is None:
                slice_starts = _split_slice_starts(attention_mask)
            start = slice_starts[row]
            if start is not None:
                row_key = row_key[:, :, start:, :]
                row_value = row_value[:, :, start:, :]
                row_mask = row_mask[..., start:]
        elif SPLIT_ATTENTION_ABLATION not in {"full_mask", "full_mask_single_stream", "fused_ragged"}:
            valid_columns = _valid_attention_columns(row_mask)
            # Reuse one index vector for K, V, and the mask. Boolean indexing
            # computes nonzero indices separately for each tensor and synchronizes
            # three times per row/layer when the compacted width is data-dependent.
            valid_indices = valid_columns.nonzero(as_tuple=True)[0]
            row_key = row_key.index_select(2, valid_indices)
            row_value = row_value.index_select(2, valid_indices)
            row_mask = row_mask.index_select(-1, valid_indices)
    _split_profile_end(phase_profile)

    # Masked GQA does not dispatch to the efficient CUDA SDPA path in the HF
    # 5.20.2 integration, so mirror its repeat-KV fallback per sequence.
    groups = getattr(module, "num_key_value_groups", 1)
    phase_profile = _split_profile_start("bass.split.gqa_expand")
    native_gqa = groups > 1 and SPLIT_ATTENTION_ABLATION == "native_gqa"
    if groups > 1 and not native_gqa:
        row_key = row_key.repeat_interleave(groups, dim=1)
        row_value = row_value.repeat_interleave(groups, dim=1)
    _split_profile_end(phase_profile)

    # This is the same condition used by Transformers SDPA. During cached
    # multi-query verification a materialized lower-right mask is supplied.
    is_causal = row_query.shape[-2] > 1 and row_mask is None
    phase_profile = _split_profile_start("bass.split.sdpa")
    output = F.scaled_dot_product_attention(
        row_query,
        row_key,
        row_value,
        attn_mask=row_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
        enable_gqa=native_gqa,
    )
    _split_profile_end(phase_profile)
    return output.transpose(1, 2).contiguous()


def split_sdpa_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Run fused attention when supported, otherwise per-row SDPA."""
    batch_size = query.shape[0]
    if batch_size == 0:
        return query.transpose(1, 2).contiguous(), None

    if (
        SPLIT_ATTENTION_ABLATION == "fused_ragged"
        and query.device.type == "cuda"
        and query.shape[-2] <= 16
        and query.shape[-1] <= 128
        and query.dtype in (torch.float16, torch.bfloat16)
        and dropout == 0.0
        and (attention_mask is None or (
            attention_mask.ndim == 4
            and attention_mask.shape[1] in (1, query.shape[1])
        ))
    ):
        from bass.fused_ragged_attention import fused_ragged_attention

        phase_profile = _split_profile_start("bass.split.fused_ragged")
        result = fused_ragged_attention(query, key, value, attention_mask, scaling=scaling)
        _split_profile_end(phase_profile)
        trace = SPLIT_ATTENTION_TRACE
        if trace is not None:
            trace({
                "layer_idx": module.layer_idx,
                "hidden_size": module.config.hidden_size,
                "query": query.detach(),
                "key": key.detach(),
                "value": value.detach(),
                "attention_mask": attention_mask.detach() if attention_mask is not None else None,
                "output": result.detach(),
                "execution": "fused_ragged",
            })
        return result, None

    slice_starts = (
        _split_slice_starts(attention_mask)
        if SPLIT_ATTENTION_ABLATION in {"view_slice", "view_slice_single_stream"} and attention_mask is not None
        else None
    )
    if (
        query.device.type != "cuda" or batch_size == 1
        or SPLIT_ATTENTION_ABLATION in {
            "single_stream", "full_mask_single_stream", "view_slice_single_stream", "fused_ragged"
        }
    ):
        outputs = [
            _split_sdpa_row(module, query, key, value, attention_mask, row, dropout, scaling, slice_starts)
            for row in range(batch_size)
        ]
        result = torch.cat(outputs, dim=0)
        trace = SPLIT_ATTENTION_TRACE
        if trace is not None:
            trace(
                {
                    "layer_idx": module.layer_idx,
                    "hidden_size": module.config.hidden_size,
                    "query": query.detach(),
                    "key": key.detach(),
                    "value": value.detach(),
                    "attention_mask": attention_mask.detach() if attention_mask is not None else None,
                    "output": result.detach(),
                    "execution": "single_stream",
                }
            )
        return result, None

    main_stream = torch.cuda.current_stream(query.device)
    streams = _split_streams(query.device, batch_size)
    outputs: list[torch.Tensor | None] = [None] * batch_size

    # The Python loop only submits asynchronous work. Separate streams allow
    # the GPU to overlap independent per-sequence attention kernels.
    phase_profile = _split_profile_start("bass.split.stream_submit")
    for row, stream in enumerate(streams):
        stream.wait_stream(main_stream)
        with torch.cuda.stream(stream):
            output = _split_sdpa_row(
                module, query, key, value, attention_mask, row, dropout, scaling, slice_starts
            )
            query.record_stream(stream)
            key.record_stream(stream)
            value.record_stream(stream)
            if attention_mask is not None:
                attention_mask.record_stream(stream)
            outputs[row] = output
    _split_profile_end(phase_profile)

    phase_profile = _split_profile_start("bass.split.stream_join")
    for stream, output in zip(streams, outputs):
        main_stream.wait_stream(stream)
        output.record_stream(main_stream)
    _split_profile_end(phase_profile)

    phase_profile = _split_profile_start("bass.split.output_concat")
    result = torch.cat(outputs, dim=0)
    _split_profile_end(phase_profile)
    trace = SPLIT_ATTENTION_TRACE
    if trace is not None:
        trace(
            {
                "layer_idx": module.layer_idx,
                "hidden_size": module.config.hidden_size,
                "query": query.detach(),
                "key": key.detach(),
                "value": value.detach(),
                "attention_mask": attention_mask.detach() if attention_mask is not None else None,
                "output": result.detach(),
                "execution": f"{batch_size}_cuda_streams",
            }
        )
    return result, None


# Qwen2's model forward dispatches masks and attention through these registries.
ALL_ATTENTION_FUNCTIONS.register("bass_split", split_sdpa_attention_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register("bass_split", sdpa_mask)


def _split_assisted_decoding(
    self,
    input_ids: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    generation_config: GenerationConfig,
    synced_gpus: bool = False,
    streamer=None,
    inputs_tensor: torch.Tensor | None = None,
    assistant_model=None,
    assistant_tokenizer=None,
    tokenizer=None,
    **model_kwargs,
):
    """PAD state flow with BASS-SPLIT attention for target and assistant."""
    configs = []
    slice_hooks = []
    for model in (self, assistant_model):
        if model is not None and all(model.config is not config for config, _ in configs):
            configs.append((model.config, model.config._attn_implementation))

    try:
        if SPLIT_ATTENTION_ABLATION in {"view_slice", "view_slice_single_stream"}:
            for model in (self, assistant_model):
                if model is not None:
                    slice_hooks.append(
                        model.register_forward_pre_hook(
                            _split_clear_slice_spans, with_kwargs=True
                        )
                    )
        for config, _ in configs:
            config._attn_implementation = "bass_split"
        return _pad_assisted_decoding(
            self,
            input_ids=input_ids,
            logits_processor=logits_processor,
            stopping_criteria=stopping_criteria,
            generation_config=generation_config,
            synced_gpus=synced_gpus,
            streamer=streamer,
            inputs_tensor=inputs_tensor,
            assistant_model=assistant_model,
            assistant_tokenizer=assistant_tokenizer,
            tokenizer=tokenizer,
            **model_kwargs,
        )
    finally:
        for hook in slice_hooks:
            hook.remove()
        _SPLIT_SLICE_SPANS.clear()
        for config, implementation in configs:
            config._attn_implementation = implementation
