"""BASS-SPLIT attention on top of the validated PAD decoding flow.

QKV projections, cache updates, output projections, and FFNs remain batched in
the stock Qwen2 forward.  Only SDPA is split: each row attends to its valid K/V
columns in an independent CUDA stream, avoiding attention work on PAD slots.
"""

from __future__ import annotations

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


def _split_sdpa_row(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    row: int,
    dropout: float,
    scaling: float | None,
) -> torch.Tensor:
    row_query = query[row : row + 1]
    row_key = key[row : row + 1]
    row_value = value[row : row + 1]
    row_mask = None

    phase_profile = _split_profile_start("bass.split.row_compaction")
    if attention_mask is not None:
        row_mask = attention_mask[row : row + 1]
        valid_columns = _valid_attention_columns(row_mask)
        row_key = row_key[:, :, valid_columns, :]
        row_value = row_value[:, :, valid_columns, :]
        row_mask = row_mask[..., valid_columns]
    _split_profile_end(phase_profile)

    # Masked GQA does not dispatch to the efficient CUDA SDPA path in the HF
    # 5.20.2 integration, so mirror its repeat-KV fallback per sequence.
    groups = getattr(module, "num_key_value_groups", 1)
    phase_profile = _split_profile_start("bass.split.gqa_expand")
    if groups > 1:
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
    """Run one SDPA operation per sequence while preserving batched linears."""
    batch_size = query.shape[0]
    if batch_size == 0:
        return query.transpose(1, 2).contiguous(), None

    if query.device.type != "cuda" or batch_size == 1:
        outputs = [
            _split_sdpa_row(module, query, key, value, attention_mask, row, dropout, scaling)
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
                module, query, key, value, attention_mask, row, dropout, scaling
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
    for model in (self, assistant_model):
        if model is not None and all(model.config is not config for config, _ in configs):
            configs.append((model.config, model.config._attn_implementation))

    try:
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
        for config, implementation in configs:
            config._attn_implementation = implementation
