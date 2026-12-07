"""Experimental one-launch, per-row masked attention for short SPLIT queries.

The existing rectangular Q/K/V and four-dimensional attention mask stay on the
GPU. Triton programs are indexed by (request, query head, query tile); each
program reads the relevant K/V head directly, so no K/V copies or Python row
loop are needed. This path is intentionally opt-in until GPU validation passes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["SKB", "SKH", "SVB", "SVH", "SMB", "SMH", "SMQ", "K_LEN"],
    do_not_specialize_on_alignment=["SKB", "SKH", "SVB", "SVH", "SMB", "SMH", "SMQ", "K_LEN"],
)
def _fused_ragged_kernel(
    Q, K, V, M, O,
    SQB: tl.constexpr, SQH: tl.constexpr, SQQ: tl.constexpr, SQD: tl.constexpr,
    SKB, SKH, SKS: tl.constexpr, SKD: tl.constexpr,
    SVB, SVH, SVS: tl.constexpr, SVD: tl.constexpr,
    SMB, SMH, SMQ, SMK: tl.constexpr,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    Q_LEN: tl.constexpr, K_LEN, DIM: tl.constexpr,
    SCALE: tl.constexpr, HAS_MASK: tl.constexpr, BOOL_MASK: tl.constexpr,
    MASK_HEADS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    NEG_INF: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    q_idx = tl.program_id(2) * BM + tl.arange(0, BM)
    d_idx = tl.arange(0, BD)
    n_idx = tl.arange(0, BN)
    kv_head = head // (HEADS // KV_HEADS)

    q = tl.load(
        Q + row * SQB + head * SQH + q_idx[:, None] * SQQ + d_idx[None, :] * SQD,
        mask=(q_idx[:, None] < Q_LEN) & (d_idx[None, :] < DIM), other=0,
    )
    acc = tl.full((BM, BD), 0, tl.float32)
    maximum = tl.full((BM,), NEG_INF, tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)

    for tile in range(tl.cdiv(K_LEN, BN)):
        k_idx = tile * BN + n_idx
        k = tl.load(
            K + row * SKB + kv_head * SKH + d_idx[:, None] * SKD + k_idx[None, :] * SKS,
            mask=(d_idx[:, None] < DIM) & (k_idx[None, :] < K_LEN), other=0,
        )
        scores = tl.dot(q, k, out_dtype=tl.float32) * SCALE
        if HAS_MASK:
            mask_head = 0 if MASK_HEADS == 1 else head
            mask_ptr = M + row * SMB + mask_head * SMH + q_idx[:, None] * SMQ + k_idx[None, :] * SMK
            if BOOL_MASK:
                allowed = tl.load(
                    mask_ptr,
                    mask=(q_idx[:, None] < Q_LEN) & (k_idx[None, :] < K_LEN),
                    other=False,
                )
                scores = tl.where(allowed, scores, NEG_INF)
            else:
                bias = tl.load(
                    mask_ptr,
                    mask=(q_idx[:, None] < Q_LEN) & (k_idx[None, :] < K_LEN),
                    other=0,
                ).to(tl.float32)
                scores = scores + bias
        elif Q_LEN > 1:
            # Match SDPA's is_causal=True alignment when no mask is passed.
            scores = tl.where(k_idx[None, :] <= q_idx[:, None], scores, NEG_INF)
        scores = tl.where(
            (q_idx[:, None] < Q_LEN) & (k_idx[None, :] < K_LEN),
            scores, NEG_INF,
        )

        tile_max = tl.max(scores, axis=1)
        next_max = tl.maximum(maximum, tile_max)
        old_weight = tl.where(maximum > NEG_INF, tl.exp(maximum - next_max), 0.0)
        probability = tl.where(
            scores > NEG_INF, tl.exp(scores - next_max[:, None]), 0.0
        )
        denominator = denominator * old_weight + tl.sum(probability, axis=1)
        acc = acc * old_weight[:, None]
        v = tl.load(
            V + row * SVB + kv_head * SVH + k_idx[:, None] * SVS + d_idx[None, :] * SVD,
            mask=(k_idx[:, None] < K_LEN) & (d_idx[None, :] < DIM), other=0,
        )
        acc = tl.dot(probability.to(v.dtype), v, acc=acc)
        maximum = next_max

    output = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        O + row * (Q_LEN * HEADS * DIM) + q_idx[:, None] * (HEADS * DIM)
        + head * DIM + d_idx[None, :],
        output,
        mask=(q_idx[:, None] < Q_LEN) & (d_idx[None, :] < DIM),
    )



def fused_ragged_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float | None,
) -> torch.Tensor:
    """Return [batch, query_length, query_heads, head_dim] attention output.

    The mask is the same HF bool/additive [B, 1 or H, Q, K] mask used by SDPA.
    In particular, the supplied per-request causal offsets are preserved.
    """
    if query.device.type != "cuda":
        raise ValueError("fused ragged attention requires CUDA")
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("expected Q, K, V with shapes [B,H,Q,D], [B,Hkv,K,D]")
    batch, heads, query_length, dim = query.shape
    if key.shape[0] != batch or key.shape[-1] != dim or heads % key.shape[1]:
        raise ValueError("incompatible query and K/V heads or head dimension")
    if query_length < 1 or key.shape[-2] < 1:
        raise ValueError("attention requires at least one query and key position")
    if query.dtype not in (torch.float16, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("fused ragged attention requires matching FP16 or BF16 Q/K/V")
    if query_length > 16 or dim > 128:
        raise ValueError("fused ragged attention is restricted to Q<=16 and D<=128")
    if attention_mask is not None:
        if attention_mask.shape != (batch, 1, query_length, key.shape[-2]) and attention_mask.shape != (
            batch, heads, query_length, key.shape[-2]
        ):
            raise ValueError("mask must have shape [B, 1 or H, Q, K]")
        if attention_mask.dtype != torch.bool and not attention_mask.is_floating_point():
            raise ValueError("mask must be boolean or additive floating point")
        if attention_mask.device != query.device:
            raise ValueError("attention mask must be on the query device")

    mask_strides = attention_mask.stride() if attention_mask is not None else (0, 0, 0, 0)
    output = torch.empty((batch, query_length, heads, dim), device=query.device, dtype=query.dtype)
    _fused_ragged_kernel[(batch, heads, triton.cdiv(query_length, 16))](
        query, key, value, attention_mask if attention_mask is not None else query, output,
        *query.stride(), *key.stride(), *value.stride(), *mask_strides,
        heads, key.shape[1], query_length, key.shape[-2], dim,
        float(scaling if scaling is not None else dim**-0.5),
        attention_mask is not None,
        attention_mask is not None and attention_mask.dtype == torch.bool,
        attention_mask.shape[1] if attention_mask is not None else 0,
        16, 32, triton.next_power_of_2(dim), float("-inf"),
        num_warps=4,
    )
    return output
