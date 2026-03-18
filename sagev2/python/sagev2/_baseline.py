from __future__ import annotations

import math

import torch

from .mask import flashmask_to_dense_mask


def _canonical_hnd(x: torch.Tensor, tensor_layout: str) -> torch.Tensor:
    if tensor_layout == "HND":
        return x.contiguous()
    if tensor_layout == "NHD":
        return x.permute(0, 2, 1, 3).contiguous()
    raise ValueError(f"unsupported tensor_layout: {tensor_layout}")


def _restore_layout(x: torch.Tensor, tensor_layout: str) -> torch.Tensor:
    return x if tensor_layout == "HND" else x.permute(0, 2, 1, 3).contiguous()


def _quantize_int4_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.abs().amax(dim=-1).clamp_min(1e-6) / 7.0
    q = torch.round(x / scale.unsqueeze(-1)).clamp_(-8, 7).to(torch.int8)
    return q, scale


def _quantize_v_fp8_per_channel(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = v.abs().amax(dim=2).clamp_min(1e-6) / 448.0
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("torch.float8_e4m3fn is required for the python reference path")
    v_fp8 = (v / scale.unsqueeze(2)).to(torch.float8_e4m3fn)
    return v_fp8, scale


def sagev2_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tensor_layout: str = "HND",
    startend_row_indices: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float | None = None,
    return_lse: bool = False,
):
    q_hnd = _canonical_hnd(q, tensor_layout).to(torch.float32)
    k_hnd = _canonical_hnd(k, tensor_layout).to(torch.float32)
    v_hnd = _canonical_hnd(v, tensor_layout).to(torch.float32)

    bsz, q_heads, qo_len, head_dim = q_hnd.shape
    _, kv_heads, kv_len, _ = k_hnd.shape
    if q_heads % kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    q_per_kv = q_heads // kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    q_int, q_scale = _quantize_int4_per_token(q_hnd)
    k_int, k_scale = _quantize_int4_per_token(k_hnd)
    q_deq = q_int.to(torch.float32) * q_scale.unsqueeze(-1)
    k_deq = k_int.to(torch.float32) * k_scale.unsqueeze(-1)

    v_fp8, v_scale = _quantize_v_fp8_per_channel(v_hnd)
    v_deq = v_fp8.to(torch.float32) * v_scale.unsqueeze(2)

    k_deq = k_deq.repeat_interleave(q_per_kv, dim=1)
    v_deq = v_deq.repeat_interleave(q_per_kv, dim=1)

    scores = torch.matmul(q_deq, k_deq.transpose(-1, -2)) * sm_scale
    dense_mask = flashmask_to_dense_mask(startend_row_indices, qo_len, q_heads, kv_len, is_causal, q.device)
    if dense_mask is not None:
        scores = scores.masked_fill(dense_mask, float("-inf"))
        all_masked = dense_mask.all(dim=-1, keepdim=True)
        scores = torch.where(all_masked, torch.full_like(scores, -1e9), scores)
    else:
        all_masked = None
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    if all_masked is not None:
        probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, v_deq).to(q.dtype)
    out = _restore_layout(out, tensor_layout)
    if return_lse:
        return out, lse
    return out
