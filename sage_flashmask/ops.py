import math
from typing import Optional, Tuple

import torch

from . import _flashmask_cuda


def _check_startend_row_indices(
    startend_row_indices: Optional[torch.Tensor],
    batch_size: int,
    seqlen_k: int,
    num_qo_heads: int,
    num_kv_heads: int,
    is_causal: bool,
):
    if startend_row_indices is None:
        return None
    if startend_row_indices.numel() == 0:
        return None
    if startend_row_indices.dtype != torch.int32:
        raise ValueError("startend_row_indices must be int32")
    if startend_row_indices.dim() != 4:
        raise ValueError("startend_row_indices must be rank 4")
    if startend_row_indices.shape[0] != batch_size:
        raise ValueError("startend_row_indices batch mismatch")
    if startend_row_indices.shape[2] != seqlen_k:
        raise ValueError("startend_row_indices seqlen_k mismatch")
    if startend_row_indices.shape[1] not in (1, num_kv_heads, num_qo_heads):
        raise ValueError(
            "startend_row_indices head dim must be 1, num_kv_heads, or num_qo_heads"
        )
    num_vecs = startend_row_indices.shape[3]
    if is_causal and num_vecs not in (1, 2):
        raise ValueError("causal startend_row_indices last dim must be 1 or 2")
    if not is_causal and num_vecs not in (2, 4):
        raise ValueError("non-causal startend_row_indices last dim must be 2 or 4")
    return startend_row_indices


def _maybe_pad_head_dim(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    head_dim = x.size(-1)
    if head_dim < 64:
        return torch.nn.functional.pad(x, (0, 64 - head_dim)), head_dim
    if head_dim < 128:
        return torch.nn.functional.pad(x, (0, 128 - head_dim)), head_dim
    if head_dim > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim}")
    return x, head_dim


def _per_block_int8(
    q: torch.Tensor, k: torch.Tensor, sm_scale: float, tensor_layout: str
):
    q_int8 = torch.empty_like(q, dtype=torch.int8)
    k_int8 = torch.empty_like(k, dtype=torch.int8)

    if tensor_layout == "HND":
        b, h_qo, qo_len, _ = q.shape
        _, h_kv, kv_len, _ = k.shape
        layout = 1
    else:
        b, qo_len, h_qo, _ = q.shape
        _, kv_len, h_kv, _ = k.shape
        layout = 0

    q_scale = torch.empty(
        (b, h_qo, (qo_len + 128 - 1) // 128), device=q.device, dtype=torch.float32
    )
    k_scale = torch.empty(
        (b, h_kv, (kv_len + 64 - 1) // 64), device=q.device, dtype=torch.float32
    )

    _flashmask_cuda.quant_per_block_int8(q, q_int8, q_scale, sm_scale, 128, layout)
    _flashmask_cuda.quant_per_block_int8(k, k_int8, k_scale, sm_scale, 64, layout)
    return q_int8, q_scale, k_int8, k_scale


def _per_warp_int8(q: torch.Tensor, k: torch.Tensor, tensor_layout: str):
    q_int8 = torch.empty_like(q, dtype=torch.int8)
    k_int8 = torch.empty_like(k, dtype=torch.int8)

    if tensor_layout == "HND":
        b, h_qo, qo_len, _ = q.shape
        _, h_kv, kv_len, _ = k.shape
        layout = 1
    else:
        b, qo_len, h_qo, _ = q.shape
        _, kv_len, h_kv, _ = k.shape
        layout = 0

    q_scale = torch.empty(
        (b, h_qo, ((qo_len + 128 - 1) // 128) * 4), device=q.device, dtype=torch.float32
    )
    k_scale = torch.empty(
        (b, h_kv, (kv_len + 64 - 1) // 64), device=q.device, dtype=torch.float32
    )

    _flashmask_cuda.quant_per_warp_int8(q, q_int8, q_scale, 128, 32, layout)
    _flashmask_cuda.quant_per_block_int8_noscale(k, k_int8, k_scale, 64, layout)
    return q_int8, q_scale, k_int8, k_scale


def _per_channel_fp8(v: torch.Tensor, tensor_layout: str, scale_max: float):
    if tensor_layout == "HND":
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_transposed = torch.empty(
            (b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device
        )
        layout = 1
    else:
        b, kv_len, h_kv, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_transposed = torch.empty(
            (b, head_dim, h_kv, padded_len), dtype=v.dtype, device=v.device
        )
        layout = 0

    _flashmask_cuda.transpose_pad_permute(v, v_transposed, layout)
    v_fp8 = torch.empty_like(v_transposed, dtype=torch.float8_e4m3fn)
    v_scale = torch.empty((b, h_kv, head_dim), device=v.device, dtype=torch.float32)

    _flashmask_cuda.scale_fuse_quant(
        v_transposed, v_fp8, v_scale, kv_len, scale_max, layout
    )
    return v_fp8, v_scale


def flashmask_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    startend_row_indices: Optional[torch.Tensor] = None,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
):
    if not q.is_cuda:
        raise ValueError("q must be CUDA")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q/k/v must be float16 or bfloat16")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q/k/v must have same dtype")
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError("tensor_layout must be HND or NHD")
    if qk_quant_gran not in ("per_warp", "per_thread"):
        raise ValueError("qk_quant_gran must be per_warp or per_thread")

    torch.cuda.set_device(v.device)

    q, head_dim_og = _maybe_pad_head_dim(q)
    k, _ = _maybe_pad_head_dim(k)
    v, _ = _maybe_pad_head_dim(v)

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim_og)

    if tensor_layout == "HND":
        seq_dim = 2
        nh_dim = 1
    else:
        seq_dim = 1
        nh_dim = 2

    seqlen_k = k.size(seq_dim)
    batch_size = q.size(0)
    num_qo_heads = q.size(nh_dim)
    num_kv_heads = k.size(nh_dim)

    startend_row_indices = _check_startend_row_indices(
        startend_row_indices,
        batch_size,
        seqlen_k,
        num_qo_heads,
        num_kv_heads,
        is_causal,
    )

    if qk_quant_gran == "per_warp":
        q_int8, q_scale, k_int8, k_scale = _per_warp_int8(q, k, tensor_layout)
    else:
        q_int8, q_scale, k_int8, k_scale = _per_block_int8(
            q, k, sm_scale, tensor_layout
        )

    v_fp8, v_scale = _per_channel_fp8(v, tensor_layout, scale_max=448.0)

    out = torch.empty_like(q, dtype=q.dtype)

    tensor_layout_flag = 1 if tensor_layout == "HND" else 0
    is_causal_flag = 1 if is_causal else 0
    qk_quant_flag = 2
    return_lse_flag = 1 if return_lse else 0

    cc_major, cc_minor = torch.cuda.get_device_capability(q.device)
    if (cc_major, cc_minor) == (8, 9):
        out_fp16 = torch.empty_like(out, dtype=torch.float16)
        lse = _flashmask_cuda.flashmask_sm89_fwd(
            q_int8,
            k_int8,
            v_fp8,
            q_scale,
            k_scale,
            v_scale,
            startend_row_indices
            if startend_row_indices is not None
            else torch.empty(0, device=q.device, dtype=torch.int32),
            out_fp16,
            tensor_layout_flag,
            is_causal_flag,
            qk_quant_flag,
            sm_scale,
            return_lse_flag,
        )[1]
        out.copy_(out_fp16)
    elif (cc_major, cc_minor) == (9, 0):
        out_fp16 = torch.empty_like(out, dtype=torch.float16)
        lse = _flashmask_cuda.flashmask_sm90_fwd(
            q_int8,
            k_int8,
            v_fp8,
            q_scale,
            k_scale,
            v_scale,
            startend_row_indices
            if startend_row_indices is not None
            else torch.empty(0, device=q.device, dtype=torch.int32),
            out_fp16,
            tensor_layout_flag,
            is_causal_flag,
            qk_quant_flag,
            sm_scale,
            return_lse_flag,
        )[1]
        out.copy_(out_fp16)
    else:
        raise ValueError(f"Unsupported compute capability: sm{cc_major}{cc_minor}")

    out = out[..., :head_dim_og]

    if return_lse:
        return out, lse / 1.44269504
    return out
