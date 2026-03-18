from __future__ import annotations

import math

import torch

from ._baseline import sagev2_reference
from .ffi import load_library, run_sagev2


def sageattn_qk_int4_pv_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tensor_layout: str = "HND",
    startend_row_indices: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float | None = None,
    return_lse: bool = False,
    backend: str = "auto",
):
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    use_cuda_lib = backend in {"auto", "cuda"} and q.is_cuda and k.is_cuda and v.is_cuda
    lib = load_library() if use_cuda_lib else None
    if lib is None or backend == "reference":
        return sagev2_reference(
            q,
            k,
            v,
            tensor_layout=tensor_layout,
            startend_row_indices=startend_row_indices,
            is_causal=is_causal,
            sm_scale=sm_scale,
            return_lse=return_lse,
        )

    out = torch.empty_like(q)
    lse = None
    if return_lse:
        if tensor_layout == "HND":
            b, h, s, _ = q.shape
        else:
            b, s, h, _ = q.shape
        lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
    return run_sagev2(
        lib,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        out,
        lse,
        tensor_layout=tensor_layout,
        startend_row_indices=None if startend_row_indices is None else startend_row_indices.contiguous(),
        is_causal=is_causal,
        sm_scale=sm_scale,
    )


def sageattn(*args, **kwargs):
    return sageattn_qk_int4_pv_fp8(*args, **kwargs)
