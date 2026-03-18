from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch


class SageV2ForwardParams(ctypes.Structure):
    _fields_ = [
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("o_ptr", ctypes.c_void_p),
        ("lse_ptr", ctypes.c_void_p),
        ("startend_row_indices_ptr", ctypes.c_void_p),
        ("q_batch_stride", ctypes.c_int64),
        ("q_head_stride", ctypes.c_int64),
        ("q_seq_stride", ctypes.c_int64),
        ("k_batch_stride", ctypes.c_int64),
        ("k_head_stride", ctypes.c_int64),
        ("k_seq_stride", ctypes.c_int64),
        ("v_batch_stride", ctypes.c_int64),
        ("v_head_stride", ctypes.c_int64),
        ("v_seq_stride", ctypes.c_int64),
        ("o_batch_stride", ctypes.c_int64),
        ("o_head_stride", ctypes.c_int64),
        ("o_seq_stride", ctypes.c_int64),
        ("batch_size", ctypes.c_int),
        ("num_q_heads", ctypes.c_int),
        ("num_kv_heads", ctypes.c_int),
        ("qo_len", ctypes.c_int),
        ("kv_len", ctypes.c_int),
        ("head_dim", ctypes.c_int),
        ("tensor_layout", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("is_causal", ctypes.c_int),
        ("return_lse", ctypes.c_int),
        ("mask_num_heads", ctypes.c_int),
        ("mask_num_bounds", ctypes.c_int),
        ("sm_scale", ctypes.c_float),
        ("stream", ctypes.c_void_p),
    ]


def _default_library_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "build" / "libsagev2.so"


def load_library() -> ctypes.CDLL | None:
    lib_path = os.environ.get("SAGEV2_LIBRARY_PATH")
    path = Path(lib_path) if lib_path else _default_library_path()
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    lib.sagev2_forward.argtypes = [ctypes.POINTER(SageV2ForwardParams)]
    lib.sagev2_forward.restype = ctypes.c_int
    lib.sagev2_get_last_error.argtypes = []
    lib.sagev2_get_last_error.restype = ctypes.c_char_p
    return lib


def run_sagev2(
    lib: ctypes.CDLL,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    *,
    tensor_layout: str,
    startend_row_indices: torch.Tensor | None,
    is_causal: bool,
    sm_scale: float,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if tensor_layout == "HND":
        batch, q_heads, qo_len, head_dim = q.shape
        _, kv_heads, kv_len, _ = k.shape
        q_batch_stride, q_head_stride, q_seq_stride = q.stride(0), q.stride(1), q.stride(2)
        k_batch_stride, k_head_stride, k_seq_stride = k.stride(0), k.stride(1), k.stride(2)
        v_batch_stride, v_head_stride, v_seq_stride = v.stride(0), v.stride(1), v.stride(2)
        o_batch_stride, o_head_stride, o_seq_stride = out.stride(0), out.stride(1), out.stride(2)
        layout = 1
    else:
        batch, qo_len, q_heads, head_dim = q.shape
        _, kv_len, kv_heads, _ = k.shape
        q_batch_stride, q_head_stride, q_seq_stride = q.stride(0), q.stride(2), q.stride(1)
        k_batch_stride, k_head_stride, k_seq_stride = k.stride(0), k.stride(2), k.stride(1)
        v_batch_stride, v_head_stride, v_seq_stride = v.stride(0), v.stride(2), v.stride(1)
        o_batch_stride, o_head_stride, o_seq_stride = out.stride(0), out.stride(2), out.stride(1)
        layout = 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
    params = SageV2ForwardParams(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        0 if lse is None else lse.data_ptr(),
        0 if startend_row_indices is None else startend_row_indices.data_ptr(),
        q_batch_stride,
        q_head_stride,
        q_seq_stride,
        k_batch_stride,
        k_head_stride,
        k_seq_stride,
        v_batch_stride,
        v_head_stride,
        v_seq_stride,
        o_batch_stride,
        o_head_stride,
        o_seq_stride,
        batch,
        q_heads,
        kv_heads,
        qo_len,
        kv_len,
        head_dim,
        layout,
        0 if q.dtype == torch.float16 else 1,
        int(is_causal),
        int(lse is not None),
        0 if startend_row_indices is None else startend_row_indices.shape[1],
        0 if startend_row_indices is None else startend_row_indices.shape[-1],
        sm_scale,
        stream,
    )
    status = lib.sagev2_forward(ctypes.byref(params))
    if status != 0:
        raise RuntimeError(lib.sagev2_get_last_error().decode("utf-8"))
    return (out, lse) if lse is not None else out
