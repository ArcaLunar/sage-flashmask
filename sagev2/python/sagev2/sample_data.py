from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ._baseline import sagev2_reference


def _write_raw(path: Path, tensor: torch.Tensor) -> None:
    path.write_bytes(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def export_sample_case(
    directory: str | Path,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    startend_row_indices: torch.Tensor | None = None,
    is_causal: bool = False,
    sm_scale: float | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    out, lse = sagev2_reference(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        startend_row_indices=startend_row_indices,
        is_causal=is_causal,
        sm_scale=sm_scale,
        return_lse=True,
    )
    _write_raw(directory / "q.bin", q)
    _write_raw(directory / "k.bin", k)
    _write_raw(directory / "v.bin", v)
    _write_raw(directory / "expected_out.bin", out)
    _write_raw(directory / "expected_lse.bin", lse)
    if startend_row_indices is not None:
        (directory / "mask.bin").write_bytes(startend_row_indices.detach().contiguous().cpu().numpy().astype(np.int32).tobytes())

    if tensor_layout == "HND":
        batch, q_heads, qo_len, head_dim = q.shape
        _, kv_heads, kv_len, _ = k.shape
    else:
        batch, qo_len, q_heads, head_dim = q.shape
        _, kv_len, kv_heads, _ = k.shape
    manifest = {
        "batch_size": batch,
        "num_q_heads": q_heads,
        "num_kv_heads": kv_heads,
        "qo_len": qo_len,
        "kv_len": kv_len,
        "head_dim": head_dim,
        "tensor_layout": tensor_layout,
        "dtype": "bf16" if q.dtype == torch.bfloat16 else "fp16",
        "is_causal": int(is_causal),
        "return_lse": 1,
        "mask_num_heads": 0 if startend_row_indices is None else startend_row_indices.shape[1],
        "mask_num_bounds": 0 if startend_row_indices is None else startend_row_indices.shape[-1],
        "sm_scale": sm_scale,
        "q_path": directory / "q.bin",
        "k_path": directory / "k.bin",
        "v_path": directory / "v.bin",
        "mask_path": directory / "mask.bin",
        "out_path": directory / "computed_out.bin",
        "lse_path": directory / "computed_lse.bin",
    }
    manifest_path = directory / "manifest.txt"
    with manifest_path.open("w", encoding="utf-8") as f:
        for key, value in manifest.items():
            f.write(f"{key}={value}\n")
    return manifest_path
