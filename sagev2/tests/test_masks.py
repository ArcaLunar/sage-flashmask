from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sagev2._baseline import sagev2_reference
from sagev2.mask import generate_document_mask, generate_sliding_window_mask


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tensor_layout", ["HND", "NHD"])
@pytest.mark.parametrize("mask_kind", ["none", "causal", "sliding", "document"])
def test_reference_mask_support(tensor_layout: str, mask_kind: str):
    device = torch.device("cuda")
    dtype = torch.float16
    batch, q_heads, kv_heads, qo_len, kv_len, head_dim = 1, 4, 2, 32, 32, 64
    if tensor_layout == "HND":
        q = torch.randn(batch, q_heads, qo_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, kv_heads, kv_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, kv_heads, kv_len, head_dim, device=device, dtype=dtype)
    else:
        q = torch.randn(batch, qo_len, q_heads, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, kv_len, kv_heads, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, kv_len, kv_heads, head_dim, device=device, dtype=dtype)

    mask = None
    is_causal = False
    if mask_kind == "causal":
        is_causal = True
    elif mask_kind == "sliding":
        mask, is_causal = generate_sliding_window_mask(batch, qo_len, kv_len, 8, device)
    elif mask_kind == "document":
        mask, is_causal = generate_document_mask(batch, qo_len, kv_len, [8, 8, 8, 8], device)

    out, lse = sagev2_reference(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        startend_row_indices=mask,
        is_causal=is_causal,
        return_lse=True,
    )
    assert out.shape == q.shape
    assert lse.shape == (batch, q_heads, qo_len)
    assert torch.isfinite(out).all()
