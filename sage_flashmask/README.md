# Sage FlashMask (Torch)

This module provides a Torch CUDA extension that applies FlashMask-style sparse masking to SageAttention-style QK int8 + PV fp8 kernels.

Supported GPU architectures:
- SM89 (Ada Lovelace: RTX 4090/4060)
- SM90 (Hopper)

## Build

```bash
python sage_flashmask/setup.py build_ext --inplace
```

If you want per-thread QK quantization like SageAttention's default, add a per-thread kernel in the fused quantization sources. The current build uses per-block quantization for the `per_thread` option to keep the extension build self-contained.

This builds `sage_flashmask/_flashmask_cuda`.

## Usage

```python
import torch
from sage_flashmask.ops import flashmask_attention

# q, k, v shapes: [B, S, H, D] for tensor_layout="NHD"
q = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.float16)

# startend_row_indices: [B, H_mask, S_k, num_vecs], dtype int32
# Example: causal mask with only a lower-triangular region kept
startend_row_indices = torch.full((1, 2, 128, 1), 128, device="cuda", dtype=torch.int32)

out = flashmask_attention(
    q,
    k,
    v,
    startend_row_indices=startend_row_indices,
    tensor_layout="NHD",
    is_causal=True,
    qk_quant_gran="per_warp",
)
```

Notes:
- `startend_row_indices` follows FlashMask semantics (see `3rdparty/paddle-flashmask/flashmask/tests/generate_startend_row_indices.py`).
- Only forward pass is provided.
