# sagev2

`sagev2/` contains a standalone forward-only reference implementation for integrating FlashMask-style masks into a SageAttention-style quantized attention path.

Current scope:

- Standalone shared library, no PyTorch extension
- Torch-facing Python wrapper through `ctypes`
- Forward-only reference CUDA kernels
- Q/K quantized to signed INT4 values stored in `int8`
- V quantized to FP8 E4M3 bytes with per-channel scales
- FlashMask `startend_row_indices` mask support
- Sample export and standalone runner for file-based accuracy checks

This is a correctness-first implementation. It is intentionally much simpler than upstream SageAttention kernels and should be treated as a reference path for integration, masking semantics, and test infrastructure.

## Build

```bash
cmake -S sagev2 -B sagev2/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build sagev2/build -j
```

Outputs:

- `sagev2/build/libsagev2.so`
- `sagev2/build/sagev2_runner`

## Python

Set `PYTHONPATH` to include `sagev2/python` or import from tests via the provided `conftest.py`.

The Python API will use the shared library when available and otherwise fall back to the pure-Torch reference path.

## Profiling

Two ready-to-run profiling scripts are provided:

- `sagev2/scripts/profile_upstream_sage.py`
- `sagev2/scripts/profile_sagev2.py`

Example environment:

```bash
export PYTHONPATH=$PWD/sagev2/python:$PYTHONPATH
export SAGEV2_LIBRARY_PATH=$PWD/sagev2/build/libsagev2.so
```

Profile upstream SageAttention with `nsys`:

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  -o reports/sage_upstream \
  python sagev2/scripts/profile_upstream_sage.py \
    --batch-size 1 \
    --num-heads 32 \
    --seq-len 4096 \
    --head-dim 128 \
    --quant-gran per_thread
```

Profile the main upstream kernel with `ncu`:

```bash
ncu \
  --target-processes all \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*qk_int8_sv_f8_attn_kernel.*' \
  --launch-skip 10 \
  --launch-count 3 \
  -o reports/sage_upstream_ncu \
  python sagev2/scripts/profile_upstream_sage.py --seq-len 4096
```

Profile `sagev2` with `nsys`:

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  -o reports/sagev2 \
  python sagev2/scripts/profile_sagev2.py \
    --batch-size 1 \
    --num-q-heads 32 \
    --num-kv-heads 8 \
    --seq-len 2048 \
    --head-dim 128 \
    --mask-kind none \
    --backend cuda
```

Profile the standalone kernels with `ncu`:

```bash
ncu \
  --target-processes all \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*attention_forward_kernel.*' \
  --launch-skip 10 \
  --launch-count 3 \
  -o reports/sagev2_attention \
  python sagev2/scripts/profile_sagev2.py --backend cuda
```

```bash
ncu \
  --target-processes all \
  --section LaunchStats \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*quantize_qk_int4_kernel.*|.*quantize_v_fp8_kernel.*' \
  --launch-skip 10 \
  --launch-count 6 \
  -o reports/sagev2_quant \
  python sagev2/scripts/profile_sagev2.py --backend cuda
```
