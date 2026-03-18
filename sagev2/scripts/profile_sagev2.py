from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile sagev2 forward path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-q-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, choices=[64, 128], default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--tensor-layout", choices=["HND", "NHD"], default="HND")
    parser.add_argument("--mask-kind", choices=["none", "causal", "sliding", "document"], default="none")
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--backend", choices=["cuda", "reference"], default="cuda")
    parser.add_argument("--nvtx-range", type=str, default="sagev2_forward")
    return parser.parse_args()


def build_inputs(args: argparse.Namespace, device: torch.device):
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    b = args.batch_size
    qh = args.num_q_heads
    kvh = args.num_kv_heads
    s = args.seq_len
    d = args.head_dim

    if args.tensor_layout == "HND":
        q = torch.randn(b, qh, s, d, device=device, dtype=dtype)
        k = torch.randn(b, kvh, s, d, device=device, dtype=dtype)
        v = torch.randn(b, kvh, s, d, device=device, dtype=dtype)
    else:
        q = torch.randn(b, s, qh, d, device=device, dtype=dtype)
        k = torch.randn(b, s, kvh, d, device=device, dtype=dtype)
        v = torch.randn(b, s, kvh, d, device=device, dtype=dtype)
    return q, k, v


def build_mask(args: argparse.Namespace, device: torch.device):
    repo_root = Path(__file__).resolve().parents[2]
    python_root = repo_root / "sagev2" / "python"
    if str(python_root) not in sys.path:
        sys.path.insert(0, str(python_root))

    from sagev2.mask import generate_document_mask, generate_sliding_window_mask

    if args.mask_kind == "none":
        return None, False
    if args.mask_kind == "causal":
        return None, True
    if args.mask_kind == "sliding":
        return generate_sliding_window_mask(args.batch_size, args.seq_len, args.seq_len, args.window_size, device)
    if args.mask_kind == "document":
        splits = [args.seq_len // 4] * 4
        splits[-1] += args.seq_len - sum(splits)
        return generate_document_mask(args.batch_size, args.seq_len, args.seq_len, splits, device)
    raise ValueError(f"unsupported mask_kind: {args.mask_kind}")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    python_root = repo_root / "sagev2" / "python"
    if str(python_root) not in sys.path:
        sys.path.insert(0, str(python_root))

    from sagev2.api import sageattn_qk_int4_pv_fp8

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")

    q, k, v = build_inputs(args, device)
    mask, is_causal = build_mask(args, device)

    print(
        f"[profile_sagev2] batch={args.batch_size} q_heads={args.num_q_heads} "
        f"kv_heads={args.num_kv_heads} seq={args.seq_len} head_dim={args.head_dim} "
        f"layout={args.tensor_layout} mask={args.mask_kind} backend={args.backend}"
    )

    for _ in range(args.warmup):
        sageattn_qk_int4_pv_fp8(
            q,
            k,
            v,
            tensor_layout=args.tensor_layout,
            startend_row_indices=mask,
            is_causal=is_causal,
            backend=args.backend,
        )
    torch.cuda.synchronize(device)

    torch.cuda.nvtx.range_push(args.nvtx_range)
    for _ in range(args.repeats):
        sageattn_qk_int4_pv_fp8(
            q,
            k,
            v,
            tensor_layout=args.tensor_layout,
            startend_row_indices=mask,
            is_causal=is_causal,
            backend=args.backend,
        )
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
