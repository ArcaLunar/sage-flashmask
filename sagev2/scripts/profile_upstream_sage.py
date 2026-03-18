from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile upstream SageAttention SM90 kernel")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--head-dim", type=int, choices=[64, 128], default=128)
    parser.add_argument("--quant-gran", choices=["per_warp", "per_thread"], default="per_thread")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--nvtx-range", type=str, default="sage_upstream_forward")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    upstream_root = repo_root / "3rdparty" / "sage-attn"
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))

    try:
        import sageattention._qattn_sm90 as qattn
    except Exception as exc:
        raise RuntimeError(
            "failed to import sageattention._qattn_sm90. Build/install upstream SageAttention first."
        ) from exc

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")

    batch = args.batch_size
    heads = args.num_heads
    seq = args.seq_len
    head_dim = args.head_dim
    is_causal = 1 if args.causal else 0
    qk_quant_gran = 3 if args.quant_gran == "per_thread" else 2
    sm_scale = 1.0 / math.sqrt(head_dim)

    q = torch.randint(-95, 95, (batch, heads, seq, head_dim), dtype=torch.int8, device=device)
    k = torch.randint(-95, 95, (batch, heads, seq, head_dim), dtype=torch.int8, device=device)
    v = torch.randn(batch, heads, head_dim, seq, dtype=torch.float16, device=device).to(torch.float8_e4m3fn)
    o = torch.empty(batch, heads, seq, head_dim, dtype=torch.float16, device=device)

    if args.quant_gran == "per_warp":
        q_scale = torch.randn(batch, heads, seq // 64 * 4, dtype=torch.float32, device=device)
        k_scale = torch.randn(batch, heads, seq // 128, dtype=torch.float32, device=device)
    else:
        q_scale = torch.randn(batch, heads, seq // 64 * 4 * 8, dtype=torch.float32, device=device)
        k_scale = torch.randn(batch, heads, seq // 128 * 4, dtype=torch.float32, device=device)

    kernel = qattn.qk_int8_sv_f8_accum_f32_attn_inst_buf

    print(
        f"[profile_upstream_sage] batch={batch} heads={heads} seq={seq} "
        f"head_dim={head_dim} causal={bool(is_causal)} quant_gran={args.quant_gran}"
    )

    for _ in range(args.warmup):
        kernel(q, k, v, o, q_scale, k_scale, 1, is_causal, qk_quant_gran, sm_scale, 0)
    torch.cuda.synchronize(device)

    torch.cuda.nvtx.range_push(args.nvtx_range)
    for _ in range(args.repeats):
        kernel(q, k, v, o, q_scale, k_scale, 1, is_causal, qk_quant_gran, sm_scale, 0)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
