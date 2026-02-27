import math

import torch

from sage_flashmask.ops import flashmask_attention


def _startend_to_mask(startend_row_indices, seqlen_q, num_heads, causal):
    if startend_row_indices is None:
        return None
    bz, num_head, seqlen_k, bound_num = startend_row_indices.shape
    assert num_heads % num_head == 0
    m = torch.zeros(
        (bz, num_head, seqlen_q, seqlen_k),
        dtype=torch.bool,
        device=startend_row_indices.device,
    )
    has_end = (causal and bound_num == 2) or ((not causal) and bound_num == 4)
    for bi in range(bz):
        for hi in range(num_head):
            for j in range(seqlen_k):
                down_start = int(startend_row_indices[bi, hi, j, 0].item())
                if has_end:
                    down_end = int(startend_row_indices[bi, hi, j, 1].item())
                    m[bi, hi, down_start:down_end, j] = True
                else:
                    m[bi, hi, down_start:, j] = True
                if causal:
                    m[bi, hi, : max(0, j - (seqlen_k - seqlen_q)), j] = True
                else:
                    if has_end:
                        up_start = int(startend_row_indices[bi, hi, j, 2].item())
                        up_end = int(startend_row_indices[bi, hi, j, 3].item())
                        m[bi, hi, up_start:up_end, j] = True
                    else:
                        up_end = int(startend_row_indices[bi, hi, j, 1].item())
                        m[bi, hi, :up_end, j] = True
    m = m.repeat_interleave(num_heads // num_head, dim=1)
    return m


def _reference_attention(q, k, v, startend_row_indices, causal):
    b, s_q, h, d = q.shape
    _, s_k, h_kv, _ = k.shape
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    k = k.repeat_interleave(h // h_kv, dim=1)
    v = v.repeat_interleave(h // h_kv, dim=1)
    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    mask = _startend_to_mask(startend_row_indices, s_q, h, causal)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out.transpose(1, 2)


def test_flashmask_attention_sm89_sm90_shapes():
    if not torch.cuda.is_available():
        return
    cc_major, cc_minor = torch.cuda.get_device_capability()
    if (cc_major, cc_minor) not in [(8, 9), (9, 0)]:
        return

    torch.manual_seed(0)
    b, s_q, s_k, h, h_kv, d = 1, 128, 128, 8, 2, 64
    q = torch.randn((b, s_q, h, d), device="cuda", dtype=torch.float16)
    k = torch.randn((b, s_k, h_kv, d), device="cuda", dtype=torch.float16)
    v = torch.randn((b, s_k, h_kv, d), device="cuda", dtype=torch.float16)

    startend_row_indices = torch.full(
        (b, h_kv, s_k, 1), s_q, device="cuda", dtype=torch.int32
    )
    out = flashmask_attention(
        q, k, v, startend_row_indices=startend_row_indices, is_causal=True
    )
    out_ref = _reference_attention(q, k, v, startend_row_indices, causal=True)

    diff = (out - out_ref).abs().max().item()
    assert diff < 5e-2
