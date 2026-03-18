from __future__ import annotations

import torch


def flashmask_to_dense_mask(
    startend_row_indices: torch.Tensor | None,
    seqlen_q: int,
    num_q_heads: int,
    seqlen_k: int,
    causal: bool,
    device: torch.device,
) -> torch.Tensor | None:
    if startend_row_indices is None:
      if not causal:
        return None
      row = torch.arange(seqlen_q, device=device).view(1, 1, seqlen_q, 1)
      col = torch.arange(seqlen_k, device=device).view(1, 1, 1, seqlen_k)
      return row < torch.clamp(col - (seqlen_k - seqlen_q), min=0)

    bz, mask_heads, _, bound_num = startend_row_indices.shape
    dense = torch.zeros((bz, mask_heads, seqlen_q, seqlen_k), dtype=torch.bool, device=device)
    has_end = (causal and bound_num == 2) or ((not causal) and bound_num == 4)
    for bi in range(bz):
        for hi in range(mask_heads):
            for k_idx in range(seqlen_k):
                entry = startend_row_indices[bi, hi, k_idx]
                if has_end:
                    dense[bi, hi, entry[0] : entry[1], k_idx] = True
                else:
                    dense[bi, hi, entry[0] :, k_idx] = True
                if causal:
                    dense[bi, hi, : max(0, k_idx - (seqlen_k - seqlen_q)), k_idx] = True
                else:
                    if has_end:
                        dense[bi, hi, entry[2] : entry[3], k_idx] = True
                    else:
                        dense[bi, hi, : entry[1], k_idx] = True
    if num_q_heads % mask_heads != 0:
        raise ValueError("num_q_heads must be divisible by mask head count")
    return dense.repeat_interleave(num_q_heads // mask_heads, dim=1)


def generate_sliding_window_mask(
    batch_size: int,
    seqlen_q: int,
    seqlen_k: int,
    window_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    values = torch.arange(window_size, seqlen_k + window_size, device=device, dtype=torch.int32)
    values = values.clamp(max=seqlen_q).view(1, 1, seqlen_k, 1).repeat(batch_size, 1, 1, 1)
    return values, True


def generate_document_mask(
    batch_size: int,
    seqlen_q: int,
    seqlen_k: int,
    doc_splits: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    down = []
    up = []
    current = 0
    for size in doc_splits:
      current += size
      down.extend([min(current, seqlen_q)] * size)
    current = 0
    for size in doc_splits:
      up.extend([min(current, seqlen_q)] * size)
      current += size
    down_t = torch.tensor(down[:seqlen_k], dtype=torch.int32, device=device).view(1, 1, seqlen_k, 1)
    up_t = torch.tensor(up[:seqlen_k], dtype=torch.int32, device=device).view(1, 1, seqlen_k, 1)
    return torch.cat([down_t, up_t], dim=-1).repeat(batch_size, 1, 1, 1), False
