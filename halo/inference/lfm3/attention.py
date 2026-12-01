"""Causal GQA prefill for global and sliding LFM3 layers."""

import torch
import torch.nn.functional as F


def causal_prefill(q, k, v, window):
    """Tile local queries so the temporary mask is bounded by the attention window."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if not window or q.shape[2] <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2)
    chunks = []
    for start in range(0, q.shape[2], window):
        end = min(start + window, q.shape[2])
        left = max(0, start - window + 1)
        relative = (
            torch.arange(start, end, device=q.device)[:, None] - torch.arange(left, end, device=q.device)[None, :]
        )
        attended = F.scaled_dot_product_attention(
            q[:, :, start:end],
            k[:, :, left:end],
            v[:, :, left:end],
            attn_mask=(relative >= 0) & (relative < window),
            enable_gqa=True,
        )
        chunks.append(attended)
    return torch.cat(chunks, dim=2).transpose(1, 2)
