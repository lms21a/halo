"""Joined BF16 query, key, value and output-gate projection for packed LFM3 training."""

import sys
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from halo.kernels.lfm3.ada.rms_norm import lfm3_rms_norm


def _project(attention, x):
    weights = [
        projection.weight for projection in (attention.q_proj, attention.k_proj, attention.v_proj, attention.gate_proj)
    ]
    joined = F.linear(x, torch.cat(weights))
    q, k, v, gate = joined.split([weight.size(0) for weight in weights], dim=-1)
    heads = (*x.shape[:-1], -1, attention.head_dim)
    # Only Q and K have immediate consumers that compact them. FlexAttention saves V.
    return (
        lfm3_rms_norm(
            q.view(heads), attention.q_norm.weight, attention.q_norm.variance_epsilon, fused_rows=True
        ).transpose(1, 2),
        lfm3_rms_norm(
            k.view(heads), attention.k_norm.weight, attention.k_norm.variance_epsilon, fused_rows=True
        ).transpose(1, 2),
        v.contiguous().view(heads).transpose(1, 2),
        gate.contiguous(),
    )


def _forward(
    attention, original, tokens, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs
):
    if not attention.training or not torch.is_grad_enabled() or past_key_values is not None:
        return original(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
    if hidden_states.shape != (1, tokens, attention.q_proj.in_features) or hidden_states.dtype != torch.bfloat16:
        raise ValueError("Joined LFM3 attention requires its warmed BF16 pack shape")
    q, k, v, gate = _project(attention, hidden_states)
    release = sys.modules[type(attention).__module__]
    q, k = release.apply_rotary_pos_emb(q, k, *position_embeddings)
    backend = release.ALL_ATTENTION_FUNCTIONS.get_interface(
        attention.config._attn_implementation, release.eager_attention_forward
    )
    output, scores = backend(
        attention,
        q,
        k,
        v,
        attention_mask,
        dropout=0.0,
        scaling=attention.scaling,
        sliding_window=attention.sliding_window,
        **kwargs,
    )
    gated = (output * gate.sigmoid().unsqueeze(-1)).reshape(*hidden_states.shape[:-1], -1).contiguous()
    return attention.o_proj(gated), scores


def install_joined_attention(model, tokens):
    """Preserve the release parameters and warm the joined product and strided norms before training."""
    warmed = set()
    for layer in model.model.layers:
        if not layer.is_attention_layer:
            continue
        module: nn.Module = layer.self_attn
        projections = (module.q_proj, module.k_proj, module.v_proj, module.gate_proj)
        if module.head_dim != 128 or any(
            type(p) is not nn.Linear
            or p.bias is not None
            or not p.weight.requires_grad
            or not p.weight.is_cuda
            or p.weight.dtype != torch.bfloat16
            for p in projections
        ):
            raise ValueError(
                "Joined LFM3 attention requires trainable bias-free CUDA BF16 projections and width-128 heads"
            )
        weights = tuple(p.weight for p in projections)
        key = (weights[0].device, *(w.shape for w in weights))
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weights[0].device):
                x = weights[0].new_zeros((1, tokens, weights[0].size(1)), requires_grad=True)
                ys = _project(module, x)
                torch.autograd.grad(
                    ys,
                    (x, *weights, module.q_norm.weight, module.k_norm.weight),
                    tuple(torch.zeros_like(y) for y in ys),
                )
            warmed.add(key)
        module.forward = partial(_forward, module, module.forward, tokens)
    if not warmed:
        raise ValueError("Joined LFM3 attention requires at least one attention layer")
