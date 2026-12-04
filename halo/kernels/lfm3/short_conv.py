"""Width-seven LFM3 short convolution for packed, long-context learner batches."""

from functools import partial

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


@triton.jit(do_not_specialize=["length"])
def _forward(RAW, W, DOC, OUTPUT, FILTERED, T, length, H: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    doc = tl.load(DOC + t, t < T, other=-1)
    acc = tl.full((BT, BC), 0.0, tl.float32)
    for k in tl.static_range(7):
        lag = 6 - k
        same_row = (t % length >= lag) & (t < T)
        source_doc = tl.load(DOC + t - lag, same_row, other=-1)
        valid = (same_row & (source_doc == doc))[:, None] & (c[None, :] < H)
        offset = (t[:, None] - lag) * (3 * H) + c[None, :]
        b = tl.load(RAW + offset, valid, other=0.0)
        z = tl.load(RAW + offset + 2 * H, valid, other=0.0)
        product = (b * z).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(W + c * 7 + k, c < H, other=0.0).to(tl.float32)
        acc += product * weight[None, :]
    y = acc.to(tl.bfloat16)
    valid = (t[:, None] < T) & (c[None, :] < H)
    gate = tl.load(RAW + t[:, None] * (3 * H) + H + c[None, :], valid, other=0.0)
    tl.store(OUTPUT + t[:, None] * H + c[None, :], y * gate, valid)
    tl.store(FILTERED + t[:, None] * H + c[None, :], y, valid)


@triton.jit(do_not_specialize=["length"])
def _backward(
    RAW, W, DOC, FILTERED, DY, D_RAW, WEIGHT_PARTS, T, length, H: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (t[:, None] < T) & (c[None, :] < H)
    offset = t[:, None] * (3 * H) + c[None, :]
    b = tl.load(RAW + offset, valid, other=0.0)
    z = tl.load(RAW + offset + 2 * H, valid, other=0.0)
    product = (b * z).to(tl.bfloat16).to(tl.float32)
    accum = tl.full((BT, BC), 0.0, tl.float32)
    doc = tl.load(DOC + t, t < T, other=-1)
    for lag in tl.static_range(7):
        future = t + lag
        same_row = (t % length + lag < length) & (future < T)
        future_doc = tl.load(DOC + future, same_row, other=-1)
        same_sequence = (same_row & (future_doc == doc))[:, None] & (c[None, :] < H)
        d = tl.load(DY + future[:, None] * H + c[None, :], same_sequence, other=0.0)
        gate = tl.load(RAW + future[:, None] * (3 * H) + H + c[None, :], same_sequence, other=0.0)
        dy = (d * gate).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(W + c * 7 + 6 - lag, c < H, other=0.0).to(tl.float32)
        accum += dy * weight[None, :]
        partial = tl.sum(product * dy, 0)
        tl.store(WEIGHT_PARTS + (tl.program_id(0) * 7 + 6 - lag) * H + c, partial, c < H)
    dx = accum.to(tl.bfloat16)
    y = tl.load(FILTERED + t[:, None] * H + c[None, :], valid, other=0.0)
    dy = tl.load(DY + t[:, None] * H + c[None, :], valid, other=0.0)
    tl.store(D_RAW + offset, dx * z, valid)
    tl.store(D_RAW + offset + H, dy * y, valid)
    tl.store(D_RAW + offset + 2 * H, dx * b, valid)


class _GatedFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, docs):
        batch, length, channels = raw.shape
        hidden = channels // 3
        tokens = batch * length
        output = raw.new_empty((batch, length, hidden))
        filtered = torch.empty_like(output)
        grid = (triton.cdiv(tokens, 16), triton.cdiv(hidden, 128))
        _forward[grid](raw, weight, docs, output, filtered, tokens, length, hidden, 16, 128, num_warps=4)
        ctx.save_for_backward(raw, weight, docs, filtered)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        raw, weight, docs, filtered = ctx.saved_tensors
        batch, length, hidden = grad.shape
        tokens = batch * length
        tiles = triton.cdiv(tokens, 16)
        parts = grad.new_empty((tiles, 7, hidden), dtype=torch.float32)
        draw = torch.empty_like(raw)
        _backward[(tiles, triton.cdiv(hidden, 128))](
            raw, weight, docs, filtered, grad.contiguous(), draw, parts, tokens, length, hidden, 16, 128, num_warps=4
        )
        return draw, parts.sum(0).T.contiguous().reshape_as(weight).to(weight.dtype), None


def _training_forward(
    conv, original, tokens, recompute, hidden_states, past_key_values=None, attention_mask=None, seq_idx=None
):
    if not conv.training or past_key_values is not None:
        return original(hidden_states, past_key_values=past_key_values, attention_mask=attention_mask, seq_idx=seq_idx)
    if recompute and torch.is_grad_enabled():
        return checkpoint(_packed_conv, conv, tokens, hidden_states, attention_mask, seq_idx, use_reentrant=False)
    return _packed_conv(conv, tokens, hidden_states, attention_mask, seq_idx)


def _packed_conv(conv, tokens, hidden_states, attention_mask, seq_idx):
    batch, length, hidden = hidden_states.shape
    if batch * length not in tokens or hidden_states.dtype != torch.bfloat16:
        raise ValueError(f"LFM3 gated convolution expects a packed batch of {tokens} BF16 tokens")
    if attention_mask is not None:
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    raw = conv.in_proj(hidden_states).contiguous()
    if seq_idx is None:
        docs = raw.new_zeros((batch, length), dtype=torch.int32)
    else:
        docs = seq_idx.expand(batch, length).to(torch.int32).contiguous()
    return conv.out_proj(_GatedFilter.apply(raw, conv.conv.weight, docs))


def install_short_conv(model, tokens, *, checkpoint_layers=0, additional_lengths=()):
    """Bind the training filter after warming each distinct width. Keep the release cache and evaluation paths."""
    if model.config.model_type != "lfm3" or tokens <= 0:
        raise ValueError("LFM3 gated convolution requires LFM3 and a positive packed token count")
    convs = [layer.conv for layer in model.model.layers if not layer.is_attention_layer]
    if not convs:
        raise ValueError("LFM3 gated convolution requires at least one convolution layer")
    depth = len(convs)
    if not 0 <= checkpoint_layers <= depth:
        raise ValueError(f"lfm3_checkpoint_conv_layers must be between 0 and {depth}")
    lengths = frozenset((tokens, *additional_lengths))
    if any(length <= 0 for length in lengths):
        raise ValueError("LFM3 convolution requires positive packed token counts")
    warmed = set()
    for index, module in enumerate(convs):
        weight = module.conv.weight
        if (
            module.bias
            or weight.shape[1:] != (1, 7)
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            raise ValueError("LFM3 gated convolution requires a contiguous, bias-free width-seven CUDA BF16 filter")
        key = (weight.device, weight.size(0))
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weight.device):
                for length in sorted(lengths):
                    raw = weight.new_zeros((1, length, 3 * weight.size(0)), requires_grad=True)
                    docs = raw.new_zeros((1, length), dtype=torch.int32)
                    probe = weight.detach().requires_grad_()
                    out = _GatedFilter.apply(raw, probe, docs)
                    torch.autograd.grad(out, (raw, probe), torch.ones_like(out))
            warmed.add(key)
        recompute = (index + 1) * checkpoint_layers // depth != index * checkpoint_layers // depth
        module.forward = partial(_training_forward, module, module.forward, lengths, recompute)
