"""Width-seven LFM3 short convolution for packed, long-context learner batches."""

from functools import partial

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from halo.kernels.lfm3 import nvfp4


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


@triton.jit(do_not_specialize=["length"])
def _backward_nvfp4(
    RAW, W, DOC, FILTERED, DY, RQ, RS, CQ, CS, WEIGHT_PARTS, T: tl.constexpr, length, H: tl.constexpr
):
    tb = tl.program_id(0)
    num_tb = tl.num_programs(0)
    c = tl.program_id(1) * 64 + tl.arange(0, 64)
    dw0 = tl.zeros((64,), dtype=tl.float32)
    dw1 = tl.zeros((64,), dtype=tl.float32)
    dw2 = tl.zeros((64,), dtype=tl.float32)
    dw3 = tl.zeros((64,), dtype=tl.float32)
    dw4 = tl.zeros((64,), dtype=tl.float32)
    dw5 = tl.zeros((64,), dtype=tl.float32)
    dw6 = tl.zeros((64,), dtype=tl.float32)
    w0 = tl.load(W + c * 7 + 0).to(tl.float32)
    w1 = tl.load(W + c * 7 + 1).to(tl.float32)
    w2 = tl.load(W + c * 7 + 2).to(tl.float32)
    w3 = tl.load(W + c * 7 + 3).to(tl.float32)
    w4 = tl.load(W + c * 7 + 4).to(tl.float32)
    w5 = tl.load(W + c * 7 + 5).to(tl.float32)
    w6 = tl.load(W + c * 7 + 6).to(tl.float32)
    for t_base in range(tb * 32, T, num_tb * 32):
        ti = t_base + tl.arange(0, 32)
        t = ti.to(tl.int64)
        offset = t[:, None] * (3 * H) + c[None, :]
        b = tl.load(RAW + offset)
        z = tl.load(RAW + offset + 2 * H)
        product = (b * z).to(tl.bfloat16).to(tl.float32)
        doc = tl.load(DOC + t)
        accum = tl.zeros((32, 64), dtype=tl.float32)
        for lag in tl.static_range(7):
            future = t + lag
            same_row = (t % length + lag < length) & (future < T)
            fdoc = tl.load(DOC + future, same_row, other=-1)
            ok = (same_row & (fdoc == doc))[:, None]
            d = tl.load(DY + future[:, None] * H + c[None, :], ok, other=0.0)
            g = tl.load(RAW + future[:, None] * (3 * H) + H + c[None, :], ok, other=0.0)
            dy = (d * g).to(tl.bfloat16).to(tl.float32)
            wk = (
                w6 if lag == 0 else (
                    w5 if lag == 1 else (
                        w4 if lag == 2 else (w3 if lag == 3 else (w2 if lag == 4 else (w1 if lag == 5 else w0)))
                    )
                )
            )
            accum += dy * wk[None, :]
            p = tl.sum(product * dy, 0)
            if lag == 0:
                dw6 += p
            elif lag == 1:
                dw5 += p
            elif lag == 2:
                dw4 += p
            elif lag == 3:
                dw3 += p
            elif lag == 4:
                dw2 += p
            elif lag == 5:
                dw1 += p
            else:
                dw0 += p
        dx = accum.to(tl.bfloat16)
        y = tl.load(FILTERED + t[:, None] * H + c[None, :])
        dy0 = tl.load(DY + t[:, None] * H + c[None, :])
        db = (dx * z).to(tl.float32) * 65536.0
        dg = (dy0 * y).to(tl.float32) * 65536.0
        dz = (dx * b).to(tl.float32) * 65536.0
        nvfp4.pack_tile(db, RQ, RS, ti, c, 3 * H, 32, 64, True)
        nvfp4.pack_tile(tl.trans(db), CQ, CS, c, ti, T, 64, 32, True)
        nvfp4.pack_tile(dg, RQ, RS, ti, c + H, 3 * H, 32, 64, True)
        nvfp4.pack_tile(tl.trans(dg), CQ, CS, c + H, ti, T, 64, 32, True)
        nvfp4.pack_tile(dz, RQ, RS, ti, c + 2 * H, 3 * H, 32, 64, True)
        nvfp4.pack_tile(tl.trans(dz), CQ, CS, c + 2 * H, ti, T, 64, 32, True)
    base = tb * 7 * H + c
    tl.store(WEIGHT_PARTS + base + 0 * H, dw0)
    tl.store(WEIGHT_PARTS + base + 1 * H, dw1)
    tl.store(WEIGHT_PARTS + base + 2 * H, dw2)
    tl.store(WEIGHT_PARTS + base + 3 * H, dw3)
    tl.store(WEIGHT_PARTS + base + 4 * H, dw4)
    tl.store(WEIGHT_PARTS + base + 5 * H, dw5)
    tl.store(WEIGHT_PARTS + base + 6 * H, dw6)


class _NVFP4InProjGatedFilter(torch.autograd.Function):
    """Fused in_proj + gated depthwise filter emitting NVFP4 d_raw directly without a BF16 HBM round-trip."""

    @staticmethod
    def forward(ctx, x, in_weight, conv_weight, docs):
        batch, length, hidden = x.shape
        tokens = batch * length
        flat = x.reshape(tokens, hidden).contiguous()
        xc, sx = nvfp4.pack_transposed(flat)
        raw = F.linear(flat, in_weight).reshape(batch, length, 3 * hidden)
        output = raw.new_empty((batch, length, hidden))
        filtered = torch.empty_like(output)
        _forward[(triton.cdiv(tokens, 16), triton.cdiv(hidden, 128))](
            raw, conv_weight, docs, output, filtered, tokens, length, hidden, 16, 128, num_warps=4
        )
        ctx.save_for_backward(in_weight, conv_weight, docs, raw, filtered, xc, sx)
        ctx.input_shape = x.shape
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        in_weight, conv_weight, docs, raw, filtered, xc, sx = ctx.saved_tensors
        batch, length, hidden = grad.shape
        tokens = batch * length
        ntb = min(tokens // 32, 128)
        parts = grad.new_empty((ntb, 7, hidden), dtype=torch.float32)
        rq, rs = nvfp4.buffers(raw, tokens, 3 * hidden)
        cq, cs = nvfp4.buffers(raw, 3 * hidden, tokens)
        _backward_nvfp4[(ntb, hidden // 64)](
            raw, conv_weight, docs, filtered, grad.contiguous(), rq, rs, cq, cs, parts, tokens, length, hidden,
            num_warps=4,
        )
        dw_conv = parts.sum(0).T.contiguous().reshape_as(conv_weight).to(conv_weight.dtype)
        one, inv_65536, inv_64 = nvfp4.backward_scales(grad.device)
        dx = nvfp4.scaled_product((rq, rs), nvfp4.pack_transposed(in_weight, 64.0), inv_65536, inv_64)
        dw_in = nvfp4.scaled_product((cq, cs), (xc, sx), inv_65536, one)
        return dx.reshape(ctx.input_shape), dw_in, dw_conv, None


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
    if seq_idx is None:
        docs = hidden_states.new_zeros((batch, length), dtype=torch.int32)
    else:
        docs = seq_idx.expand(batch, length).to(torch.int32).contiguous()
    if getattr(conv.in_proj, "_halo_lfm3_nvfp4", False) and (batch * length) % 128 == 0 and hidden % 128 == 0:
        return conv.out_proj(_NVFP4InProjGatedFilter.apply(hidden_states, conv.in_proj.weight, conv.conv.weight, docs))
    raw = conv.in_proj(hidden_states).contiguous()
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
                    if (
                        torch.cuda.get_device_capability(weight.device) == (12, 0)
                        and length % 128 == 0
                        and weight.size(0) % 128 == 0
                        and module.in_proj.weight.is_cuda
                        and module.in_proj.weight.dtype == torch.bfloat16
                        and module.in_proj.weight.requires_grad
                    ):
                        x_w = weight.new_zeros((1, length, weight.size(0)), requires_grad=True)
                        w_in = module.in_proj.weight.detach().requires_grad_()
                        out_nv = _NVFP4InProjGatedFilter.apply(x_w, w_in, probe, docs)
                        torch.autograd.grad(out_nv, (x_w, w_in, probe), torch.ones_like(out_nv))
            warmed.add(key)
        recompute = (index + 1) * checkpoint_layers // depth != index * checkpoint_layers // depth
        module.forward = partial(_training_forward, module, module.forward, lengths, recompute)
