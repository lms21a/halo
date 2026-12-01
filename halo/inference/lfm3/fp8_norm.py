"""LFM3 sandwich normalization followed by per-token E4M3 quantization."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from halo.inference.lfm3.operators import sandwich_norm
from halo.inference.lfm3.projections import quantize_rows


@gluon.jit
def _sandwich_fp8(X, POST, RES, PRE, Q, S, SUM, EPS: gl.constexpr):
    row = gl.program_id(0)
    # Match the BF16 sandwich kernel's 2048-wide reduction layout. Letting
    # Triton choose a layout after adding FP8 stores changes reduction order.
    d = gl.arange(0, 2048, layout=gl.BlockedLayout([8], [32], [4], [0]))
    x = gl.load(X + row * 2048 + d).to(gl.float32)
    post = gl.load(POST + d).to(gl.float32)
    x = (x * gl.rsqrt(gl.sum(x * x, 0) / 2048 + EPS)).to(X.dtype.element_ty).to(gl.float32)
    x = (x * post).to(X.dtype.element_ty).to(gl.float32)
    r = gl.load(RES + row * 2048 + d).to(gl.float32)
    x = (x + r).to(X.dtype.element_ty).to(gl.float32)
    gl.store(SUM + row * 2048 + d, x)
    pre = gl.load(PRE + d).to(gl.float32)
    norm = (x * gl.rsqrt(gl.sum(x * x, 0) / 2048 + EPS)).to(X.dtype.element_ty).to(gl.float32)
    value = (norm * pre).to(X.dtype.element_ty).to(gl.float32)
    scale = gl.maximum(gl.max(gl.abs(value), 0) / 448.0, 1.0e-12)
    gl.store(Q + row * 2048 + d, gl.minimum(gl.maximum(value / scale, -448.0), 448.0))
    gl.store(S + row, scale)


def sandwich_norm_fp8(x, post_weight, residual, pre_weight, eps):
    # The fixed layout is validated for LFM3-1.7B. Other model shapes retain
    # their existing reduction and rounding through the unfused path.
    if x.shape[1] != 2048 or x.dtype != torch.bfloat16:
        out, summed = sandwich_norm(x, post_weight, residual, pre_weight, eps)
        values, scales = quantize_rows(out)
        return values, scales, summed
    values = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(x.size(0), device=x.device, dtype=torch.float32)
    summed = torch.empty_like(x)
    _sandwich_fp8[(x.size(0),)](
        x, post_weight, residual, pre_weight, values, scales, summed, eps, num_warps=4, enable_fp_fusion=False
    )
    return values, scales, summed
