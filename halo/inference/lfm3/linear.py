"""Small fused inference kernels for LFM3 (no training/autograd state)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemv_kernel(X, W, Y, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BN + tl.arange(0, BN)
    col = tl.arange(0, BK)
    w = tl.load(W + row[:, None] * K + col[None, :], (row[:, None] < N) & (col[None, :] < K), other=0).to(tl.float32)
    x = tl.load(X + col, col < K, other=0).to(tl.float32)
    tl.store(Y + row, tl.sum(w * x[None, :], 1), row < N)


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Use a bandwidth-oriented GEMV for single requests, cuBLAS for batches."""
    if x.size(0) != 1 or weight.size(1) > 16384:
        return F.linear(x, weight)
    rows, width = weight.shape
    output = torch.empty((1, rows), device=x.device, dtype=x.dtype)
    block_rows = 4 if width <= 2048 and rows >= 16384 else 1
    _gemv_kernel[(triton.cdiv(rows, block_rows),)](
        x,
        weight,
        output,
        width,
        rows,
        block_rows,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return output


@triton.jit
def _rms_kernel(X, W, R, Y, SUM, H: tl.constexpr, EPS: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * H + col, col < H, other=0).to(tl.float32)
    if ADD:
        r = tl.load(R + row * H + col, col < H, other=0).to(tl.float32)
        x = (x + r).to(X.dtype.element_ty).to(tl.float32)
        tl.store(SUM + row * H + col, x, col < H)
    var = tl.sum(x * x, 0) / H
    normalized = (x * tl.rsqrt(var + EPS)).to(X.dtype.element_ty).to(tl.float32)
    w = tl.load(W + col, col < H, other=0).to(tl.float32)
    tl.store(Y + row * H + col, normalized * w, col < H)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    output = torch.empty_like(x)
    summed = torch.empty_like(x) if residual is not None else x
    _rms_kernel[(x.numel() // x.size(-1),)](
        x,
        weight,
        residual if residual is not None else x,
        output,
        summed,
        x.size(-1),
        eps,
        residual is not None,
        triton.next_power_of_2(x.size(-1)),
        enable_fp_fusion=False,
    )
    return output, summed


@triton.jit
def _swiglu_kernel(X, Y, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(X + row * 2 * H + col, col < H, other=0).to(tl.float32)
    up = tl.load(X + row * 2 * H + H + col, col < H, other=0).to(tl.float32)
    activated = (gate / (1.0 + tl.exp(-gate))).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * H + col, activated * up, col < H)


def swiglu(x: torch.Tensor) -> torch.Tensor:
    width = x.size(-1) // 2
    output = torch.empty((x.size(0), width), device=x.device, dtype=x.dtype)
    _swiglu_kernel[(x.size(0), triton.cdiv(width, 256))](x, output, width, 256)
    return output
