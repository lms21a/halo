"""Block-scaled storage for gradients retained between packed subrows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import rint


@triton.jit
def _store(X, Q, S, N, B: tl.constexpr):
    k = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.load(X + k, k < N, 0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(g), 0) / 127.0, 1e-30)
    tl.store(Q + k, rint(g / scale).to(tl.int8), k < N)
    tl.store(S + tl.program_id(0), scale)


@triton.jit
def _add(X, Q, S, N, B: tl.constexpr):
    k = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.load(X + k, k < N, 0.0).to(tl.float32)
    old = tl.load(Q + k, k < N, 0.0).to(tl.float32) * tl.load(S + tl.program_id(0))
    tl.store(X + k, g + old, k < N)


def stash(model):
    saved = []
    budget = 1024**3
    for p in model.parameters():
        if p.grad is None or budget <= 0:
            continue
        g = p.grad
        assert g.is_contiguous()
        n = g.numel()
        b = 128
        q = torch.empty_like(g, dtype=torch.int8)
        sc = g.new_empty(triton.cdiv(n, b), dtype=torch.float32)
        _store[(sc.numel(),)](g, q, sc, n, b)
        p.grad = None
        saved.append((p, q, sc))
        budget -= n
    return saved


def merge(saved):
    for p, q, sc in saved:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        assert p.grad.is_contiguous()
        _add[(sc.numel(),)](p.grad, q, sc, p.numel(), 128)
