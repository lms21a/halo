"""Clipped, GPU-resident AdamW for the Ada SFT benchmark."""

import torch
import triton
import triton.language as tl
from bitsandbytes.optim import AdamW


@triton.jit
def _adam(
    P,
    G,
    M,
    V,
    SM,
    SV,
    C,
    N,
    LR: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    EPS: tl.constexpr,
    INV1,
    INV2,
    ROWS: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    idx = block[:, None] * B + tl.arange(0, B)[None, :]
    p = tl.load(P + idx, idx < N, 0.0).to(tl.float32)
    g = (tl.load(G + idx, idx < N, 0.0).to(tl.float32) * tl.load(C)).to(tl.bfloat16).to(tl.float32)
    oldm = tl.load(M + idx, idx < N, 0.0).to(tl.float32) * tl.load(SM + block, block * B < N, other=0)[:, None]
    oldv = tl.load(V + idx, idx < N, 0.0).to(tl.float32) * tl.load(SV + block, block * B < N, other=0)[:, None]
    m = B1 * oldm + (1 - B1) * g
    v = B2 * oldv + (1 - B2) * g * g
    p -= LR * m * INV1 / (tl.sqrt(v * INV2) + EPS)
    sm = tl.maximum(tl.max(tl.abs(m), 1) / 448.0, 1e-30)
    sv = tl.maximum(tl.max(v, 1) / 448.0, 1e-30)
    tl.store(P + idx, p, idx < N)
    tl.store(M + idx, tl.clamp(m / sm[:, None], -448.0, 448.0).to(tl.float8e4nv), idx < N)
    tl.store(V + idx, tl.clamp(v / sv[:, None], 0.0, 448.0).to(tl.float8e4nv), idx < N)
    tl.store(SM + block, sm, block * B < N)
    tl.store(SV + block, sv, block * B < N)


class ResidentAdamW(AdamW):
    """Fixed-recipe, nonpaged AdamW with block-scaled E4M3 moments and global norm clipping."""

    @torch.no_grad()
    def clipped_step(self):
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
        gradients = [p.grad for group in self.param_groups for p in group["params"] if p.grad is not None]
        norm = torch.nn.utils.get_total_norm(gradients, 2.0, error_if_nonfinite=True)
        coefficient = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        for gi, group in enumerate(self.param_groups):
            for pi, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                if not self.state[p]:
                    self.init_state(group, p, gi, pi)
                slot = self.state[p]
                if slot["state1"].dtype == torch.float32:
                    p.grad.mul_(coefficient)
                    self.update_step(group, p, gi, pi)
                    continue
                assert p.dtype == torch.bfloat16 and p.is_contiguous() and not group["weight_decay"]
                n = p.numel()
                b1, b2 = group["betas"]
                slot["step"] += 1
                t = slot["step"]
                _adam[(triton.cdiv(n, 2048),)](
                    p,
                    p.grad.contiguous(),
                    slot["state1"].view(torch.float8_e4m3fn),
                    slot["state2"].view(torch.float8_e4m3fn),
                    slot["absmax1"],
                    slot["absmax2"],
                    coefficient,
                    n,
                    group["lr"],
                    b1,
                    b2,
                    group["eps"],
                    1 / (1 - b1**t),
                    1 / (1 - b2**t),
                    8,
                    256,
                )
        torch.cuda.synchronize()
        return norm

    def step(self, closure=None):
        raise RuntimeError("Use clipped_step() to apply the E4M3 moments and clip exactly once")


@torch.no_grad()
def warm_adamw(param, group):
    n = 4096
    p = param.new_zeros(n)
    g = torch.zeros_like(p)
    m = p.new_zeros(n, dtype=torch.float8_e4m3fn)
    v = torch.zeros_like(m)
    sm = p.new_zeros(n // 256, dtype=torch.float32)
    sv = torch.zeros_like(sm)
    coefficient = p.new_ones(1, dtype=torch.float32)
    b1, b2 = group["betas"]
    _adam[(2,)](
        p, g, m, v, sm, sv, coefficient, n, group["lr"], b1, b2, group["eps"], 1 / (1 - b1), 1 / (1 - b2), 8, 256
    )
