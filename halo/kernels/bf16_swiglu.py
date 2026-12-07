"""Fused BF16 SwiGLU with the intermediate rounding of PyTorch SiLU and multiply."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_BLOCK = 512


@triton.jit(do_not_specialize=["size"])
def _product(Gate, Up, Out, Grad, Dgate, Dup, size, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = i < size
    g = tl.load(Gate + i, active, 0).to(tl.float32)
    u = tl.load(Up + i, active, 0).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-g)
    activated = tl.div_rn(g, denominator).to(tl.bfloat16).to(tl.float32)
    if BACKWARD:
        dy = tl.load(Grad + i, active, 0).to(tl.float32)
        da = (dy * u).to(tl.bfloat16).to(tl.float32)
        sigmoid = tl.div_rn(1.0, denominator)
        tl.store(Dgate + i, da * sigmoid * tl.fma(g, 1.0 - sigmoid, 1.0), active)
        tl.store(Dup + i, dy * activated, active)
    else:
        tl.store(Out + i, activated * u, active)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        out = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _product[(triton.cdiv(gate.numel(), _BLOCK),)](
                gate, up, out, None, None, None, gate.numel(), False, _BLOCK
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        if torch.is_grad_enabled():
            return torch.ops.aten.silu_backward(grad * up, gate), grad * torch.nn.functional.silu(gate)
        dgate, dup = torch.empty_like(gate), torch.empty_like(up)
        with torch.cuda.device(gate.device):
            _product[(triton.cdiv(gate.numel(), _BLOCK),)](
                gate, up, None, grad.contiguous(), dgate, dup, gate.numel(), True, _BLOCK
            )
        return dgate, dup


def bf16_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fuse the contiguous BF16 projection outputs. Tensor subclasses retain their own dispatcher."""
    if (
        gate.device.type == "cuda"
        and gate.device == up.device
        and gate.dtype == up.dtype == torch.bfloat16
        and gate.shape == up.shape
        and gate.numel()
        and gate.is_contiguous()
        and up.is_contiguous()
        and not torch.version.hip
        and type(gate) is torch.Tensor
        and type(up) is torch.Tensor
    ):
        return _SwiGLU.apply(gate, up)
    return torch.nn.functional.silu(gate) * up
