"""Dense LFM3 training primitives using ATen operators already in the Halo image."""

import torch
import torch.nn.functional as F


class _SwiGLUDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, weight):
        ctx.save_for_backward(gate, up, weight)
        return F.linear(F.silu(gate) * up, weight)

    @staticmethod
    def backward(ctx, grad):
        gate, up, weight = ctx.saved_tensors
        need_gate, need_up, need_weight = ctx.needs_input_grad
        grad_gate = grad_up = grad_weight = None
        # All three inputs already have the dtype of the forward GEMM, including under autocast.
        with torch.autocast(device_type=gate.device.type, enabled=False):
            activated = F.silu(gate) if need_up or need_weight else None
            if need_weight:
                product = (activated * up).reshape(-1, up.shape[-1])
                grad_weight = grad.reshape(-1, grad.shape[-1]).T @ product
                del product
            if need_up or need_gate:
                grad_product = grad @ weight
                if need_up:
                    grad_up = grad_product * activated
                if need_gate:
                    # Round the multiplication in the activation dtype in the same order as ATen autograd.
                    grad_gate = torch.ops.aten.silu_backward(grad_product * up, gate)
        return grad_gate, grad_up, grad_weight


def swiglu_down(gate: torch.Tensor, up: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project SiLU(gate) * up, saving the two projections and recomputing their product for dWeight."""
    return _SwiGLUDown.apply(gate, up, weight)


def causal_depthwise_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    layout: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Causal depthwise convolution of [batch, channels, length]. A packed layout maps real tokens to
    unique positions separated by zero-filled gaps, so one grouped convolution serves every document."""
    batch, channels, length = hidden_states.shape
    values = hidden_states.to(weight.dtype)
    if layout is not None:
        positions, padded_length = layout
        flat = values.transpose(1, 2).reshape(-1, channels)
        padded = values.new_zeros(padded_length, channels)
        padded.index_copy_(0, positions, flat)
        values = padded.T.unsqueeze(0)

    out = F.conv1d(values, weight.unsqueeze(1), bias, padding=weight.shape[1] - 1, groups=channels)
    if layout is None:
        return out[:, :, :length].to(hidden_states.dtype)
    # Selecting only the original tokens drops the gap outputs and their gradients.
    out = out.squeeze(0).T.index_select(0, positions).reshape(batch, length, channels)
    return out.transpose(1, 2).to(hidden_states.dtype)
