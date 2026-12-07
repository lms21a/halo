"""Out-of-place rotary transform for LFM3's BF16 projected queries and keys."""

import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X,
    Y,
    token,
    cos1,
    cos2,
    sin1,
    sin2,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BACKWARD: tl.constexpr,
    UPCAST: tl.constexpr,
):
    heads = tl.arange(0, triton.next_power_of_2(HEADS))
    col = tl.arange(0, D // 2)
    ix = (token * HEADS + heads[:, None]) * D + col[None, :]
    mask = heads[:, None] < HEADS
    a = tl.load(X + ix, mask, other=0).to(tl.float32)
    b = tl.load(X + ix + D // 2, mask, other=0).to(tl.float32)
    if BACKWARD:
        # Each use of q.float() or k.float() in the release casts its gradient back before accumulation.
        lo = (a * cos1).to(tl.bfloat16).to(tl.float32) + (b * sin2).to(tl.bfloat16).to(tl.float32)
        hi = (b * cos2).to(tl.bfloat16).to(tl.float32) - (a * sin1).to(tl.bfloat16).to(tl.float32)
    elif UPCAST:
        lo = a * cos1 - b * sin1
        hi = b * cos2 + a * sin2
    else:
        lo = (a * cos1).to(tl.bfloat16).to(tl.float32) - (b * sin1).to(tl.bfloat16).to(tl.float32)
        hi = (b * cos2).to(tl.bfloat16).to(tl.float32) + (a * sin2).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + ix, lo, mask)
    tl.store(Y + ix + D // 2, hi, mask)


@triton.jit(do_not_specialize=["length"])
def _rope(
    Q,
    K,
    C,
    S,
    OQ,
    OK,
    length,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SHARED: tl.constexpr,
    BACKWARD: tl.constexpr,
    UPCAST: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = token % length if SHARED else token
    off = row * D + tl.arange(0, D // 2)
    c1 = tl.load(C + off).to(tl.float32)
    s1 = tl.load(S + off).to(tl.float32)
    c2 = tl.load(C + off + D // 2).to(tl.float32)
    s2 = tl.load(S + off + D // 2).to(tl.float32)
    _rotate(Q, OQ, token, c1, c2, s1, s2, HQ, D, BACKWARD, UPCAST)
    _rotate(K, OK, token, c1, c2, s1, s2, HK, D, BACKWARD, UPCAST)


def _launch_bthd(q, k, cos, sin, *, backward, upcast):
    q, k = q.contiguous(), k.contiguous()
    b, t, hq, d = q.shape
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    with torch.cuda.device(q.device):
        _rope[(b * t,)](
            q, k, cos, sin, oq, ok, t, hq, k.shape[2], d, cos.shape[0] == 1, backward, upcast, enable_fp_fusion=False
        )
    return oq, ok


def _launch(q, k, cos, sin, *, backward, upcast):
    oq, ok = _launch_bthd(q.transpose(1, 2), k.transpose(1, 2), cos, sin, backward=backward, upcast=upcast)
    return oq.transpose(1, 2), ok.transpose(1, 2)


class _RotaryBTHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, upcast):
        ctx.upcast = upcast
        ctx.save_for_backward(cos, sin)
        return _launch_bthd(q, k, cos, sin, backward=False, upcast=upcast)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            c, s = cos.unsqueeze(2).float(), sin.unsqueeze(2).float()

            def adjoint(d):
                left, right = (d.float() * s).chunk(2, dim=-1)
                return (d.float() * c).to(d.dtype) + torch.cat((right, -left), dim=-1).to(d.dtype)

            return adjoint(dq), adjoint(dk), None, None, None
        dq, dk = _launch_bthd(dq, dk, cos, sin, backward=True, upcast=ctx.upcast)
        return dq, dk, None, None, None


def apply_lfm3_rotary_bthd(q, k, cos, sin, *, upcast=True):
    """Apply LFM3 RoPE directly on contiguous [B, T, H, D] query and key tensors without transposing."""
    return _RotaryBTHD.apply(q, k, cos, sin, upcast)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, upcast):
        ctx.upcast = upcast
        ctx.save_for_backward(cos, sin)
        return _launch(q, k, cos, sin, backward=False, upcast=upcast)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            c, s = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()

            def adjoint(d):
                left, right = (d.float() * s).chunk(2, dim=-1)
                return (d.float() * c).to(d.dtype) + torch.cat((right, -left), dim=-1).to(d.dtype)

            return adjoint(dq), adjoint(dk), None, None, None
        dq, dk = _launch(dq, dk, cos, sin, backward=True, upcast=ctx.upcast)
        return dq, dk, None, None, None


def _supported_heads(q_heads, k_heads, width):
    return 0 < q_heads <= 32 and 0 < k_heads <= 32 and width in (32, 64, 128, 256)


def patch_lfm3_rotary(module, *, upcast):
    """Install the Q/K kernel over the family's own tables, including the identity tail of partial RoPE."""
    original = module.apply_rotary_pos_emb
    if hasattr(original, "_halo_rotary_upcast"):
        return

    @functools.wraps(original)
    def rotary(q, k, cos, sin, unsqueeze_dim=1):
        if (
            unsqueeze_dim == 1
            and q.ndim == k.ndim == 4
            and cos.ndim == 3
            and type(q) is torch.Tensor
            and type(k) is torch.Tensor
            and type(cos) is torch.Tensor
            and type(sin) is torch.Tensor
            and q.is_cuda
            and not torch.version.hip
            and q.device == k.device == cos.device == sin.device
            and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and q.numel()
            and q.shape[0] == k.shape[0]
            and q.shape[2:] == k.shape[2:]
            and _supported_heads(q.shape[1], k.shape[1], q.shape[3])
            and cos.shape == sin.shape
            and cos.shape[1:] == q.shape[2:]
            and cos.shape[0] in (1, q.shape[0])
            and cos.is_contiguous()
            and sin.is_contiguous()
            and not (cos.requires_grad or sin.requires_grad)
        ):
            return _Rotary.apply(q, k, cos, sin, upcast)
        return original(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    rotary._halo_rotary_upcast = upcast
    module.apply_rotary_pos_emb = rotary


def warm_lfm3_rotary(device, q_heads, k_heads, width, *, upcast):
    if not _supported_heads(q_heads, k_heads, width):
        return
    q, k = (
        torch.zeros(2, 3, h, width, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        for h in (q_heads, k_heads)
    )
    for tables in (1, 2):
        cos = torch.ones(tables, 3, width, device=device, dtype=torch.bfloat16)
        sin = torch.zeros_like(cos)
        oq, ok = _Rotary.apply(q, k, cos, sin, upcast)
        torch.autograd.grad((oq, ok), (q, k), (torch.ones_like(oq), torch.ones_like(ok)))
