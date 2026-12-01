"""The dense LFM3 learner. The native and Liquid modeling files have different convolution dispatch."""

import functools
import hashlib
import inspect
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as module_hooks
from torch.utils.checkpoint import checkpoint

from halo.kernels.fp32_matmul import to_autocast_dtype
from halo.kernels.lfm3_learner import causal_depthwise_conv, swiglu_down
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.segment_markers import document_boundaries, document_ids
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)
_warned: set[str] = set()

# LiquidAI/LFM3-1.7B, revision 1da06bec6a819da10b54c67e5c90972b46d81871. The remote hook sees
# local snapshots and reloads of exported checkpoints too, so identify the modeling file by content.
_LIQUID_MODELING_SHA256 = "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab"


def apply_lfm3_rotary_config(config) -> None:
    """Translate Liquid's original half-head full-attention RoPE into the pinned native class's spelling."""
    if type(config).__module__ != "transformers.models.lfm3.configuration_lfm3":
        return
    full = config.rope_parameters.get("full_attention")
    remote = (getattr(config, "auto_map", None) or {}).get("AutoModelForCausalLM", "")
    if (
        remote.rsplit("--", 1)[-1] == "modeling_lfm3.Lfm3ForCausalLM"
        and config.architectures == ["Lfm3ForCausalLM"]
        and (config.hidden_size, config.head_dim, config.num_hidden_layers) == (2048, 128, 24)
        and full == {"rope_type": "default", "rope_theta": 1_000_000, "partial_rotary_factor": 0.5}
        and config.rope_parameters.get("sliding_attention") == {"rope_type": "default", "rope_theta": 10_000}
    ):
        config.rope_parameters = {**config.rope_parameters, "full_attention": {**full, "rope_type": "proportional"}}


def _can_project_weight(down: nn.Module) -> bool:
    """Reading a projection's weight bypasses adapters, hooks on the module and tensor-parallel dispatch."""
    return (
        type(down) is nn.Linear
        and down.bias is None
        and type(down.weight) in (torch.Tensor, nn.Parameter)
        and "forward" not in vars(down)
        and not (
            down._forward_pre_hooks
            or down._forward_hooks
            or down._backward_pre_hooks
            or down._backward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_backward_pre_hooks
            or module_hooks._global_backward_hooks
        )
    )


def _patch_mlp(owner: type) -> None:
    original = owner.forward
    if getattr(original, "_halo_lfm3_product", False):
        return
    verify_upstream_parameters(original, ("self", "x"), "LFM3 product recomputation")

    @functools.wraps(original)
    def forward(self, x):
        if not self.training or not torch.is_grad_enabled():
            return original(self, x)
        if not _can_project_weight(self.w2):
            warn_once(
                logger,
                _warned,
                "projection",
                "LFM3 uses its original SwiGLU for an adapted, hooked or sharded down projection.",
            )
            return original(self, x)
        gate, up = self.w1(x), self.w3(x)
        (weight,) = to_autocast_dtype(self.w2.weight)
        if (
            type(gate) is not torch.Tensor
            or type(up) is not torch.Tensor
            or gate.device.type not in ("cpu", "cuda")
            or gate.dtype != up.dtype
            or gate.dtype != weight.dtype
        ):
            warn_once(
                logger, _warned, "activation", "LFM3 uses its original down projection for these activation types."
            )
            return self.w2(F.silu(gate) * up)
        return swiglu_down(gate, up, weight)

    forward._halo_lfm3_product = True
    patch_layer_forward(owner, forward)


def _patch_rmsnorm(owner: type) -> None:
    original = owner.forward
    if getattr(original, "_halo_lfm3_norm", False):
        return
    verify_upstream_parameters(original, ("self", "hidden_states"), "LFM3 RMSNorm recomputation")

    @functools.wraps(original)
    def forward(self, hidden_states):
        if (
            not self.training
            or not torch.is_grad_enabled()
            or hidden_states.dtype not in (torch.bfloat16, torch.float16)
            or not (hidden_states.requires_grad or self.weight.requires_grad)
        ):
            return original(self, hidden_states)
        # The original normalizes in FP32, rounds the normalized result to the input dtype, then multiplies
        # by the weight. Replay it under the original autocast context to keep both rounding points in backward.
        return checkpoint(original, self, hidden_states, use_reentrant=False, preserve_rng_state=False)

    forward._halo_lfm3_norm = True
    patch_layer_forward(owner, forward)


def _conv_layout(boundaries: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Put six zeros between adjacent documents. All positions in a row stay contiguous when it holds one document."""
    batch, length = boundaries.shape
    if length <= 1:
        return None
    within_rows = int(boundaries[:, 1:].sum().item())
    if within_rows == 0:
        return None
    sequence = boundaries.flatten().cumsum(0) - 1
    positions = torch.arange(batch * length, device=boundaries.device) + 6 * sequence
    return positions, batch * length + 6 * (within_rows + batch - 1)


def _marked_boundaries(seq_idx: torch.Tensor, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    if seq_idx.device != device:
        raise ValueError("LFM3 seq_idx and its inputs must be on the same device.")
    if seq_idx.shape == (1, shape[1]):
        seq_idx = seq_idx.expand(shape)
    return document_boundaries(seq_idx, *shape, device)


def _patch_native_convolutions(native) -> None:
    prefill, update = native.causal_conv1d_fn, native.causal_conv1d_update
    verify_upstream_parameters(
        prefill, ("hidden_states", "weight", "bias", "activation", "kwargs"), "LFM3 width-7 prefill"
    )
    verify_upstream_parameters(
        update, ("hidden_states", "conv_state", "weight", "bias", "activation"), "LFM3 width-7 update"
    )
    # The native implementation handles cache shifts, the final slice and optional activation. Its CUDA wrapper
    # calls the width-2..4 extension. Unwrap it only on width 7.
    torch_update = inspect.unwrap(update)

    @functools.wraps(prefill)
    def wide_prefill(hidden_states, weight, bias=None, activation=None, **kwargs):
        if weight.shape[-1] != 7:
            return prefill(hidden_states, weight, bias=bias, activation=activation, **kwargs)
        layout = kwargs.get("lfm3_conv_layout")
        if layout is None and (seq_idx := kwargs.get("seq_idx")) is not None:
            batch, _, length = hidden_states.shape
            layout = _conv_layout(_marked_boundaries(seq_idx, (batch, length), hidden_states.device))
        out = causal_depthwise_conv(hidden_states, weight, bias, layout)
        return out if activation is None else native.ACT2FN[activation](out)

    @functools.wraps(update)
    def wide_update(hidden_states, conv_state, weight, bias=None, activation=None):
        fn = torch_update if weight.shape[-1] == 7 else update
        return fn(hidden_states, conv_state, weight, bias=bias, activation=activation)

    native.causal_conv1d_fn = wide_prefill
    native.causal_conv1d_update = wide_update


def _patch_native_documents(native) -> None:
    original = native.Lfm3Model.forward
    verify_upstream_parameters(
        original,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        "LFM3 packed rows",
    )

    @functools.wraps(original)
    @takes_legacy_cache_names
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        seq_idx = kwargs.get("seq_idx")
        if self.config.conv_L_cache == 7 and (seq_idx is not None or position_ids is not None):
            tokens = input_ids if input_ids is not None else inputs_embeds
            batch, length = tokens.shape[:2]
            explicit = None
            if position_ids is not None:
                expanded = position_ids.expand(batch, length)
                explicit = document_boundaries(document_ids(expanded), batch, length, tokens.device)
                if isinstance(attention_mask, torch.Tensor) and attention_mask.shape == (batch, length):
                    # Left padding repeats position zero. The first real token starts the row's first document.
                    visible = attention_mask.bool()
                    previous_real = visible.cumsum(1) - visible.long()
                    explicit[:, 1:] &= (visible & (previous_real > 0))[:, 1:]
            if seq_idx is None:
                boundaries = explicit
            else:
                kwargs.pop("seq_idx")
                boundaries = _marked_boundaries(seq_idx, (batch, length), tokens.device)
                if explicit is not None and not torch.equal(boundaries, explicit):
                    raise ValueError("LFM3 seq_idx and position_ids mark different packed document boundaries.")
            layout = _conv_layout(boundaries)
            if layout is not None:
                if (
                    cache is not None
                    or use_cache is True
                    or (use_cache is None and self.config.use_cache and not self.training)
                ):
                    raise ValueError("A packed LFM3 row requires use_cache=False and an empty cache argument.")
                if attention_mask is not None:
                    if (
                        not isinstance(attention_mask, torch.Tensor)
                        or attention_mask.ndim != 2
                        or not bool(attention_mask.all())
                    ):
                        raise ValueError("Pass a packed LFM3 row without padding or a precomputed attention mask.")
                    attention_mask = None
                if position_ids is None:
                    positions = torch.arange(length, device=tokens.device)
                    starts = torch.where(boundaries, positions, 0).cummax(dim=1).values
                    position_ids = positions - starts
                kwargs["lfm3_conv_layout"] = layout
                use_cache = False
        return original(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    # A custom attention backend receives only its own kwargs. The layout follows a checkpointed conv through
    # the decoder's normal kwargs and is available again when that layer recomputes during backward.
    original_attention = native.Lfm3Attention.forward

    @functools.wraps(original_attention)
    def attention(self, *args, **kwargs):
        kwargs.pop("lfm3_conv_layout", None)
        return original_attention(self, *args, **kwargs)

    patch_layer_forward(native.Lfm3Model, forward)
    patch_layer_forward(native.Lfm3Attention, attention)


def apply_lfm3_patches() -> None:
    """Install the native width-seven convolution and product-only MLP once, preserving native module objects."""
    # The separately pinned rollout images can import generic loading utilities without a native LFM3 class.
    from transformers.models.lfm3 import modeling_lfm3 as native  # noqa: PLC0415

    if getattr(native.Lfm3MLP.forward, "_halo_lfm3_product", False):
        return
    _patch_native_convolutions(native)
    _patch_native_documents(native)
    _patch_rmsnorm(native.Lfm3RMSNorm)
    _patch_mlp(native.Lfm3MLP)
    logger.info("LFM3 uses ATen width-seven convolution and recomputes narrow RMSNorm and the SwiGLU product.")


def patch_remote_lfm3_learner(module) -> None:
    """Liquid's remote training convolution expands [batch, channels, length, 7] for a packed row."""
    mlp = getattr(module, "Lfm3MLP", None)
    if mlp is None or mlp.__module__ != module.__name__ or getattr(mlp.forward, "_halo_lfm3_product", False):
        return
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != _LIQUID_MODELING_SHA256:
        warn_once(
            logger,
            _warned,
            "remote",
            "LFM3 uses the remote modeling file's own learner on this unrecognized revision.",
        )
        return
    cls = module.Lfm3ShortConv
    original = cls._segmented_conv
    verify_upstream_parameters(original, ("self", "hidden_states", "seq_idx"), "Liquid LFM3 packed convolution")

    @functools.wraps(original)
    def segmented(self, hidden_states, seq_idx):
        if not torch.is_grad_enabled() or self.conv_kernel_size != 7 or hidden_states.shape[-1] != seq_idx.shape[-1]:
            return original(self, hidden_states, seq_idx)
        # Liquid's einsum and grouped convolution accumulate BF16 weight gradients in different orders.
        # Rebuild its masked windows during backward with the original operations and reduction order.
        return checkpoint(original, self, hidden_states, seq_idx, use_reentrant=False, preserve_rng_state=False)

    cls._segmented_conv = segmented
    _patch_rmsnorm(module.Lfm3RMSNorm)
    _patch_mlp(mlp)
    logger.info("Liquid LFM3 recomputes narrow RMSNorm, packed convolution windows and the SwiGLU product.")
