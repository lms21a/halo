"""Activation checkpointing limited to LFM3 attention projections and attention."""

from functools import wraps

import torch
from torch.utils.checkpoint import checkpoint


def _checkpoint_attention_module(module):
    forward = module.forward

    @wraps(forward)
    def run(*args, **kwargs):
        if not module.training or not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        if kwargs.get("past_key_values") is not None:
            raise ValueError("LFM3 attention checkpointing requires cacheless training")
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)

    module.forward = run


def install_attention_checkpoint(model):
    if model.config.model_type != "lfm3":
        raise ValueError("LFM3 attention checkpointing requires an LFM3 model")
    for layer in model.model.layers:
        if layer.is_attention_layer:
            _checkpoint_attention_module(layer.self_attn)
