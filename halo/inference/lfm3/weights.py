"""LFM3 checkpoint geometry and actor-owned packed parameters."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from halo.inference.lfm3.projections import PackedFP8Weight


def _copy_projection(destination, source, *, offset=0):
    if isinstance(destination, torch.Tensor):
        destination[offset : offset + source.size(0)].copy_(source)
    else:
        destination.copy_rows_(source, offset=offset)


@dataclass(frozen=True)
class LFM3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    max_position_embeddings: int = 262144
    norm_eps: float = 1e-5
    conv_kernel_size: int = 7
    conv_bias: bool = False
    sliding_window: int = 256
    eos_token_id: int = 124900
    pad_token_id: int = 124893
    tie_word_embeddings: bool = True
    full_rope_theta: float = 1000000.0
    full_rotary_factor: float = 0.5
    sliding_rope_theta: float = 10000.0
    sliding_rotary_factor: float = 1.0
    full_rope_scaling: float = 1.0
    sliding_rope_scaling: float = 1.0

    @classmethod
    def from_pretrained(cls, path):
        data = json.loads((Path(path) / "config.json").read_text())
        return cls.from_hub_config(data)

    @classmethod
    def from_hub_config(cls, data):
        if data.get("model_type") != "lfm3":
            raise ValueError("Expected an LFM3 checkpoint")
        if data.get("quantization_config"):
            raise ValueError("Load the BF16 LFM3 checkpoint; native FP8 packing is performed on device")
        if not data.get("use_attention_gate", True) or data.get("attention_bias", False):
            raise ValueError("Native LFM3 requires gated attention and bias-free attention projections")
        if data.get("conv_bias", False) or not data.get("use_sandwich_norm", False):
            raise ValueError("Native LFM3 requires bias-free convolutions and sandwich normalization")
        rope = data["rope_parameters"]
        legacy = data.get("auto_map", {}).get("AutoModelForCausalLM") == "modeling_lfm3.Lfm3ForCausalLM"

        def frequencies(kind):
            params = rope[kind]
            rope_type = params.get("rope_type", "default")
            if rope_type not in ("default", "proportional"):
                raise ValueError(f"Unsupported {kind} RoPE type {rope_type!r}")
            # The LiquidAI remote-code checkpoint names its zero-tail layout
            # "default". Native Transformers names this operation "proportional".
            partial = params.get("partial_rotary_factor", 1.0) if legacy or rope_type == "proportional" else 1.0
            scale = params.get("factor", 1.0) if rope_type == "proportional" else 1.0
            return partial, scale

        full_fraction, full_scale = frequencies("full_attention")
        sliding_fraction, sliding_scale = frequencies("sliding_attention")
        keys = (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "norm_eps",
            "sliding_window",
            "eos_token_id",
            "pad_token_id",
        )
        cfg = cls(
            **{k: data[k] for k in keys},
            layer_types=tuple(data["layer_types"]),
            tie_word_embeddings=data.get("tie_word_embeddings", True),
            conv_kernel_size=data["conv_L_cache"],
            full_rope_theta=rope["full_attention"]["rope_theta"],
            full_rotary_factor=full_fraction,
            full_rope_scaling=full_scale,
            sliding_rope_theta=rope["sliding_attention"]["rope_theta"],
            sliding_rotary_factor=sliding_fraction,
            sliding_rope_scaling=sliding_scale,
        )
        cfg.validate()
        return cfg

    def validate(self):
        if (
            min(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.vocab_size,
                self.max_position_embeddings,
            )
            <= 0
        ):
            raise ValueError("LFM3 model dimensions must be positive")
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "conv",
            "full_attention",
            "sliding_attention",
        }:
            raise ValueError("Invalid LFM3 layer types")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Invalid attention head dimensions")
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("Native LFM3 requires hidden_size == num_attention_heads * head_dim")
        if self.conv_kernel_size != 7 or self.sliding_window <= 0:
            raise ValueError("Expected width-7 convolutions and a positive sliding window")
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in (self.pad_token_id, self.eos_token_id)):
            raise ValueError("Native LFM3 requires one valid padding token and one EOS token")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.full_rope_scaling,
                self.sliding_rope_scaling,
                self.full_rope_theta,
                self.sliding_rope_theta,
            )
        ):
            raise ValueError("LFM3 RoPE base frequencies and scaling factors must be finite and positive")
        if self.conv_bias or not 0 < self.full_rotary_factor <= 1 or not 0 < self.sliding_rotary_factor <= 1:
            raise ValueError("Expected bias-free convolutions and rotary factors in (0, 1]")

    def expected_state_shapes(self):
        """Unique Hub parameter keys. A tied head is sent through model.embed_tokens.weight."""
        hidden, mlp = self.hidden_size, self.intermediate_size
        kv = self.num_key_value_heads * self.head_dim
        shapes = {"model.embed_tokens.weight": (self.vocab_size, hidden), "model.embedding_norm.weight": (hidden,)}
        if not self.tie_word_embeddings:
            shapes["lm_head.weight"] = (self.vocab_size, hidden)
        for i, layer_type in enumerate(self.layer_types):
            prefix = f"model.layers.{i}."
            for norm in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
                shapes[prefix + norm + ".weight"] = (hidden,)
            for name, shape in (("w1", (mlp, hidden)), ("w3", (mlp, hidden)), ("w2", (hidden, mlp))):
                shapes[prefix + f"feed_forward.{name}.weight"] = shape
            if layer_type == "conv":
                shapes[prefix + "conv.conv.weight"] = (hidden, 1, self.conv_kernel_size)
                shapes[prefix + "conv.in_proj.weight"] = (3 * hidden, hidden)
                shapes[prefix + "conv.out_proj.weight"] = (hidden, hidden)
            else:
                for name, width in (
                    ("q", hidden),
                    ("k", kv),
                    ("v", kv),
                    ("o", hidden),
                    ("gate", self.num_attention_heads),
                ):
                    shapes[prefix + f"self_attn.{name}_proj.weight"] = (width, hidden)
                for norm in ("q_norm", "k_norm"):
                    shapes[prefix + f"self_attn.{norm}.weight"] = (self.head_dim,)
        return shapes

    def validate_state_dict(self, state):
        shapes = self.expected_state_shapes()
        if self.tie_word_embeddings and "lm_head.weight" in state:
            shapes["lm_head.weight"] = shapes["model.embed_tokens.weight"]
        if shapes.keys() != state.keys():
            missing = sorted(shapes.keys() - state.keys())
            extra = sorted(state.keys() - shapes.keys())
            raise ValueError(f"LFM3 state keys differ. Missing {missing}, unexpected {extra}")
        for name, shape in shapes.items():
            tensor = state[name]
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.device.type == "meta":
                raise ValueError(f"{name} must be a dense materialized tensor")
            if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16) or tensor.shape != shape:
                raise ValueError(
                    f"{name} requires floating weights of shape {shape}, received {tensor.dtype} {tuple(tensor.shape)}"
                )
        if self.tie_word_embeddings and "lm_head.weight" in state:
            head, embed = state["lm_head.weight"], state["model.embed_tokens.weight"]
            if head.device != embed.device or (head.data_ptr() != embed.data_ptr() and not torch.equal(head, embed)):
                raise ValueError("Tied lm_head.weight differs from model.embed_tokens.weight")


@dataclass(frozen=True)
class LFM3AttentionWeights:
    qkv_weight: torch.Tensor | PackedFP8Weight  # Q, K, V, then one output gate per query head
    out_weight: torch.Tensor | PackedFP8Weight
    q_norm_weight: torch.Tensor
    k_norm_weight: torch.Tensor
    cache_index: int
    layer_type: str
    window: int


@dataclass(frozen=True)
class LFM3ConvWeights:
    in_weight: torch.Tensor | PackedFP8Weight
    conv_weight: torch.Tensor
    out_weight: torch.Tensor | PackedFP8Weight
    cache_index: int


@dataclass(frozen=True)
class LFM3LayerWeights:
    operator_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    post_operator_norm_weight: torch.Tensor
    post_ffn_norm_weight: torch.Tensor
    w13_weight: torch.Tensor | PackedFP8Weight
    w2_weight: torch.Tensor | PackedFP8Weight
    attention: LFM3AttentionWeights | None = None
    conv: LFM3ConvWeights | None = None


@dataclass(frozen=True)
class LFM3PackedWeights:
    config: LFM3Config
    embed_tokens: torch.Tensor
    embedding_norm_weight: torch.Tensor
    lm_head_weight: torch.Tensor
    layers: tuple[LFM3LayerWeights, ...]
    device: torch.device
    dtype: torch.dtype

    @property
    def num_attention_layers(self):
        return sum(layer.attention is not None for layer in self.layers)

    @property
    def num_conv_layers(self):
        return sum(layer.conv is not None for layer in self.layers)

    @property
    def fp8_resident(self):
        return bool(self.layers) and not isinstance(self.layers[0].w13_weight, torch.Tensor)

    def with_fp8_projections(self, packs):
        """Transfer projection ownership to FP8 packs, releasing BF16 masters."""

        def packed(weight):
            value = packs[id(weight)]
            value.original = None
            return value

        layers = []
        for layer in self.layers:
            changes = {"w13_weight": packed(layer.w13_weight), "w2_weight": packed(layer.w2_weight)}
            if layer.attention:
                a = layer.attention
                changes["attention"] = replace(a, qkv_weight=packed(a.qkv_weight), out_weight=packed(a.out_weight))
            else:
                c = layer.conv
                changes["conv"] = replace(c, in_weight=packed(c.in_weight), out_weight=packed(c.out_weight))
            layers.append(replace(layer, **changes))
        return replace(self, layers=tuple(layers))

    @torch.no_grad()
    def copy_from_state_dict_(self, state):
        """Publish validated Hub tensors into their existing packed slices."""
        self.embed_tokens.copy_(state["model.embed_tokens.weight"])
        self.embedding_norm_weight.copy_(state["model.embedding_norm.weight"])
        if not self.config.tie_word_embeddings:
            self.lm_head_weight.copy_(state["lm_head.weight"])
        for i, layer in enumerate(self.layers):
            p = f"model.layers.{i}"
            for name in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
                getattr(layer, name + "_weight").copy_(state[p + f".{name}.weight"])
            n = self.config.intermediate_size
            _copy_projection(layer.w13_weight, state[p + ".feed_forward.w1.weight"])
            _copy_projection(layer.w13_weight, state[p + ".feed_forward.w3.weight"], offset=n)
            _copy_projection(layer.w2_weight, state[p + ".feed_forward.w2.weight"])
            if layer.conv:
                c = layer.conv
                _copy_projection(c.in_weight, state[p + ".conv.in_proj.weight"])
                c.conv_weight.copy_(state[p + ".conv.conv.weight"][:, 0])
                _copy_projection(c.out_weight, state[p + ".conv.out_proj.weight"])
            else:
                a = layer.attention
                offset = 0
                for name in ("q", "k", "v", "gate"):
                    source = state[p + f".self_attn.{name}_proj.weight"]
                    _copy_projection(a.qkv_weight, source, offset=offset)
                    offset += source.shape[0]
                _copy_projection(a.out_weight, state[p + ".self_attn.o_proj.weight"])
                a.q_norm_weight.copy_(state[p + ".self_attn.q_norm.weight"])
                a.k_norm_weight.copy_(state[p + ".self_attn.k_norm.weight"])
        return self

    @classmethod
    def from_state_dict(cls, cfg, state, *, device, dtype):
        cfg.validate()
        cfg.validate_state_dict(state)

        def get(key):
            # Actor weights must not change behind captured graphs when an
            # on-device learner updates its parameters before explicit sync.
            return state[key].detach().to(device=device, dtype=dtype, copy=True).contiguous()

        layers = []
        ai = ci = 0
        for i, kind in enumerate(cfg.layer_types):
            p = f"model.layers.{i}"
            common = {
                "operator_norm_weight": get(p + ".operator_norm.weight"),
                "ffn_norm_weight": get(p + ".ffn_norm.weight"),
                "post_operator_norm_weight": get(p + ".post_operator_norm.weight"),
                "post_ffn_norm_weight": get(p + ".post_ffn_norm.weight"),
                "w13_weight": torch.cat([get(p + ".feed_forward.w1.weight"), get(p + ".feed_forward.w3.weight")]),
                "w2_weight": get(p + ".feed_forward.w2.weight"),
            }
            if kind == "conv":
                conv = LFM3ConvWeights(
                    get(p + ".conv.in_proj.weight"),
                    get(p + ".conv.conv.weight")[:, 0].contiguous(),
                    get(p + ".conv.out_proj.weight"),
                    ci,
                )
                layers.append(LFM3LayerWeights(**common, conv=conv))
                ci += 1
            else:
                attn = LFM3AttentionWeights(
                    torch.cat([get(p + f".self_attn.{name}_proj.weight") for name in ("q", "k", "v", "gate")]),
                    get(p + ".self_attn.o_proj.weight"),
                    get(p + ".self_attn.q_norm.weight"),
                    get(p + ".self_attn.k_norm.weight"),
                    ai,
                    kind,
                    cfg.sliding_window if kind == "sliding_attention" else 0,
                )
                layers.append(LFM3LayerWeights(**common, attention=attn))
                ai += 1
        embedding = get("model.embed_tokens.weight")
        head = embedding if cfg.tie_word_embeddings else get("lm_head.weight")
        return cls(cfg, embedding, get("model.embedding_norm.weight"), head, tuple(layers), embedding.device, dtype)
