"""Captured decode graphs over private per-request convolution and KV state."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.nn.functional as F

from halo.inference.lfm3.batching import advance_positions, append_bf16_kv, capture_compact, save_active_logits
from halo.inference.lfm3.bf16 import PackedBF16Weight
from halo.inference.lfm3.cache import DenseCache
from halo.inference.lfm3.compressed_kv import attend, store_kv
from halo.inference.lfm3.linear import linear, rms_norm, swiglu
from halo.inference.lfm3.operators import conv_update, head_gate, prepare_q_and_store_kv, prepare_qkv, sandwich_norm
from halo.inference.lfm3.projections import PackedFP8Weight, projection_config, swiglu_fp8
from halo.inference.lfm3.suffix import SuffixBatch

try:
    from halo.inference.lfm3.fp8_norm import sandwich_norm_fp8
except ImportError:
    # The optional fused FP8 reduction uses Triton Gluon.
    sandwich_norm_fp8 = None
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from halo.inference.lfm3.engine import LFM3Engine


@dataclass
class _DecodeGraph:
    cache: DenseCache
    input_tokens: torch.Tensor
    logits: torch.Tensor
    graph: torch.cuda.CUDAGraph
    active: torch.Tensor | None = None
    compact_graphs: dict = field(default_factory=dict)


class GraphPool:
    """Bounded graph allocations and optional reusable single-lane BF16 matrix packs."""

    def __init__(
        self,
        engine: LFM3Engine,
        *,
        max_graphs: int = 2,
        bf16_weight_packing: bool = True,
        max_prefill_tokens: int = 4096,
        finish_check_interval: int = 32,
        skip_finished_attention: bool = True,
        fp8_mlp: bool = False,
        fp8_kv: bool = False,
        adaptive_batching: bool = False,
        fp8_lm_head: bool = False,
    ):
        if engine.device.type != "cuda" or engine.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("LFM3 CUDA graphs require CUDA and float16 or bfloat16 weights")
        if engine.config.conv_kernel_size not in self.supported_conv_kernel_sizes or engine.config.conv_bias:
            raise ValueError(
                f"Native CUDA graphs require bias-free convolutions of width {self.supported_conv_kernel_sizes}"
            )
        if engine.config.head_dim not in (32, 64, 128, 256):
            raise ValueError("LFM3 CUDA graphs require head_dim in {32, 64, 128, 256}")
        if max_graphs <= 0:
            raise ValueError("max_graphs must be > 0")
        self.engine = engine
        self.max_graphs = max_graphs
        if max_prefill_tokens <= 0:
            raise ValueError("max_prefill_tokens must be positive")
        self.max_prefill_tokens = max_prefill_tokens
        if type(finish_check_interval) is not int or finish_check_interval <= 0:
            raise ValueError("finish_check_interval must be a positive integer")
        self.finish_check_interval = finish_check_interval
        self.skip_finished_attention = bool(skip_finished_attention)
        self.bf16_weight_packing = bf16_weight_packing and engine.dtype == torch.bfloat16
        self.packed_weights = {}
        self.fp8_mlp = bool(fp8_mlp)
        self.fp8_kv = bool(fp8_kv)
        self.adaptive_batching = bool(adaptive_batching)
        self.fp8_lm_head = bool(fp8_lm_head)
        self.fp8_weights = {}
        if self.fp8_mlp and torch.cuda.get_device_capability(engine.device) < (8, 9):
            raise ValueError("Native FP8 MLP requires NVIDIA compute capability 8.9 or later")
        if self.fp8_kv and torch.cuda.get_device_capability(engine.device) < (8, 9):
            raise ValueError("Native FP8 KV cache requires NVIDIA compute capability 8.9 or later")
        if self.fp8_lm_head and torch.cuda.get_device_capability(engine.device) < (8, 9):
            raise ValueError("Native FP8 vocabulary head requires NVIDIA compute capability 8.9 or later")
        self.graphs: OrderedDict[tuple[int, int, bool, tuple[int, int, int] | None], _DecodeGraph] = OrderedDict()
        self._active_session = None
        # Keep one capture stream across graph eviction/clear. Cycling through
        # pooled streams while recapturing from successive rollout workers can
        # deadlock an allocation inside capture once the stream pool wraps.
        self._capture_stream = torch.cuda.Stream(device=engine.device)

    def _prepare_weights(self) -> None:
        if not self.bf16_weight_packing or self.packed_weights:
            return

        matrices = [] if self.fp8_lm_head else [self.engine.weights.lm_head_weight]
        # The MLP and vocabulary matrices dominate decode traffic. Packing
        # smaller operator matrices added residency without a measurable gain.
        if not self.fp8_mlp:
            for layer in self.engine.weights.layers:
                matrices.extend((layer.w13_weight, layer.w2_weight))
        self.packed_weights = {
            id(weight): PackedBF16Weight.from_weight(weight)
            for weight in matrices
            if weight.size(1) % 2 == 0 and weight.size(1) <= 16384
        }

    def _linear(self, x, weight):
        packed = self.packed_weights.get(id(weight)) if x.size(0) == 1 else None
        return packed.linear(x) if packed is not None else linear(x, weight)

    def compute_batch_size(self, maximum, live_count):
        if not self.adaptive_batching or maximum <= 16:
            return maximum
        return min(maximum, max(16, 1 << (live_count - 1).bit_length()))

    def _select_graph(self, entry, live_slots):
        """Select a compute batch; all variants retain the same physical cache."""
        maximum = entry.input_tokens.numel()
        size = self.compute_batch_size(maximum, len(live_slots))
        if size == maximum:
            return entry.graph, maximum
        if size not in entry.compact_graphs:
            entry.compact_graphs[size] = capture_compact(self, entry, size)
        compact = entry.compact_graphs[size]
        compact.set_slots(live_slots)
        return compact.graph, size

    @torch.inference_mode()
    def _get_graph(
        self, batch_size: int, cache_len: int, *, masked: bool = False, repeated_prompt=None
    ) -> _DecodeGraph:
        # Large batches multiply unused cache positions across hundreds of
        # requests. Finer rounding avoids a large allocation jump when one
        # prompt crosses a 128-token boundary.
        alignment = 32 if batch_size >= 64 else 128
        capacity = min(self.engine.max_model_len, ((cache_len + alignment - 1) // alignment) * alignment)
        key = (batch_size, capacity, masked, repeated_prompt)
        if key in self.graphs:
            self.graphs.move_to_end(key)
            return self.graphs[key]
        # Evict before allocating the next cache, limiting peak residency too.
        if len(self.graphs) >= self.max_graphs:
            self.graphs.popitem(last=False)
        self._prepare_fp8_weights()
        if batch_size == 1:
            # Drop an evicted large cache before allocating encoded weights.
            self._prepare_weights()
        elif not any(key[0] == 1 for key in self.graphs):
            # No surviving graph uses these extra single-request copies.
            self.packed_weights.clear()
        cache_options = {"repeated_prompt": repeated_prompt} if repeated_prompt else {}
        cache = self.engine._empty_cache(
            max_slots=batch_size, max_seq_len=capacity, fp8_kv=self.fp8_kv, **cache_options
        )
        tokens = torch.zeros(batch_size, device=self.engine.device, dtype=torch.long)
        active = torch.ones(batch_size, device=self.engine.device, dtype=torch.bool) if masked else None
        # Preserve prefill logits for newly admitted rows while other rows
        # consume pending tokens. The addresses survive every phase change.
        saved_logits = (
            torch.zeros(
                (batch_size, self.engine.config.vocab_size), device=self.engine.device, dtype=self.engine.dtype
            )
            if masked
            else None
        )

        def forward():
            logits = self._forward(cache, tokens) if active is None else self._forward(cache, tokens, active)
            if saved_logits is not None:
                save_active_logits(logits, saved_logits, active)
                return saved_logits
            return logits

        stream = self._capture_stream
        current = torch.cuda.current_stream(self.engine.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # Initialize cuBLAS / FlashAttention and compile Triton before capture.
            for _ in range(2):
                cache.seq_lens.zero_()
                forward()
            cache.seq_lens.zero_()
        current.wait_stream(stream)
        torch.cuda.synchronize(self.engine.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            logits = forward()
        current.wait_stream(stream)
        entry = _DecodeGraph(cache, tokens, logits, graph, active)
        self.graphs[key] = entry
        if batch_size >= 64:
            # Uncaptured warmup scratch is no longer needed. Releasing it here
            # avoids reserving two sets of workspaces at the VRAM limit.
            torch.cuda.empty_cache()
        return entry


class LFM3CUDADecoder(GraphPool):
    supported_conv_kernel_sizes = (7,)

    def __init__(
        self,
        engine,
        *,
        fp8_operators=False,
        fp8_prefill=False,
        fp8_resident=False,
        sliding_kv_cache=False,
        fuse_fp8_norm=False,
        int4_kv=False,
        **kwargs,
    ):
        if fp8_prefill and not (fp8_operators or kwargs.get("fp8_mlp") or kwargs.get("fp8_lm_head")):
            raise ValueError("FP8 prefill requires at least one FP8 projection option")
        self.fp8_operators = fp8_operators
        self.fp8_prefill = bool(fp8_prefill)
        if fp8_resident and not (
            fp8_operators and fp8_prefill and kwargs.get("fp8_mlp") and kwargs.get("fp8_lm_head")
        ):
            raise ValueError("FP8-only actor requires fp8_prefill and all FP8 projection options")
        if int4_kv and kwargs.get("fp8_kv"):
            raise ValueError("Choose one KV cache precision: fp8_kv or int4_kv")
        if fuse_fp8_norm and sandwich_norm_fp8 is None:
            raise ValueError("Fused FP8 sandwich normalization requires Triton Gluon")
        if fuse_fp8_norm and not (fp8_operators or kwargs.get("fp8_mlp") or kwargs.get("fp8_lm_head")):
            raise ValueError("FP8 norm fusion requires at least one FP8 projection option")
        self.fp8_resident = bool(fp8_resident)
        self.sliding_kv_cache = bool(sliding_kv_cache)
        self.int4_kv = bool(int4_kv)
        self.fuse_fp8_norm = bool(fuse_fp8_norm)
        super().__init__(engine, **kwargs)
        self.sm89 = torch.cuda.get_device_capability(engine.device) == (8, 9)
        if (fp8_operators or int4_kv) and torch.cuda.get_device_capability(engine.device) < (8, 9):
            raise ValueError("Native FP8 operators require NVIDIA compute capability 8.9 or later")

    def clear(self):
        if self._active_session is not None:
            self._active_session.close()
        self.graphs.clear()
        self.packed_weights.clear()
        if not self.fp8_resident:
            self.fp8_weights.clear()

    def refresh_weights(self):
        for packed in self.packed_weights.values():
            packed.refresh()
        for packed in self.fp8_weights.values():
            # Resident projections were written directly by copy_from_model_.
            if packed.original is not None:
                packed.refresh()

    def _prepare_fp8_weights(self):
        matrices = (
            [weight for layer in self.engine.weights.layers for weight in (layer.w13_weight, layer.w2_weight)]
            if self.fp8_mlp
            else []
        )
        if self.fp8_lm_head:
            matrices.append(self.engine.weights.lm_head_weight)
        if self.fp8_operators:
            for layer in self.engine.weights.layers:
                op = layer.attention or layer.conv
                matrices.extend((op.qkv_weight, op.out_weight) if layer.attention else (op.in_weight, op.out_weight))
        for weight in matrices:
            if id(weight) not in self.fp8_weights:
                self.fp8_weights[id(weight)] = (
                    weight if isinstance(weight, PackedFP8Weight) else PackedFP8Weight.from_weight(weight)
                )

    def fp8_tiles(self, batch, packed):
        # Long prompts can fill larger output tiles. Small decode batches need
        # more tiles across output channels. Keep the existing K partition boundaries.
        rows, width = packed.shape
        if self.sm89:
            if (rows, width) == (2048, 7680):
                if batch >= 256:
                    return (128, 64, 128, 4, 3, 2)
                if batch <= 64:
                    return (16 if batch <= 16 else 32, 32, 128, 4, 3, 4)
                if batch == 128:
                    return (64, 64, 256, 4, 3, 2)
            if width == 2048:
                if batch >= 1024 and rows in (2048, 3088, 6144, 15360):
                    return (128, 64, 64, 4, 3)
                if batch >= 512 and rows == 6144:
                    return (128, 64, 64, 4, 3)
                if batch >= 256 and rows in (2048, 3088, 6144):
                    return (64, 64, 128, 4, 3)
                if batch == 128 and rows == 6144:
                    return (64, 64, 128, 4, 3)
                if batch == 128 and rows == 3088:
                    return (32, 128, 128, 4, 4)
                if batch == 64 and rows == 2048:
                    return (32, 32, 128, 4, 4)
                if batch <= 32 and rows in (2048, 3088):
                    return (16, 32, 256 if rows == 2048 else 128, 4, 3)
        return projection_config(batch, rows, width)

    def _repeated_prompt(self, repeats, prompt_len, max_new_tokens):
        if (
            (self.fp8_kv or self.int4_kv)
            and self.engine.config.head_dim == 128
            and repeats > 1
            and prompt_len >= max(256, max_new_tokens)
        ):
            # Nearby ragged batches can reuse their graph. Size each private tail
            # independently so even the shortest prompt gets the full output budget.
            prompt_capacity = min(self.engine.max_model_len, (prompt_len + 31) // 32 * 32)
            return repeats, prompt_capacity, (max_new_tokens + 31) // 32 * 32
        return None

    def _project(self, x, weight, *, reference_batch=None):
        packed = self.fp8_weights.get(id(weight))
        if packed is None:
            return self._linear(x, weight)
        rows = x[0].size(0) if isinstance(x, tuple) else x.size(0)
        config = self.fp8_tiles(reference_batch or rows, packed)
        if isinstance(x, tuple):
            return packed.linear_quantized(*x, dtype=self.engine.dtype, config=config)
        return packed.linear(x, config=config)

    def _sandwich_norm(self, out, post, residual, pre, eps, *, fp8_output):
        if self.fuse_fp8_norm and fp8_output:
            values, scales, residual = sandwich_norm_fp8(out, post, residual, pre, eps)
            return (values, scales), residual
        return sandwich_norm(out, post, residual, pre, eps)

    def _attention(self, packed, layer, cache, positions, active, slot_ids, suffix):
        engine = self.engine
        cfg = engine.config
        i = layer.cache_index
        k_cache, v_cache = cache.k_cache[i], cache.v_cache[i]
        args = (
            packed,
            layer.q_norm_weight,
            layer.k_norm_weight,
            *engine._rope_by_type[layer.layer_type],
            positions,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.norm_eps,
        )
        ring = self.sliding_kv_cache and bool(layer.window)
        if (self.fp8_kv or self.int4_kv) and suffix is None:
            storage = (k_cache, v_cache, cache.k_scales[i], cache.v_scales[i])
            shared = None
            if not layer.window and getattr(cache, "prompt_cache", None) is not None:
                shared = (cache.prompt_cache.seq_lens, cache.repeats, cache.prompt_cache.max_seq_len)
            if self.sm89 and cfg.head_dim == 128:
                q = prepare_q_and_store_kv(*args, storage, active, slot_ids, ring, shared)
            else:
                q, k, v = prepare_qkv(*args)
                store_kv(
                    k,
                    v,
                    *storage,
                    positions=positions,
                    active=active,
                    slot_ids=slot_ids,
                    ring=ring,
                    shared_prompt=shared,
                )
            stages = 2
            if (
                self.sm89
                and cfg.head_dim == 128
                and cfg.num_attention_heads == 16
                and cfg.num_key_value_heads == 4
                and not layer.window
                and shared is None
                and slot_ids is None
                and cache.max_seq_len >= 4096
            ):
                if q.size(0) >= 128:
                    stages = 1
                elif self.int4_kv and q.size(0) >= 32:
                    stages = 3
            return attend(
                q,
                *storage,
                positions,
                active=active,
                slot_ids=slot_ids,
                scale=engine._scaling,
                window=layer.window,
                ring=ring,
                logical_capacity=cache.max_seq_len,
                shared_prompt=shared,
                num_stages=stages,
            )

        q, k, v = prepare_qkv(*args)
        if suffix is not None:
            return suffix.attention(q, k, v, cache, layer, scale=engine._scaling, ring=ring)
        append_bf16_kv(k, v, k_cache, v_cache, positions, slot_ids, active, ring=ring)
        return attend(
            q,
            k_cache,
            v_cache,
            None,
            None,
            positions,
            active=active,
            slot_ids=slot_ids,
            scale=engine._scaling,
            window=layer.window,
            ring=ring,
            logical_capacity=cache.max_seq_len,
        )

    def _forward(self, cache, tokens, active=None, *, slot_ids=None, positions=None, suffix=None):
        engine, cfg = self.engine, self.engine.config
        positions = cache.seq_lens if positions is None else positions
        # Packing tokens changes the matrix height. Preserve the serial FP8
        # tile and split-K reductions when the cached history is the same.
        project = self._project if suffix is None else partial(self._project, reference_batch=suffix.reference_batch)
        residual = F.embedding(tokens, engine.weights.embed_tokens)
        op_input, _ = rms_norm(residual, engine.weights.layers[0].operator_norm_weight, cfg.norm_eps)
        for index, layer in enumerate(engine.weights.layers):
            if layer.attention is not None:
                a = layer.attention
                packed = project(op_input, a.qkv_weight)
                attended = self._attention(packed, a, cache, positions, active, slot_ids, suffix)
                gated = head_gate(
                    attended,
                    packed,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    quantize=self.sm89 and self.fp8_operators and cfg.hidden_size == 2048,
                )
                out = project(gated, a.out_weight)
            else:
                c = layer.conv
                bx = project(op_input, c.in_weight)
                state = cache.conv_state[c.cache_index]
                if suffix is None:
                    quantize = self.fp8_operators and cfg.hidden_size == 2048 and state.stride(1) == 1
                    convolved = conv_update(bx, c.conv_weight, state, active, slot_ids, quantize=quantize)
                else:
                    convolved = suffix.convolution(bx, c.conv_weight, state)
                out = project(convolved, c.out_weight)
            ffn_input, residual = self._sandwich_norm(
                out,
                layer.post_operator_norm_weight,
                residual,
                layer.ffn_norm_weight,
                cfg.norm_eps,
                fp8_output=self.fp8_mlp,
            )
            gate_up = project(ffn_input, layer.w13_weight)
            if self.fp8_mlp:
                activated, scales = swiglu_fp8(gate_up)
                out = project((activated, scales), layer.w2_weight)
            else:
                out = self._linear(swiglu(gate_up), layer.w2_weight)
            pre = (
                engine.weights.layers[index + 1].operator_norm_weight
                if index + 1 < len(engine.weights.layers)
                else engine.weights.embedding_norm_weight
            )
            op_input, residual = self._sandwich_norm(
                out,
                layer.post_ffn_norm_weight,
                residual,
                pre,
                cfg.norm_eps,
                fp8_output=self.fp8_operators if index + 1 < len(engine.weights.layers) else self.fp8_lm_head,
            )
        if suffix is not None:
            cache.seq_lens.index_add_(0, suffix.slots, suffix.lengths)
            if not suffix.output_indices.numel():
                return None
            if isinstance(op_input, tuple):
                op_input = tuple(t.index_select(0, suffix.output_indices) for t in op_input)
            else:
                op_input = op_input.index_select(0, suffix.output_indices)
        elif slot_ids is None:
            cache.seq_lens.add_(1 if active is None else active.int())
        else:
            advance_positions(cache.seq_lens, positions, slot_ids, active)
        return project(op_input, engine.weights.lm_head_weight)

    def append_suffix_batch(self, entry, appends, decode_slots, final_slots, reference_batch):
        batch = SuffixBatch(entry.cache, appends, decode_slots, entry.input_tokens, final_slots, reference_batch)
        logits = self._forward(entry.cache, batch.tokens, positions=batch.positions, suffix=batch)
        if logits is not None:
            entry.logits.index_copy_(0, batch.output_slots, logits)
