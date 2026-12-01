"""LFM3 native prefill, generation, completion scoring and in-place weight publication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

from halo.inference.lfm3.attention import causal_prefill
from halo.inference.lfm3.cache import DenseCache, LFM3HybridCache, PrefixBatch
from halo.inference.lfm3.checkpoint import checkpoint_tensors, model_directory
from halo.inference.lfm3.continuations import PrefixContinuations
from halo.inference.lfm3.generation import generate_batch
from halo.inference.lfm3.graph import LFM3CUDADecoder
from halo.inference.lfm3.prefill import prefill_conv, prefill_norm, prefill_qkv
from halo.inference.lfm3.projections import quantize_rows
from halo.inference.lfm3.session import GenerationSession
from halo.inference.lfm3.weights import LFM3Config, LFM3PackedWeights


def _rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = hidden.dtype
    normalized = hidden.float()
    variance = normalized.pow(2).mean(dim=-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + eps)
    return (normalized.to(input_dtype) * weight).to(input_dtype)


def _resolve_dtype(dtype: str | torch.dtype | None, *, device: torch.device) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None or str(dtype).lower() == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    normalized = str(dtype).strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    try:
        return mapping[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {dtype!r}") from exc


def _prefill_norm(x, weight, eps, residual=None):
    normalized = _rms_norm(x, weight, eps)
    return normalized if residual is None else residual + normalized


def _prefill_qkv(packed, attention, rope, query_heads, kv_heads, eps):
    b, s, _ = packed.shape
    dim = attention.q_norm_weight.numel()
    q, k, v, _ = packed.split((query_heads * dim, kv_heads * dim, kv_heads * dim, query_heads), dim=-1)
    q = _rms_norm(q.reshape(b, s, query_heads, dim), attention.q_norm_weight, eps)
    k = _rms_norm(k.reshape(b, s, kv_heads, dim), attention.k_norm_weight, eps)
    cos, sin = (x[:s].to(packed.dtype)[None, :, None, :].repeat(1, 1, 1, 2).float() for x in rope)

    def rotate(x):
        left, right = x.float().chunk(2, dim=-1)
        return (x.float() * cos + torch.cat((-right, left), dim=-1) * sin).to(packed.dtype)

    return rotate(q), rotate(k), v.reshape(b, s, kv_heads, dim).contiguous()


def causal_prefill_conv(packed, weight, lengths, state):
    hidden, kernel_size = weight.shape
    bp, cp, xp = packed.chunk(3, dim=-1)
    bx = (bp * xp).transpose(1, 2).contiguous()
    convolved = F.conv1d(bx, weight[:, None], padding=kernel_size - 1, groups=hidden)[..., : packed.size(1)]
    offsets = lengths[:, None] - kernel_size + torch.arange(kernel_size, device=packed.device)
    tail = bx.gather(2, offsets.clamp_min(0)[:, None, :].expand(-1, hidden, -1))
    state.copy_(tail * (offsets >= 0)[:, None, :])
    return cp * convolved.transpose(1, 2)


class LFM3Engine:
    """Token-level actor for an LFM3 checkpoint. Each engine owns its weight storage."""

    def __init__(
        self,
        weights: LFM3PackedWeights,
        *,
        max_model_len: int | None = None,
    ) -> None:
        self.weights = weights
        self.config = weights.config
        self.device = weights.device
        self.dtype = weights.dtype
        default_len = min(int(self.config.max_position_embeddings), 32768)
        self.max_model_len = int(default_len if max_model_len is None else max_model_len)
        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be > 0")
        if self.max_model_len > int(self.config.max_position_embeddings):
            raise ValueError("max_model_len cannot exceed config.max_position_embeddings")
        self._num_query_heads = int(self.config.num_attention_heads)
        self._num_kv_heads = int(self.config.num_key_value_heads)
        self._head_dim = int(self.config.head_dim)
        self._scaling = self._head_dim**-0.5
        self._weights_valid = True
        self.weight_version = 0
        self._prefix_reuse = None
        self._serving_width = None
        self._quantized_serving_cache = None
        self._cuda_decoder = None
        self._build_rope_cache()

    @classmethod
    def from_pretrained(
        cls, model_dir, *, revision=None, device="cuda", dtype="bfloat16", max_model_len=None, graph_options=None
    ):
        directory = model_directory(model_dir, revision)
        config = LFM3Config.from_pretrained(directory)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        weights = LFM3PackedWeights.from_state_dict(
            config, checkpoint_tensors(directory), device=device, dtype=_resolve_dtype(dtype, device=device)
        )
        actor = cls(weights, max_model_len=max_model_len)
        if device.type == "cuda":
            actor.enable_cuda_graphs(**(graph_options or {}))
        elif graph_options:
            raise ValueError("CUDA graph options require a CUDA device")
        return actor

    @property
    def serving_prefix_hits(self):
        return self._prefix_reuse.hits if self._prefix_reuse is not None else 0

    def clear_prefix_cache(self):
        """Drop parked tool continuations before an explicit server flush or a new policy."""
        if self._prefix_reuse is None:
            return 0
        count = len(self._prefix_reuse.handles)
        self._prefix_reuse.invalidate()
        return count

    def expected_state_shapes(self):
        return self.config.expected_state_shapes()

    @torch.inference_mode()
    def sync_from_state_dict(self, state: Mapping[str, torch.Tensor]):
        """Publish one complete policy while generation is paused. Graph addresses remain valid.

        A failed device copy closes the inference path until a complete retry succeeds.
        """
        decoder = self._cuda_decoder
        internal = self._prefix_reuse.session if self._prefix_reuse is not None else None
        if decoder is not None and decoder._active_session is not None and decoder._active_session is not internal:
            raise RuntimeError("Close the native generation session before synchronizing weights")
        self.config.validate_state_dict(state)
        self.clear_prefix_cache()
        self._weights_valid = False
        self.weights.copy_from_state_dict_(state)
        if decoder is not None:
            decoder.refresh_weights()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._weights_valid = True
        self.weight_version += 1
        return self.weight_version

    def _require_valid_weights(self):
        if not self._weights_valid:
            raise RuntimeError("The last native actor weight publication failed; republish the complete policy")

    generate_batch = generate_batch

    def warmup(self, *, batch_size: int, prompt_len: int, max_new_tokens: int):
        """Run the configured prefill and at least one decode through the server's requested shape."""
        if min(batch_size, prompt_len, max_new_tokens) <= 0 or prompt_len + max_new_tokens > self.max_model_len:
            raise ValueError("Invalid native actor warmup shape")
        self.generate_batch(
            [[self.config.pad_token_id] * prompt_len for _ in range(batch_size)],
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            seed=0,
            ignore_eos=True,
        )

    @torch.inference_mode()
    def prepare_serving(self, *, max_batch_size: int, reuse_prefixes: bool = False):
        """Reserve one full-context decode graph and warm every quantized prefill/score shape before accepting work."""
        if self._prefix_reuse is not None:
            self._prefix_reuse.close()
            self._prefix_reuse = None
        decoder = self._cuda_decoder
        if decoder is None or type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("prepare_serving requires a positive width and a CUDA decoder")
        if self.max_model_len < 2 or decoder.adaptive_batching or decoder._active_session is not None:
            raise ValueError(
                "Fixed serving requires at least two context positions, fixed decode width and no active session"
            )
        if reuse_prefixes:
            decoder.max_graphs = max(2, decoder.max_graphs)
        self._serving_width = max_batch_size
        self._quantized_serving_cache = None
        try:
            entry = decoder._get_graph(max_batch_size, self.max_model_len, masked=False)
            if decoder.fp8_prefill or decoder.fp8_kv or decoder.int4_kv:
                # FP8 GEMM specializes on matrix height. Compressed KV stores
                # specialize on prompt length/strides. A single-row power-of-two
                # bucket spans all requests up to the declared context limit.
                self._quantized_serving_cache = entry.cache
                width = 1
                while True:
                    capacity = min(width, self.max_model_len)
                    self._serving_prompt(0, [self.config.pad_token_id] * capacity)
                    if capacity <= 128:
                        hidden = torch.zeros((capacity, self.config.hidden_size), device=self.device, dtype=self.dtype)
                        self._completion_logits(hidden)
                    if capacity == self.max_model_len:
                        break
                    width *= 2
            # A request with filters or top-logprobs uses a float32 sampler
            # input. A full-support request samples the native output dtype.
            tokens = min(2, self.max_model_len - 1)
            prompts = [[self.config.pad_token_id]] * max_batch_size
            for k in (0, min(2, self.config.vocab_size)):
                self.generate_batch(prompts, max_new_tokens=tokens, seed=0, top_logprobs=k, ignore_eos=True)
            if reuse_prefixes:
                self._prefix_reuse = PrefixContinuations(decoder, max_batch_size)
                self.generate_batch(prompts, max_new_tokens=tokens, seed=0, ignore_eos=True)
                self._prefix_reuse.invalidate()
        except Exception:
            if self._prefix_reuse is not None:
                self._prefix_reuse.close()
                self._prefix_reuse = None
            self._quantized_serving_cache = None
            self._serving_width = None
            raise

    def _serving_prompt(self, slot, tokens, *, hidden=False, cache=None):
        length = len(tokens)
        capacity = min(1 << (length - 1).bit_length(), self.max_model_len)
        ids = torch.full((1, capacity), self.config.pad_token_id, device=self.device, dtype=torch.long)
        ids[0, :length] = torch.as_tensor(tokens, device=self.device)
        lengths = torch.tensor([length], dtype=torch.int32, device=self.device)
        return self._prefill_equal_length_prompts(
            (self._quantized_serving_cache if cache is None else cache).rows(slot, slot + 1),
            ids,
            prompt_lengths=lengths,
            return_hidden=hidden,
        )

    def _score_serving(self, prompts, completions, head_chunk_size):
        results = []
        chunk = min(128, head_chunk_size)
        for prompt, completion in zip(prompts, completions, strict=True):
            hidden = self._serving_prompt(0, [*prompt, *completion], hidden=True)[0]
            states = hidden[len(prompt) - 1 : len(prompt) + len(completion) - 1]
            outputs = []
            for offset in range(0, len(completion), chunk):
                selected = states[offset : offset + chunk]
                size = selected.size(0)
                capacity = min(1 << (size - 1).bit_length(), self.max_model_len)
                padded = F.pad(selected, (0, 0, 0, capacity - size))
                logits = self._completion_logits(padded)[:size].float()
                targets = torch.tensor(completion[offset : offset + size], device=self.device)
                outputs.append(logits.gather(1, targets[:, None]).flatten() - torch.logsumexp(logits, dim=1))
            results.append(torch.cat(outputs).tolist())
        return results

    def release_inference_buffers(self) -> None:
        """Free completed-session caches and graphs, retaining the actor weights."""
        if self._prefix_reuse is not None:
            self._prefix_reuse.close()
            self._prefix_reuse = None
        decoder = self._cuda_decoder
        if decoder is None:
            return
        if decoder._active_session is not None:
            raise RuntimeError("Close the native generation session before releasing inference buffers")
        if not (decoder.graphs or decoder.packed_weights or decoder.fp8_weights):
            return
        torch.cuda.synchronize(self.device)
        decoder.clear()
        self._serving_width = None
        self._quantized_serving_cache = None
        torch.cuda.empty_cache()

    def generation_session(
        self,
        *,
        max_batch_size: int,
        max_new_tokens: int,
        cache_len: int | None = None,
        behavior_topk: int = 0,
        behavior_samples: int = 0,
    ):
        """Reserve reusable native CUDA state for continuation and slot refill."""
        self._require_valid_weights()
        if self._serving_width is not None:
            raise RuntimeError("Release the reserved serving graph before opening a continuation session")
        if self._cuda_decoder is None:
            raise RuntimeError("generation_session requires enable_cuda_graphs()")
        return GenerationSession(
            self._cuda_decoder,
            max_batch_size=max_batch_size,
            max_new_tokens=max_new_tokens,
            cache_len=cache_len,
            behavior_topk=behavior_topk,
            behavior_samples=behavior_samples,
        )

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        max_cache_len: int | None = None,
        cache: DenseCache | None = None,
        max_prefill_tokens: int | None = None,
        logits_buffer: torch.Tensor | None = None,
    ) -> PrefixBatch:
        self._require_valid_weights()
        input_ids = input_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        cu_seqlens = cu_seqlens.to(device=self.device, dtype=torch.long).reshape(-1)
        if cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must contain at least [0, total_tokens]")
        if int(cu_seqlens[0].item()) != 0:
            raise ValueError("cu_seqlens must start at 0")
        if int(cu_seqlens[-1].item()) != int(input_ids.numel()):
            raise ValueError("cu_seqlens[-1] must equal input_ids.numel()")
        prompt_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if torch.any(prompt_lengths <= 0):
            raise ValueError("empty prompts are not supported")
        if int(prompt_lengths.max().item()) > int(max_seqlen):
            raise ValueError("max_seqlen is smaller than at least one prompt")

        num_prompts = int(prompt_lengths.numel())
        cache_len = int(max_cache_len or max_seqlen)
        if cache is None:
            cache = self._empty_cache(max_slots=num_prompts, max_seq_len=cache_len)
        elif cache.max_slots != num_prompts or cache.max_seq_len < cache_len:
            raise ValueError("destination cache does not fit the prompt batch")
        if max_prefill_tokens is not None and max_prefill_tokens <= 0:
            raise ValueError("max_prefill_tokens must be positive")
        logits_shape = (num_prompts, self.config.vocab_size)
        if logits_buffer is None:
            next_logits = torch.empty(logits_shape, device=self.device, dtype=self.dtype)
        else:
            if (
                logits_buffer.shape != logits_shape
                or logits_buffer.dtype != self.dtype
                or logits_buffer.device != self.weights.embed_tokens.device
            ):
                raise ValueError("logits buffer must match the prompt batch, vocabulary, device, and model dtype")
            next_logits = logits_buffer

        if max_prefill_tokens is not None and num_prompts > 1:
            lengths_cpu = prompt_lengths.tolist()
            start = 0
            while start < num_prompts:
                end, padded_length = start, 0
                while end < num_prompts:
                    candidate = max(padded_length, lengths_cpu[end])
                    if end > start and (end - start + 1) * candidate > max_prefill_tokens:
                        break
                    padded_length = candidate
                    end += 1
                chunk_cache = cache.rows(start, end)
                lengths = prompt_lengths[start:end]
                offsets = torch.arange(padded_length, device=self.device)[None, :]
                indices = cu_seqlens[start:end, None] + offsets
                padded = input_ids[indices.clamp_max(input_ids.numel() - 1)]
                padded = torch.where(offsets < lengths[:, None], padded, 0)
                logits = self._prefill_equal_length_prompts(chunk_cache, padded, prompt_lengths=lengths)
                next_logits[start:end].copy_(logits)
                start = end
        elif num_prompts > 1 and bool(torch.all(prompt_lengths == prompt_lengths[0]).item()):
            logits = self._prefill_equal_length_prompts(
                cache,
                input_ids.view(num_prompts, int(prompt_lengths[0].item())),
            )
            next_logits.copy_(logits)
        else:
            for prompt_idx in range(num_prompts):
                start = int(cu_seqlens[prompt_idx].item())
                end = int(cu_seqlens[prompt_idx + 1].item())
                logits = self._prefill_prompt(cache, prompt_idx, input_ids[start:end])
                next_logits[prompt_idx].copy_(logits[0])

        return PrefixBatch(
            cache=cache,
            next_token_logits=next_logits,
            prompt_lengths=prompt_lengths.to(dtype=torch.int32),
            input_ids=input_ids,
        )

    @torch.inference_mode()
    def score_completions(
        self,
        prompts: Sequence[Sequence[int]],
        completions: Sequence[Sequence[int]],
        *,
        max_prefill_tokens: int = 4096,
        head_chunk_size: int = 256,
    ) -> list[list[float]]:
        """Raw, untempered completion log probabilities using native prefill.

        Includes every supplied completion token (including EOS), excludes the
        prompt, and does not consume sampling RNG or modify session caches.
        The chunked head avoids sequence-by-vocabulary logit allocations.
        """
        self._require_valid_weights()
        if len(prompts) != len(completions):
            raise ValueError("prompts and completions must have equal lengths")
        if max_prefill_tokens <= 0 or head_chunk_size <= 0:
            raise ValueError("scoring chunk sizes must be positive")
        sequences = [list(p) + list(c) for p, c in zip(prompts, completions, strict=False)]
        if any(not p or not c for p, c in zip(prompts, completions, strict=False)):
            raise ValueError("scoring requires nonempty prompts and completions")
        if any(len(s) > self.max_model_len for s in sequences):
            raise ValueError("scored sequence exceeds max_model_len")
        if self._quantized_serving_cache is not None:
            return self._score_serving(prompts, completions, head_chunk_size)
        result: list[list[float]] = [[] for _ in sequences]
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and (end + 1 - start) * len(sequences[order[end]]) <= max_prefill_tokens:
                end += 1
            indices = order[start:end]
            length = max(len(sequences[i]) for i in indices)
            ids = torch.zeros((len(indices), length), device=self.device, dtype=torch.long)
            for row, i in enumerate(indices):
                ids[row, : len(sequences[i])] = torch.tensor(sequences[i], device=self.device)
            lengths = torch.tensor([len(sequences[i]) for i in indices], device=self.device, dtype=torch.int32)
            cache = self._empty_cache(max_slots=len(indices), max_seq_len=length)
            hidden = self._prefill_equal_length_prompts(cache, ids, prompt_lengths=lengths, return_hidden=True)
            selected = torch.cat(
                [hidden[row, len(prompts[i]) - 1 : len(sequences[i]) - 1] for row, i in enumerate(indices)]
            )
            targets = torch.tensor([t for i in indices for t in completions[i]], device=self.device, dtype=torch.long)
            logps = []
            for offset in range(0, len(targets), head_chunk_size):
                logits = self._completion_logits(selected[offset : offset + head_chunk_size]).float()
                target = targets[offset : offset + head_chunk_size]
                logps.append(logits.gather(1, target[:, None]).squeeze(1) - torch.logsumexp(logits, dim=-1))
            flat = torch.cat(logps).cpu().tolist()
            cursor = 0
            for i in indices:
                size = len(completions[i])
                result[i] = flat[cursor : cursor + size]
                cursor += size
            del cache, hidden, selected, logits
            start = end
        return result

    def _dense_conv_state(self, max_slots):
        return torch.zeros(
            (self.weights.num_conv_layers, max_slots, self.config.hidden_size, self.config.conv_kernel_size),
            device=self.device,
            dtype=self.dtype,
        )

    def _dense_cache(self, *, max_slots: int, max_seq_len: int, fp8_kv: bool = False) -> DenseCache:
        if max_slots <= 0:
            raise ValueError("max_slots must be > 0")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be > 0")
        if max_seq_len > self.max_model_len:
            raise ValueError(f"max_seq_len={max_seq_len} exceeds engine max_model_len={self.max_model_len}")

        if fp8_kv:
            # Keep each head's compressed history contiguous. The logical
            # [layers, batch, tokens, heads, dim] view preserves prefill APIs.
            shape = (self.weights.num_attention_layers, max_slots, self._num_kv_heads, max_seq_len)
            return DenseCache(
                torch.zeros((*shape, self._head_dim), device=self.device, dtype=torch.float8_e4m3fn).permute(
                    0, 1, 3, 2, 4
                ),
                torch.zeros((*shape, self._head_dim), device=self.device, dtype=torch.float8_e4m3fn).permute(
                    0, 1, 3, 2, 4
                ),
                self._new_conv_state(max_slots),
                torch.zeros(max_slots, device=self.device, dtype=torch.int32),
                torch.zeros(shape, device=self.device, dtype=torch.float32).permute(0, 1, 3, 2),
                torch.zeros(shape, device=self.device, dtype=torch.float32).permute(0, 1, 3, 2),
            )

        return DenseCache(
            k_cache=torch.zeros(
                (
                    self.weights.num_attention_layers,
                    max_slots,
                    max_seq_len,
                    self._num_kv_heads,
                    self._head_dim,
                ),
                device=self.device,
                dtype=self.dtype,
            ),
            v_cache=torch.zeros(
                (
                    self.weights.num_attention_layers,
                    max_slots,
                    max_seq_len,
                    self._num_kv_heads,
                    self._head_dim,
                ),
                device=self.device,
                dtype=self.dtype,
            ),
            conv_state=self._new_conv_state(max_slots),
            seq_lens=torch.zeros(max_slots, device=self.device, dtype=torch.int32),
        )

    def _build_rope_cache(self):
        self._rope_by_type = {}
        for kind, theta, factor, scaling in (
            (
                "full_attention",
                self.config.full_rope_theta,
                self.config.full_rotary_factor,
                self.config.full_rope_scaling,
            ),
            (
                "sliding_attention",
                self.config.sliding_rope_theta,
                self.config.sliding_rotary_factor,
                self.config.sliding_rope_scaling,
            ),
        ):
            # Keep the full-head frequency progression; zero frequencies in the tail.
            exponents = torch.arange(0, self._head_dim, 2, device=self.device, dtype=torch.float32) / self._head_dim
            inv = (1.0 / (theta**exponents)) / scaling
            inv[int(factor * self._head_dim) // 2 :] = 0
            angles = torch.arange(self.max_model_len, device=self.device, dtype=torch.float32)[:, None] * inv
            self._rope_by_type[kind] = (angles.cos(), angles.sin())

    def enable_cuda_graphs(
        self,
        *,
        max_graphs=1,
        bf16_weight_packing=False,
        max_prefill_tokens=4096,
        fp8_mlp=False,
        fp8_kv=False,
        adaptive_batching=False,
        fp8_lm_head=False,
        fp8_operators=False,
        fp8_prefill=False,
        fp8_resident=False,
        sliding_kv_cache=False,
        fuse_fp8_norm=False,
        int4_kv=False,
    ):
        if self._prefix_reuse is not None:
            self._prefix_reuse.close()
            self._prefix_reuse = None
        if self._cuda_decoder is not None and self._cuda_decoder._active_session is not None:
            raise RuntimeError("Close the native generation session before reconfiguring the decoder")
        if self.weights.fp8_resident and not fp8_resident:
            raise ValueError("FP8-only actor requires fp8_resident=True; reload the checkpoint for BF16 weights")
        # Validate the replacement before releasing the existing decoder.
        decoder = LFM3CUDADecoder(
            self,
            max_graphs=max_graphs,
            bf16_weight_packing=bf16_weight_packing,
            max_prefill_tokens=max_prefill_tokens,
            fp8_mlp=fp8_mlp,
            fp8_kv=fp8_kv,
            adaptive_batching=adaptive_batching,
            fp8_lm_head=fp8_lm_head,
            fp8_operators=fp8_operators,
            fp8_prefill=fp8_prefill,
            fp8_resident=fp8_resident,
            sliding_kv_cache=sliding_kv_cache,
            fuse_fp8_norm=fuse_fp8_norm,
            int4_kv=int4_kv,
        )
        if fp8_resident:
            decoder._prepare_fp8_weights()
            if not self.weights.fp8_resident:
                self.weights = self.weights.with_fp8_projections(decoder.fp8_weights)
                head = self.weights.lm_head_weight
                decoder.fp8_weights = {id(head): decoder.fp8_weights[id(head)]}
                decoder._prepare_fp8_weights()
        if self._cuda_decoder is not None:
            self._cuda_decoder.clear()
        self._serving_width = None
        self._quantized_serving_cache = None
        self._cuda_decoder = decoder

    def _prefill_prompt(self, cache, slot_idx, input_ids):
        return self._prefill_equal_length_prompts(cache.rows(slot_idx, slot_idx + 1), input_ids.reshape(1, -1))

    def _new_conv_state(self, max_slots):
        if self._cuda_decoder is not None and self._cuda_decoder.sm89 and max_slots >= 16:
            # A warp reads successive channels of the same tap during batched decode.
            return torch.zeros(
                (self.weights.num_conv_layers, max_slots, self.config.conv_kernel_size, self.config.hidden_size),
                device=self.device,
                dtype=self.dtype,
            ).transpose(2, 3)
        return self._dense_conv_state(max_slots)

    def _empty_cache(self, *, max_slots, max_seq_len, fp8_kv=None, repeated_prompt=None):
        if fp8_kv is None:
            fp8_kv = self._cuda_decoder is not None and self._cuda_decoder.fp8_kv
        decoder = self._cuda_decoder
        if decoder is not None and (decoder.sliding_kv_cache or decoder.int4_kv or repeated_prompt):
            if max_slots <= 0 or max_seq_len <= 0 or max_seq_len > self.max_model_len:
                raise ValueError("Invalid cache capacity")
            return LFM3HybridCache.allocate(
                self,
                max_slots=max_slots,
                max_seq_len=max_seq_len,
                repeated_prompt=repeated_prompt,
                int4=decoder.int4_kv,
                circular=decoder.sliding_kv_cache,
                compressed=bool(fp8_kv or decoder.int4_kv),
            )
        return self._dense_cache(max_slots=max_slots, max_seq_len=max_seq_len, fp8_kv=fp8_kv)

    def _prefill_linear(self, x, weight):
        decoder = self._cuda_decoder
        if decoder is not None and decoder.fp8_prefill:
            packed = decoder.fp8_weights.get(id(weight))
            if packed is not None:
                flat = x.reshape(-1, x.shape[-1]).contiguous()
                out = packed.linear(flat, config=decoder.fp8_tiles(flat.size(0), packed))
                return out.reshape(*x.shape[:-1], weight.shape[0])
        return F.linear(x, weight)

    def _completion_logits(self, hidden):
        return self._prefill_linear(hidden, self.weights.lm_head_weight)

    def _prefill_mlp(self, ffn, layer, fused):
        if fused and self._cuda_decoder.fp8_mlp:
            decoder = self._cuda_decoder
            gate_up = decoder.fp8_weights[id(layer.w13_weight)]
            down = decoder.fp8_weights[id(layer.w2_weight)]
            values, scales = quantize_rows(ffn.flatten(0, 1))
            values, scales = gate_up.swiglu_quantized(values, scales)
            out = down.linear_quantized(
                values, scales, dtype=ffn.dtype, config=decoder.fp8_tiles(values.size(0), down), local_reduction=True
            )
            return out.view_as(ffn)
        gate, up = self._prefill_linear(ffn, layer.w13_weight).chunk(2, dim=-1)
        return self._prefill_linear(F.silu(gate) * up, layer.w2_weight)

    def _prefill_equal_length_prompts(self, cache, input_ids, *, prompt_lengths=None, return_hidden=False):
        if self._cuda_decoder is not None and self._cuda_decoder.fp8_prefill:
            self._cuda_decoder._prepare_fp8_weights()
        b, s = input_ids.shape
        if s > cache.max_seq_len or s > self.max_model_len:
            raise RuntimeError("cache capacity exceeded")
        hidden = F.embedding(input_ids, self.weights.embed_tokens)
        cfg = self.config
        decoder = self._cuda_decoder
        long_fp8 = (
            decoder is not None
            and decoder.fp8_prefill
            and decoder.sm89
            and self.dtype == torch.bfloat16
            and cfg.hidden_size == 2048
            and self._head_dim == 128
            and b * s >= 1024
        )
        norm, prepare_qkv, conv = _prefill_norm, _prefill_qkv, causal_prefill_conv
        if long_fp8:
            norm, prepare_qkv, conv = prefill_norm, prefill_qkv, prefill_conv
        lengths = (
            torch.full((b,), s, device=self.device, dtype=torch.long)
            if prompt_lengths is None
            else prompt_lengths.long()
        )
        for layer in self.weights.layers:
            op = norm(hidden, layer.operator_norm_weight, cfg.norm_eps)
            if layer.attention is not None:
                a = layer.attention
                qkv = self._prefill_linear(op, a.qkv_weight)
                q, k, v = prepare_qkv(
                    qkv, a, self._rope_by_type[a.layer_type], self._num_query_heads, self._num_kv_heads, cfg.norm_eps
                )
                gate = qkv[..., -self._num_query_heads :]
                cache.store_prefill(a.cache_index, k, v, prompt_lengths=lengths)
                attended = causal_prefill(q, k, v, a.window)
                out = self._prefill_linear(
                    (attended * gate.sigmoid()[..., None]).reshape(b, s, cfg.hidden_size), a.out_weight
                )
            else:
                c = layer.conv
                packed = self._prefill_linear(op, c.in_weight)
                gated = conv(packed, c.conv_weight, lengths, cache.conv_state[c.cache_index])
                out = self._prefill_linear(gated, c.out_weight)
            hidden = norm(out, layer.post_operator_norm_weight, cfg.norm_eps, hidden)
            ffn = norm(hidden, layer.ffn_norm_weight, cfg.norm_eps)
            out = self._prefill_mlp(ffn, layer, long_fp8)
            hidden = norm(out, layer.post_ffn_norm_weight, cfg.norm_eps, hidden)
        if return_hidden:
            return _rms_norm(hidden, self.weights.embedding_norm_weight, cfg.norm_eps)
        cache.seq_lens.copy_(lengths)
        last = hidden[torch.arange(b, device=self.device), lengths - 1]
        return self._prefill_linear(
            _rms_norm(last, self.weights.embedding_norm_weight, cfg.norm_eps), self.weights.lm_head_weight
        )
