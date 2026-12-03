"""Stock fused AdamW with pinned host moments and two bounded CUDA transfer buffers."""

from collections.abc import Sequence
from contextlib import nullcontext
from itertools import pairwise
from math import isfinite
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw

from halo.optimizers.param_groups import decay_groups

_CHUNK_BYTES = 4 * 1024**2
_MOMENTS = ("exp_avg", "exp_avg_sq")


def _require_fused_group(group):
    if (
        not group.get("fused")
        or group.get("decoupled_weight_decay") is False
        or any(group.get(key) for key in ("amsgrad", "maximize", "differentiable", "capturable", "foreach"))
    ):
        raise ValueError("OffloadedAdamW requires fused AdamW with standard moments")


def _update(params, grads, averages, squares, steps, group):
    adamw(
        params,
        grads,
        averages,
        squares,
        [],
        steps,
        fused=True,
        amsgrad=False,
        maximize=False,
        lr=group["lr"],
        beta1=group["betas"][0],
        beta2=group["betas"][1],
        eps=group["eps"],
        weight_decay=group["weight_decay"],
    )


class _MomentSlot:
    def __init__(self, device: torch.device, chunk_bytes: int):
        self.storage = torch.empty((2, chunk_bytes), device=device, dtype=torch.uint8)
        self.step_count = torch.empty((), device=device, dtype=torch.float32)
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def update(self, param, grad, first_moment, second_moment, previous_step: float, group: dict):
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            avg, sq = self.storage.view(param.dtype)[:, : param.numel()].unbind()
            avg.copy_(first_moment, non_blocking=True)
            sq.copy_(second_moment, non_blocking=True)
            # torch increments this scalar. Each tile belongs to the same parameter step.
            self.step_count.fill_(previous_step)
            _update([param], [grad], [avg], [sq], [self.step_count], group)
            first_moment.copy_(avg, non_blocking=True)
            second_moment.copy_(sq, non_blocking=True)


class OffloadedAdamW(torch.optim.AdamW):
    """Fused AdamW for contiguous, unsharded bf16 and fp32 parameters on one device."""

    def __init__(
        self,
        params,
        *,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        chunk_bytes: int = _CHUNK_BYTES,
        offload_bytes: int | None = None,
    ):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=True)
        if not isinstance(chunk_bytes, int) or chunk_bytes < 4 or chunk_bytes % 4:
            raise ValueError("OffloadedAdamW chunk_bytes must be a positive multiple of four")
        parameters = [p for group in self.param_groups for p in group["params"]]
        if any(isinstance(p, DTensor) for p in parameters):
            raise ValueError("OffloadedAdamW requires unsharded parameters. Use resident AdamW with DTensor sharding.")
        if len({p.device for p in parameters}) != 1 or parameters[0].device.type not in {"cpu", "cuda"}:
            raise ValueError("OffloadedAdamW requires trainable parameters on one CPU or CUDA device per process")
        if any(p.dtype not in (torch.float32, torch.bfloat16) or not p.is_contiguous() for p in parameters):
            raise ValueError("OffloadedAdamW requires contiguous bf16 or fp32 parameters")
        spans = sorted((p.data_ptr(), p.data_ptr() + p.nbytes) for p in parameters if p.numel())
        if any(end > start for (_, end), (start, _) in pairwise(spans)):
            raise ValueError("OffloadedAdamW requires non-overlapping parameters for concurrent CUDA updates")
        for group in self.param_groups:
            _require_fused_group(group)
        if offload_bytes is not None and (type(offload_bytes) is not int or offload_bytes < 0):
            raise ValueError("offload_bytes must be a nonnegative integer")
        # Stable placement across skipped gradients and checkpoint restores. Never split a saved moment.
        self._host_params = None
        if offload_bytes is not None:
            remaining = offload_bytes
            self._host_params = set()
            for param in sorted(parameters, key=lambda p: p.nbytes, reverse=True):
                pair_bytes = 2 * param.nbytes
                if pair_bytes <= remaining:
                    self._host_params.add(param)
                    remaining -= pair_bytes
        self._device = parameters[0].device
        largest_bytes = max(p.nbytes for p in parameters)
        self._chunk_bytes = min(chunk_bytes, max(4, (largest_bytes + 3) // 4 * 4))
        self._slots: list[_MomentSlot] = []
        # The trainer's scaler checks and unscales gradients before calling this step.
        self._step_supports_amp_scaling = False

    def _on_host(self, param):
        return self._host_params is None or param in self._host_params

    def _new_moment(self, param):
        if self._on_host(param):
            return torch.empty(param.shape, dtype=param.dtype, device="cpu", pin_memory=param.is_cuda)
        return torch.empty_like(param)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active = [(p, group) for group in self.param_groups for p in group["params"] if p.grad is not None]
        if not active:
            return loss
        if any(p.grad.layout != torch.strided or not p.grad.is_contiguous() for p, _ in active):
            raise ValueError("OffloadedAdamW requires contiguous dense gradients")
        for param, _ in active:
            if not self.state.get(param):
                # Reserve every active moment before the first update can change any weight.
                moments = {key: self._new_moment(param).zero_() for key in _MOMENTS}
                step = torch.zeros((), dtype=torch.float32, device=moments["exp_avg"].device)
                self.state[param] = {"step": step, **moments}
        host = [(param, group) for param, group in active if self._on_host(param)]
        if host and not self._slots:
            self._slots = [_MomentSlot(self._device, self._chunk_bytes) for _ in range(2)]
        for slot in self._slots:
            if slot.stream is not None:
                slot.stream.wait_stream(torch.cuda.current_stream(self._device))
        tile_index = 0
        try:
            for param, group in host:
                state = self.state[param]
                previous_step = state["step"].item()
                flat = param.view(-1)
                grad = param.grad.view(-1)
                first_moment, second_moment = (state[key].view(-1) for key in _MOMENTS)
                elements = self._chunk_bytes // param.element_size()
                for start in range(0, flat.numel(), elements):
                    tile = slice(start, start + elements)
                    self._slots[tile_index % len(self._slots)].update(
                        flat[tile], grad[tile], first_moment[tile], second_moment[tile], previous_step, group
                    )
                    tile_index += 1
                state["step"].add_(1)
            for group in self.param_groups:
                params = [p for p in group["params"] if p.grad is not None and not self._on_host(p)]
                if params:
                    states = [self.state[p] for p in params]
                    _update(
                        params,
                        [p.grad for p in params],
                        [s["exp_avg"] for s in states],
                        [s["exp_avg_sq"] for s in states],
                        [s["step"] for s in states],
                        group,
                    )
        finally:
            # The trainer can save both model and host state as soon as step() returns.
            for slot in self._slots:
                if slot.stream is not None:
                    slot.stream.synchronize()
        return loss

    def load_state_dict(self, state_dict):
        """Restore stock fused AdamW groups and moments to the placement selected for this run."""
        restored = {}

        def restore_moments(optimizer, incoming):
            restored.update(self._restore_moment_state(incoming))
            return {**incoming, "state": {}}

        def attach_moments(optimizer):
            optimizer.state.update(restored)

        # Other hooks see the complete checkpoint and the fully restored optimizer.
        with (
            self.register_load_state_dict_pre_hook(restore_moments),
            self.register_load_state_dict_post_hook(attach_moments, prepend=True),
        ):
            super().load_state_dict(state_dict)

    def _restore_moment_state(self, state_dict):
        restored = {}
        saved_ids = set()
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            _require_fused_group(saved)
            if "param_names" in saved and "param_names" in group and saved["param_names"] != group["param_names"]:
                raise ValueError("OffloadedAdamW checkpoint parameter names differ from the model")
            for param, key in zip(group["params"], saved["params"], strict=True):
                if key in saved_ids:
                    raise ValueError("OffloadedAdamW checkpoint repeats a parameter")
                saved_ids.add(key)
                if key not in state_dict["state"]:
                    continue
                state = state_dict["state"][key]
                if set(state) != {"step", *_MOMENTS} or not torch.is_tensor(state["step"]) or state["step"].ndim != 0:
                    raise ValueError("OffloadedAdamW checkpoint is missing the scalar step or AdamW moments")
                if state["step"].dtype != torch.float32:
                    raise ValueError("OffloadedAdamW checkpoint requires a float32 step counter")
                entry = {"step": state["step"].to(device="cpu", copy=True)}
                count = entry["step"].item()
                if not isfinite(count) or count < 0 or not count.is_integer():
                    raise ValueError("OffloadedAdamW checkpoint has an invalid step counter")
                for name in _MOMENTS:
                    moment = state[name]
                    if not torch.is_tensor(moment) or moment.shape != param.shape or moment.dtype != param.dtype:
                        raise ValueError(f"OffloadedAdamW checkpoint {name} shape or dtype differs from its parameter")
                    entry[name] = self._new_moment(param)
                    entry[name].copy_(moment)
                entry["step"] = entry["step"].to(entry["exp_avg"].device)
                restored[param] = entry
        if set(state_dict["state"]) - saved_ids:
            raise ValueError("OffloadedAdamW checkpoint holds state outside its parameter groups")
        return restored


def offloaded_adamw_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    groups = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    options = getattr(args, "optim_args", None)
    budget = None
    if options:
        name, _, value = options.partition("=")
        if name.strip() != "offload_gib" or not value.strip().isascii() or not value.strip().isdecimal():
            raise ValueError("offloaded_adamw expects optim_args=offload_gib=N with a nonnegative integer N")
        budget = int(value) * 2**30
    return OffloadedAdamW(
        groups,
        offload_bytes=budget,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
