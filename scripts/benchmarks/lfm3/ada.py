"""Replay one batch-one LFM3 development launch on SM89 or SM120."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import mean
from types import MethodType

import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from halo.kernels.lfm3.ada.adamw import ResidentAdamW, warm_adamw
from halo.kernels.lfm3.ada.decoder import configure_decoder
from halo.kernels.lfm3.ada.gradient_storage import merge, stash
from halo.kernels.lfm3.ada.matmul import pack
from halo.kernels.lfm3.ada.vocabulary import VocabularyLoss
from halo.model_loading.liger.cross_entropy import build_lce_forward
from scripts.benchmarks.lfm3.packed_rows import MODEL, REV, build_batches, pieces


def _loss(model, ids, pos, labels, *, reference, cache):
    starts = (pos.flatten() == 0).nonzero().flatten()
    edges = torch.cat((starts, starts.new_tensor([pos.numel()])))
    cu = edges.to(device="cuda", dtype=torch.int32)
    maximum = int(edges.diff().max())
    kwargs = {
        "input_ids": ids.cuda(),
        "position_ids": pos.cuda(),
        "use_cache": False,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": maximum,
        "max_length_k": maximum,
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if reference:
            return model(**kwargs, labels=labels.cuda()).loss
        hidden = model.model(**kwargs).last_hidden_state
        weight = model.lm_head.weight
        if cache is not None and not cache:
            cache.append(pack(weight.detach(), row=True, column=True))
        target = F.pad(labels.cuda(), (0, 1), value=-100)[..., 1:].reshape(-1)
        loss, _accuracy = VocabularyLoss.apply(
            hidden.reshape(-1, hidden.size(-1)), weight, target, cache is not None, cache[0] if cache else None
        )
        return loss


def backward_row(model, tensors, *, reference, split, weight=1.0):
    if not split:
        loss = _loss(model, *tensors, reference=reference, cache=None)
        (loss * weight).backward()
        return loss.detach()
    total = int((tensors[2][:, 1:] != -100).sum())
    if not total:
        raise ValueError("The packed row has no supervised targets")
    cache = []
    used = 0
    saved = None
    loss = None
    for ids, pos, labels, _ in pieces(tensors):
        count = int((labels[:, 1:] != -100).sum())
        if not count:
            continue
        contribution = _loss(model, ids, pos, labels, reference=False, cache=cache) * (weight * count / total)
        contribution.backward()
        used += count
        loss = contribution.detach() if loss is None else loss + contribution.detach()
        if used < total:
            saved = stash(model)
    if saved is not None:
        merge(saved)
    if used != total:
        raise ValueError("Splitting changed the number of supervised targets")
    return loss


def run(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU for this benchmark")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    free, total = torch.cuda.mem_get_info()
    cap = int(args.cap_gib * 2**30)
    if not 0 < cap <= free - 256 * 2**20:
        raise ValueError("The GPU has insufficient free memory for the configured cap")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    snapshot = snapshot_download(
        MODEL,
        revision=REV,
        local_files_only=args.local_files_only,
        allow_patterns=["*.json", "*.py", "*.safetensors", "*.jinja"],
        ignore_patterns=["*/*"],
    )
    batches, digest = build_batches(
        snapshot, args.seq, args.steps, args.packing_seed, local_files_only=args.local_files_only
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        snapshot,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": "cuda"},
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete LFM3 checkpoint load: {info}")
    model.train()
    model.config.use_cache = False
    params = list(model.parameters())
    split = not args.reference and args.seq == 16384 and not args.whole_row
    if args.reference:
        model.forward = MethodType(build_lce_forward(), model)
        if not args.keep_activations:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW(params, lr=2e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=True)
        lengths = [args.seq]
    else:
        lengths = sorted({ids.numel() for row in batches for ids, _, _, _ in pieces(row)}) if split else [args.seq]
        configure_decoder(model, lengths, split=split)
        optimizer = ResidentAdamW(
            params, lr=2e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, optim_bits=8, is_paged=False
        )
        warm_adamw(params[0], optimizer.param_groups[0])
    for length in lengths:
        pos = torch.arange(length).view(1, -1)
        ids = torch.ones_like(pos)
        labels = ids.masked_fill(pos == 0, -100)
        backward_row(model, (ids, pos, labels), reference=args.reference, split=split, weight=0.5)
        if split and length == lengths[0]:
            merge(stash(model))
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    probe = model.model.layers[0].conv.conv.weight
    initial = probe.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    records = []
    for step, row in enumerate(batches, 1):
        start = time.perf_counter()
        loss = backward_row(model, row, reference=args.reference, split=split)
        if args.reference:
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        else:
            norm = optimizer.clipped_step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        records.append({"step": step, "seconds": seconds, "loss": float(loss), "grad_norm": float(norm)})
        print(f"Step {step} loss {float(loss):.6f} in {seconds:.3f} s", flush=True)
    if torch.equal(initial, probe):
        raise RuntimeError("The first convolution did not update")
    return {
        "model": MODEL,
        "revision": REV,
        "reference": args.reference,
        "checkpoint_reference": args.reference and not args.keep_activations,
        "split": split,
        "compute_capability": torch.cuda.get_device_capability(),
        "sequence": args.seq,
        "batch": 1,
        "packing_seed": args.packing_seed,
        "batch_sha256": digest,
        "steps": records,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "allocator_cap_bytes": cap,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "tokens_per_second": args.seq / mean(s["seconds"] for s in records[5:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq", type=int, choices=(1024, 2048, 4096, 8192, 16384, 32768), required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--packing-seed", type=int, default=42)
    parser.add_argument("--cap-gib", type=float, default=22.1875)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--whole-row", action="store_true", help="Process a full 16k candidate row in one pass")
    parser.add_argument("--keep-activations", action="store_true", help="Disable checkpointing on the BF16 reference")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.keep_activations and not args.reference:
        parser.error("--keep-activations requires --reference")
    if args.whole_row and (args.reference or args.seq != 16384):
        parser.error("--whole-row requires a 16k candidate")
    if args.steps < 6:
        parser.error("At least six updates are needed for steady-state timing")
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ.setdefault("FLASH_ATTENTION_DETERMINISTIC", "1")
    record = run(args)
    with args.out.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(f"{record['tokens_per_second']:.0f} tokens/s")


if __name__ == "__main__":
    main()
