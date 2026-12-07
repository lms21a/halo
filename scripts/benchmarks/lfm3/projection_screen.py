"""Screen gate/up kernels on one SM120 GPU before launching the full LFM3 trainer."""

import argparse
import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from triton.runtime.errors import OutOfResources

from halo.kernels.lfm3.ada import swiglu
from halo.kernels.lfm3.ada.matmul import pack


def load_projection(path, index):
    name = f"lfm3_projection_candidate_{index}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module._paired_projections


def screen(tokens, candidates, rounds, launches):
    start = time.perf_counter()
    width, hidden = 7680, 2048
    generator = torch.Generator(device="cuda").manual_seed(42)

    def operand(rows, scale):
        data = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
        return pack(data.mul_(scale))[0]

    x, sx = operand(tokens, 1.0)
    gate, sg = operand(width, 0.018)
    up, su = operand(width, 0.020)
    product = x.new_empty((tokens, width))
    saved = x.new_empty((tokens, 2 * width))

    def run(kernel):
        kernel[(tokens // 128 * (width // 64),)](
            x,
            gate,
            up,
            sx,
            sg,
            su,
            product,
            saved,
            sx,
            tokens,
            width,
            hidden,
            128,
            64,
            64,
            True,
            num_warps=4,
            num_stages=3,
        )

    run(swiglu._paired_projections)
    expected = [value.view(torch.uint8).clone() for value in (product, saved)]
    compile_check_s = {}
    valid = {}
    resource_errors = {}
    for name, kernel in candidates.items():
        torch.cuda.synchronize()
        before = time.perf_counter()
        for value, reference in zip((product, saved), expected, strict=True):
            value.view(torch.uint8).copy_(reference.bitwise_not())
        try:
            run(kernel)
        except OutOfResources as exc:
            resource_errors[name] = str(exc)
            valid[name] = False
            continue
        valid[name] = all(
            torch.equal(v.view(torch.uint8), ref) for v, ref in zip((product, saved), expected, strict=True)
        )
        compile_check_s[name] = time.perf_counter() - before
    del expected
    names = [name for name in candidates if valid[name]]
    if not valid["control"]:
        raise RuntimeError("The control failed its own byte comparison")
    samples = {name: [] for name in names}
    setup_s = time.perf_counter() - start
    rng = random.Random(42)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(launches):
                run(candidates[name])
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) / launches)
    return {
        "tokens": tokens,
        "setup_s": setup_s,
        "total_s": time.perf_counter() - start,
        "byte_exact": valid,
        "resource_errors": resource_errors,
        "compile_and_check_s": compile_check_s,
        "samples_ms": samples,
        "median_ms": {name: statistics.median(times) for name, times in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", type=Path, nargs="+", required=True, help="Python files defining _paired_projections"
    )
    parser.add_argument("--tokens", nargs="+", type=int, default=[8192, 16384, 32768])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--launches", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("The screen requires SM120")
    if args.rounds < 1 or args.launches < 1 or any(t < 128 or t % 128 for t in args.tokens):
        parser.error("Use positive repeat counts and token counts divisible by 128")
    candidates = {"control": swiglu._paired_projections}
    for i, path in enumerate(args.candidate):
        if path.stem in candidates:
            parser.error(f"Duplicate candidate name: {path.stem}")
        candidates[path.stem] = load_projection(path, i)
    results = []
    for tokens in args.tokens:
        result = screen(tokens, candidates, args.rounds, args.launches)
        results.append(result)
        print(tokens, result["median_ms"], flush=True)  # noqa: T201
    args.out.write_text(
        json.dumps({"rounds": args.rounds, "launches": args.launches, "points": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
