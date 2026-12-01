"""Native LFM3 projection and KV-cache options shared by generation and serving."""


def add_lfm3_precision_arguments(parser):
    parser.add_argument("--fp8-projections", action="store_true", help="Use FP8 projections for prefill and decode")
    parser.add_argument("--fp8-resident", action="store_true", help="Store the actor's packed projections only in FP8")
    parser.add_argument("--fuse-fp8-norm", action="store_true", help="Fuse RMS normalization and FP8 quantization")
    parser.add_argument("--kv", choices=("bf16", "fp8", "int4"), default="bf16")
    parser.add_argument(
        "--sliding-kv-cache",
        "--sliding-ring",
        action="store_true",
        help="Store only the active window for sliding attention",
    )


def resolve_lfm3_graph_options(args) -> dict[str, bool]:
    projections = args.fp8_projections or args.fp8_resident
    if args.fuse_fp8_norm and not projections:
        raise ValueError("--fuse-fp8-norm requires --fp8-projections or --fp8-resident")
    return {
        "fp8_mlp": projections,
        "fp8_lm_head": projections,
        "fp8_operators": projections,
        "fp8_prefill": projections,
        "fp8_resident": args.fp8_resident,
        "fuse_fp8_norm": args.fuse_fp8_norm,
        "fp8_kv": args.kv == "fp8",
        "int4_kv": args.kv == "int4",
        "sliding_kv_cache": args.sliding_kv_cache,
    }
