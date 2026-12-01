# Native LFM3 inference

The native actor serves the dense, bias-free, seven-tap LFM3 architecture in the Halo training image on one CUDA GPU. It reads the checkpoint's safetensors and tokenizer from a local directory or a public Hub revision. It keeps each request's convolution state, sliding attention history and global attention history across decode steps.

Run the standalone entry point inside the image. Each output row contains the generated IDs, their log probabilities and the stopping reason.

```bash
python scripts/inference/lfm3.py LiquidAI/LFM3-1.7B \
  --prompt "The largest moon of Saturn is" --temperature 0 --max-new-tokens 12
```

Supply one `--completion` for each `--prompt` to score given token sequences. The scorer includes every supplied completion token, excludes prompt tokens, and returns untempered model log probabilities. Generation returns the log probability after temperature, repetition penalty, minimum probability, top-k and top-p. Greedy requests report the selected token's unscaled post-penalty probability. A sampled stop token has an ID and a score in the returned sequence.

## Cache and projection precision

`--sliding-kv-cache` stores one window of keys and values per sliding layer and per request. The global layers retain every token. RoPE reads the absolute position even after the physical window wraps. This switch works with BF16, FP8 and INT4 storage.

`--fp8-projections` runs the packed attention, convolution, feed-forward and output projections with E4M3 activations and weights. `--fp8-resident` also releases the BF16 projection copies. The embedding and tied output head retain a common BF16 weight. `--kv fp8` and `--kv int4` quantize the cache independently of the projections. These choices change numerical precision and require NVIDIA compute capability 8.9 or later. The projection tiles and long-prefill fusions tuned on SM89 use their portable implementations on Hopper and Blackwell.

## Serving and reloading

`scripts/inference/lfm3_server.py` exposes the actor to Halo async GRPO. At startup the server reserves one full-context CUDA graph at its configured batch width. Quantized prefill processes one prompt at a time in the smallest warmed power-of-two bucket that fits, capped at the context limit. Quantized completion scoring projects at most 128 positions at once. The server checks its largest allowed shapes during startup.

With `--reuse-prefixes`, the server reserves a second, masked graph. A full-support request can resume the longest parked token sequence that exactly prefixes its new input. Each decoded sample owns a separate slot. A mismatch starts a fresh request, and a full cache evicts the least recently parked unclaimed slot. Temperature, the seed, and stopping controls apply to the new turn. Requests with probability filters, repetition penalties or top-logprob probes use the ordinary graph. The server appends tool replies by replaying the warmed graph over the new suffix. Python callers who own a `generation_session` can also batch several suffix tokens through `resume(mode="chunked")` with FP8 or INT4 KV.

The server drains requests before publishing trainer weights. The actor validates a complete set of Hub keys and shapes before writing into its packed buffers. The tied head travels as `model.embed_tokens.weight`. A completed update refreshes projection values and scales at their original addresses, so the captured graphs replay the new policy. Publication and an explicit `/flush_cache` request both invalidate the parked continuations. A failed device copy requires a complete replay of the weight update before the actor can serve again.

The [native actor GPU test](../../tests/gpu/models/test_lfm3_native_actor.py) compares against Transformers. The model and its license are available on the [LiquidAI model card](https://huggingface.co/LiquidAI/LFM3-1.7B).
