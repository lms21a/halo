# AdamW with host moments

Set `optim: offloaded_adamw` for an unsharded bf16 or fp32 model when GPU memory limits the batch size. It calls PyTorch's fused AdamW update with the run's learning rate, betas, epsilon and per-group weight decay. To compare with resident moments, set `optim: adamw_torch_fused` and `bf16_optimizer: false` on the reference run. Halo's automatic [bf16 optimizer](bf16-optimizer.md) uses stochastic rounding and has a different update.

By default, both moments stay in pinned host memory, in the parameter dtype. Each process needs four host bytes per active bf16 parameter and eight per fp32 parameter. Every step transfers both moments to the GPU and back. Two CUDA streams can transfer and step independent slices concurrently. Their four moment buffers together hold at most 16 MiB. The extra traffic can increase step time.

The optimizer waits for both streams before returning. A standard `optimizer.pt` checkpoint carries the moments and per-parameter step counts. On resume it restores them according to the current host budget. It also accepts stock fused AdamW checkpoints with the same parameter groups. The model checkpoint and scheduler follow the trainer's usual [resume path](../reference/checkpoints.md).

Each process needs contiguous parameters and dense contiguous gradients on one device. DTensor layouts, including FSDP2 and tensor parallelism, require a resident optimizer. Pipeline parallelism rejects custom optimizer builders.

To cap pinned moment storage, set `optim_args: "offload_gib=4"` for a 4 GiB host budget. Halo selects whole moment pairs in descending parameter size, skipping pairs that would exceed the budget. The remaining parameters use fused AdamW with GPU-resident moments. Zero keeps all moments resident. Omit the option to place all moments on the host.
