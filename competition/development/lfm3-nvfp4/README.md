# NVFP4 on the RTX PRO 6000

On a single RTX PRO 6000 Blackwell Server Edition, native NVFP4 matrix multiplication reached 969–1,164 dense TFLOP/s on five LFM3 MLP shapes. FP8 reached 696–789 and BF16 reached 363–397. The timer covered twelve cuBLAS products after three warmups. Both operands were packed before timing. Each product of two all-ones matrices returned the reduction length.

At 8,192 tokens and batch one, changing both SwiGLU input projections to NVFP4 raised mean training loss by 1.46% against BF16. Changing just the gate raised it by 0.71%, and changing just the up projection raised it by 1.06%. Each exceeded the 0.5% mean-loss floor. The incumbent E4M3 path was 0.39% above BF16 on the same rows. These are single-run development screens.

The backward experiments keep the forward projections at their incumbent precision. They pack 16 values per E4M3 scale, with two E2M1 values per byte. The MLP derivative kernel can produce packed operands directly for the input gradient and the gate, up and down weight gradients. The vocabulary kernel can also pack its weight-gradient operand. All model parameters receive training updates.

## The 8K Halo trainer

In the same one-GPU job, stock Halo reached 9,761 tokens/s, the FlexAttention preset reached 31,415, and the preset with NVFP4 backward reached 32,050. These are medians of three launches per configuration. NVFP4 added 2.02% over the preset and lowered peak allocation from 20.06 to 19.89 GiB. Both comparisons passed the token, layout, parameter-update and loss checks. A separate FlashAttention 2 run reached 31,803 tokens/s but changed the recorded layout and failed the comparison.

To repeat the NVFP4 experiment in the public Blackwell Halo image, run the following from the root of the private checkout. The command applies the measured source patch in a temporary clone and runs the ordinary Halo SFT comparison against the competition base. Supply a new results directory on scratch.

```bash
python competition/development/lfm3-nvfp4/replay.py --out /scratch/lfm3-nvfp4-8k
```

The first packer rounded some halfway values to the adjacent FP4 code during division by the block scale. Exact division passed the byte and scale tests but slowed training. The measured patch computes a reciprocal estimate, recovers its remainder with a fused multiply-add, and corrects the quotient before converting to E2M1. The corrected packer matched all 163,840 reference bytes and both scale arrays. The global shifts for the MLP gradients and projection weights were calibrated on this checkpoint and training recipe. [cuBLAS block-scale layout](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout)

## Workload and records

The packed development replay uses ten updates of the pinned LFM3-1.7B release on FineWeb-Edu, with packing seed 42. Rates use synchronized steps 6–10. Mean-loss differences use steps 2–10. The BF16 control uses fused PyTorch AdamW. The incumbent uses E4M3 MLP products, INT4 saved gates, a tiled vocabulary loss and eight-bit AdamW. A fresh process loads the original weights for every measurement.

The image is `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with PyTorch 2.11.0+cu130. The worker checks out `b63cfa7c1cf6a5dd3c811989087acddcae90d359`, whose training code also appears in `28ff2c52`. HF jobs run serially. A first backward-kernel job stopped at warmup after Triton rejected a redundant alignment hint on a compile-time constant.

[Matrix timings](gemm.csv) · [Training trials](trials.csv) · [Paired analysis](analysis.json) · [Source patches, GPU logs and per-step measurements](evidence.tar.gz)
