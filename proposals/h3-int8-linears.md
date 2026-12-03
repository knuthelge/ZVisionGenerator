# INT8 weights for the H3 linear layers

**Status:** Proposed (2026-12-03)

## Problem

With attention on INT8 (see [Faster H3 attention with comfy-kitchen INT8](h3-int8-attention.md)), about two-thirds of each H3 forward on a 10 GB card is NF4 dequantization plus bf16 matrix multiplies in the linear layers. That is now the larger part of the time.

## Idea

comfy-kitchen also ships an INT8 matrix multiply (weights and activations both INT8, "W8A8"), which Comfy-Org's own `int8_convrot` H3 checkpoints use. On GeForce Ampere and Ada cards INT8 tensor-core throughput is several times that of bf16 with fp32 accumulation (the GA102 whitepaper). Moving the linears to it might save perhaps another 15–30% per clip. That figure is a guess, not a measurement.

## Costs and risks

- **System memory, the main risk.** INT8 weights are twice the bytes of NF4: the H3 `q4` copy of about 12 GB becomes about 24 GB, which does not fit alongside everything else on a 32 GB machine. The pinned streaming path would also move twice the bytes per step. This may rule it out on its own.
- **A new stored-copy format,** with a one-time conversion and a new copy name, and a guard for the LoRA paths that act on the NF4 layers.
- **Quality needs its own study.** Quantizing activations is a larger change than attention's, and an 8-step sampler leaves little room.

## Plan

A spike like the attention one: the same harness, the shipped path against the INT8-linear path on the same seeds, speed, GPU peak and system memory, a floor for drift and a blind review. Decide on that, and stop early if the system-memory figure rules it out.

A cheaper check can run first and needs no dependency: PyTorch's cuDNN attention (`SDPBackend.CUDNN_ATTENTION`) in bf16, timed at the kernel level against flash and comfy-kitchen at 15,499 and 33,074 tokens.
