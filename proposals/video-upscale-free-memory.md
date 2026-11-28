# Choose the video upscale batch from free GPU memory

**Status:** Proposed (2026-11-28; replaces stepping the batch down after an out-of-memory error)

## Problem

Upscaling a video with SeedVR2 on Windows and Linux picks the largest 4n+1 batch whose estimated peak fits a budget (`video_upscale_batch_size` in `utils/upscale.py`). That budget is the card's whole memory (`budget.full_gpu_bytes`, passed in by `_resolve_seedvr2` in `web/config.py` and used by `web/upscale_api.py`), not what is free. When another program holds GPU memory (a browser, a game, a second app), the chosen batch can't fit, and the job fails in its first chunk with "Not enough GPU memory to upscale to …" (`backends/cuda/seedvr2.py`). The user has nothing to change in the UI to get past it.

CUDA image models are already placed by what the driver reports free (`free_bytes` in `backends/cuda/memory.py`, added with the per-job memory verdict). The SeedVR2 batch was left on the card's total.

## Proposed change

- Pick the batch when the upscale starts, after the app's other models are released, from `min(full_gpu_bytes, free_bytes())`. Keep the same estimate and 4n+1 rule.
- The option shown in the viewer keeps using the whole card, so its warnings don't change with whatever else is open at the time.
- The recorded settings keep the batch that actually ran.

## Test

- Unit: with `free_bytes` mocked below the card's total, the runner picks the smaller batch the estimate allows; with it unknown, it falls back to the total.

## Not done

- **Retrying a chunk with a smaller batch after an out-of-memory error.** The step chain from the default 5 goes straight to 1, which is slower and less steady, each failed attempt costs 30 to 80 s, and it is unverified that the cached runner is safe to reuse after an out-of-memory error. Revisit only if someone reports a failure the free-memory budget doesn't explain.
