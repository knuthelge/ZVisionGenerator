# Stream the H3 text encoder for jobs with pictures on macOS

**Status:** Proposed (2026-12-11)

## What the user sees

A MiniMax H3 job with reference images, an image, an Extend or an Auto chain part peaks near 15.3 GiB of unified memory while the prompt is encoded, which is above the 16 GB memory limit the Mac backend sets (about 14.9 GiB) and leaves little room on a 16 GB Mac. A text-to-video job on the same Mac peaks near 12 GiB. After the change, the peak of a reference job is set by the video transformer's denoise phase instead (about 12 GiB for a short clip), and nothing else about the clip changes. The cost is time: each text step reads the encoder's 50 layers from the SSD one at a time.

## Evidence

- Jobs with pictures run the text encoder resident, all 50 layers in 4-bit, because the vendored encoder's stream mode rejects `inputs_embeds` and deepstack features (`packages/minimax_h3_mlx/text_encoder.py`, `_hidden_states`, stream branch). The layers are an estimated 12.8 GiB of the 15.34 GiB conditioning peak (from the weight sizes; not measured separately).
- Text-to-video already streams the encoder one layer at a time (`packages/minimax_h3_mlx/pipeline.py`, low-memory mode), which is why its peak is 12 GiB.
- The conditioning peak (`_MLX_LOAD_PHASE_BYTES` in `utils/h3_memory.py`) was measured before the embedding table was freed ahead of the layers; that lowers it somewhat (the table is about 0.4 GiB), by an amount a Mac run has to measure.
- Estimated saving: about 11 GiB of the conditioning phase.

## Options

- **App code.** Write the streamed loop in `backends/mac/h3_staged.py`: take the embeddings with the vision rows in place, then for each layer load it with the fork's `_load_stream_layer`, run it, and add the deepstack features with the model's `_deepstack_process` after the first layers. No change to vendored code.
- **Upstream.** Teach the fork's stream branch to take `inputs_embeds` and deepstack, then pick it up with `make update-h3-mlx`. Smaller here, but waits on the fork.

## Also needed: the Mac estimate

- `estimate_h3_mlx_clip_memory` uses a flat 15.34 GiB conditioning peak for any number of references, measured with 2. The peak grows with the request length (each reference adds vision tokens and rows), so it needs a per-reference term from a Mac run with 0, 1, 2 and 4 references.
- `MEMORY_LIMIT_GB` in `backends/mac/h3_video.py` is 16.0 (decimal GB, about 14.9 GiB), below the 15.34 GiB figure. Decide whether the limit or the figure is wrong once the new peak is measured.

## Check

On a Mac with 16 GB: peak memory and time of the conditioning phase with 2 and 4 references, resident against streamed, and a clip made both ways from the same seed to confirm the rows match.
