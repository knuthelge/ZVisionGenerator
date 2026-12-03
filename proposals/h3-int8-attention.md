# Faster H3 attention with comfy-kitchen INT8

**Status:** In progress (2026-12-03: built; a test run on Windows is still needed)

**Built:** H3's transformer attention runs on comfy-kitchen 0.2.42's INT8 kernel through a processor installed in `_load_transformer`, on every card it supports, with no setting; the time estimate is refit and the docs are written. What remains is one test run on Windows with an NVIDIA card (step 11); a later commit records it.

## Problem

H3 is the slowest thing the app makes on Windows and Linux: on a 10 GB card a 5 s clip at 1280×704 takes about 8 minutes and a 5 s clip upscaled to 1920×1088 about 11. Attention takes a growing share of every forward as clips get bigger. On Linux it runs on PyTorch's flash attention in bf16. The Windows PyTorch wheels have no FlashAttention (see `backends/audio/yue2_attention.py`), so Windows probably runs the memory-efficient kernel today, which was about 1.5× slower than flash at the kernel level in the spike's floor arm. The gain there is probably larger than measured here; nothing ran on Windows.

The earlier [LTX-2.5 and MiniMax H3](archive/ltx-2.5.md) spike tried SageAttention (INT8 attention) on H3 and left it out. That verdict doesn't hold: it ran only at 864×480, where INT8 attention gains least, with a PSNR bar (30 dB against SDPA) that no faster kernel clears in an 8-step sampler, no measured noise floor and no visual review.

## What was measured

A throwaway harness outside the repository ran the shipped H3 path (stored `h3@q4` copy, chunked feed-forward, pinned streaming) on a snapshot of the code, with only the transformer's attention changed. 8 steps, audio on, the same seed per prompt in every arm, one machine: a 10 GB Ampere card on Linux, torch 2.14.1 with CUDA 13.2, diffusers 0.42.0.

| Arm | What it is |
|---|---|
| SDPA | Today on Linux: PyTorch flash attention. |
| Sage | SageAttention 2.2.0, built from source. |
| Sage (Hub) | The same kernel as the prebuilt Hub build, through diffusers' `sage_hub` backend. |
| comfy-kitchen | `comfy-kitchen` 0.2.42, `int8_attention`. |
| Floor | SDPA's memory-efficient kernel: a different SDPA kernel nobody would call a quality loss, to show how far two correct kernels drift apart. |

Four prompts (P1 slow aerial landscape, P2 fast mountain biking, P3 close-up of a face, P4 a night street with a readable neon sign). Clip sizes: 5 s is 124 frames, 8 s is 192, 10 s is 243. Each clip ran once. Every attention call was counted to prove which kernel ran: 416 calls per 1280×704, 5 s clip and 624 per upscaled one, all on the arm's kernel, while the VAEs' attention (7,056 and 15,120 calls) stayed on SDPA in every arm.

At the kernel level, one attention call (a forward makes 52: 50 blocks and 2 refiner layers) at 15,499 and at 33,074 tokens takes SDPA 113.9 ms and 519.3 ms, Sage 62.2 ms and 276.6 ms (1.83× and 1.88×). At 15,499 tokens that is 52 × (113.9 − 62.2) ms ≈ 2.7 s saved per forward, against 2.6 s measured (17.13 − 14.53 s at 14,985 rows). The floor kernel is slower than SDPA (174.9 ms and 791.8 ms per call), so its clips are used for quality only.

## Results

### Speed

Generation time is the app's own figure (text encode, copy load, denoise, decode, mux; no model load). Sage's range is across the four prompts; comfy-kitchen ran P1 and P3 at 1280×704 and P4 upscaled. Users see about 20% less wall time once model load and the other fixed parts are counted; the per-clip figures below are as measured.

| Clip | SDPA | Sage | Sage, less | comfy-kitchen | comfy-kitchen, less |
|---|---|---|---|---|---|
| 864×480, 5 s | 214.8 s (3.6 min) | 194.0 s | 9.7% | not run | |
| 1280×704, 5 s | 492.6–502.5 s (8.2–8.4 min) | 397.2–399.8 s | 19.1–20.7% | 373.4–373.8 s | 24.1–24.2% |
| 1280×704, 8 s | 925.8 s (15.4 min) | 707.8 s | 23.5% | not run | |
| 1920×1088, 5 s, upscaled 2× | 662.5–673.5 s (11.0–11.2 min) | 541.6–547.9 s | 17.5–19.4% | 507.6 s | 23.5% |
| 1920×1088, 10 s, upscaled 2× | 1557.4 s (26.0 min) | 1208.5 s | 22.4% | not run | |

What the transformer's forwards took, median seconds per forward by token rows (P1 at 1280×704 and below, P4 in the 5 s upscale, P1 in the 10 s upscale):

| Rows | Where | SDPA | Sage | Sage / SDPA | comfy-kitchen | comfy-kitchen / SDPA |
|---|---|---|---|---|---|---|
| 14,985 | 864×480, 5 s | 17.13 | 14.53 | 0.848 | | |
| 18,870 | Upscale 5 s, first stage | 23.18 | 19.02 | 0.821 | 18.08 | 0.780 |
| 32,560 | 1280×704, 5 s | 49.50 | 37.34 | 0.755 | 34.51 | 0.697 |
| 36,720 | Upscale 10 s, first stage | 60.58 | 44.77 | 0.739 | | |
| 44,880 | Upscale refine | 80.71 | 58.12 | 0.720 | 51.80 | 0.642 |
| 50,160 | 1280×704, 8 s | 100.34 | 72.46 | 0.722 | | |

The gain grows with size because attention grows with the square of the rows. The rest of a clip (text encode, load, decode) is unchanged, about 97 s at 1280×704, 5 s and 155 s upscaled.

The upscale, split into its two stages (1920×1088, 5 s, P4; the sum of the stage's forwards, seconds):

| Stage | SDPA | Sage | comfy-kitchen |
|---|---|---|---|
| First stage, 8 forwards at 18,870 rows | 185.4 | 153.5 | 144.7 |
| Refine at full size, 4 forwards at 44,880 rows | 322.8 | 232.5 | 207.2 |
| Everything else | 155.3 | 156.2 | 155.7 |
| Generation total | 663.5 | 542.2 | 507.6 |

GPU memory: the peak allocated memory is the same in every arm of a clip to two decimals, so INT8 attention costs none (GiB; reserved peaks differ by at most 0.1).

| Clip | Peak allocated | App's estimate |
|---|---|---|
| 864×480, 5 s | 4.98 | 4.92 |
| 1280×704, 5 s | 6.24 | 6.16 |
| 1280×704, 8 s | 8.41 | 8.71 |
| 1920×1088, 5 s, upscaled | 7.72 | 7.90 |
| 1920×1088, 10 s, upscaled | 7.72 | 7.90 |

The estimate is 0.06–0.08 GiB low at the two smaller sizes, with SDPA as with INT8; that is not caused by this change.

### Quality against today's output

Luma PSNR (dB, higher is closer) and SSIM against the SDPA clip of the same prompt and seed. In an 8-step sampler any change to the arithmetic makes the clip drift, so these numbers measure how far a clip drifts from SDPA, not how good it is. The floor shows the drift of a kernel change nobody would object to.

| Clip | Prompt | Sage | Floor | comfy-kitchen |
|---|---|---|---|---|
| 864×480, 5 s | P1 | 27.50 / 0.897 | | |
| 1280×704, 5 s | P1 | 34.67 / 0.949 | 36.82 / 0.956 | 29.13 / 0.909 |
| 1280×704, 5 s | P2 | 18.31 / 0.364 | | |
| 1280×704, 5 s | P3 | 28.38 / 0.833 | | 27.97 / 0.842 |
| 1280×704, 5 s | P4 | 24.35 / 0.765 | 28.48 / 0.844 | |
| 1920×1088, 5 s, upscaled | P1 | 30.16 / 0.908 | | |
| 1920×1088, 5 s, upscaled | P2 | 22.20 / 0.671 | | |
| 1920×1088, 5 s, upscaled | P3 | 24.69 / 0.755 | | |
| 1920×1088, 5 s, upscaled | P4 | 20.88 / 0.627 | | 20.32 / 0.630 |
| 1280×704, 8 s | P1 | 34.18 / 0.923 | | |
| 1920×1088, 10 s, upscaled | P1 | 28.53 / 0.894 | | |

Where a floor ran (1280×704, P1 and P4), Sage drifts further from SDPA than the floor does, and comfy-kitchen does on P1 (it has no 1280×704 P4 run). comfy-kitchen is clearly further than Sage on P1 (29.1 against 34.7 dB, SSIM 0.909 against 0.949) and about the same on P3 and P4. So the blind review, not PSNR, is the quality evidence.

### Blind review

Each pair was shown as a contact sheet and both videos in random order, rated "A better", "same" or "B better".

| Pairs | Rated | Result |
|---|---|---|
| SDPA against Sage: every size and prompt above except the 10 s upscale | 10 | 10 "same" |
| SDPA against comfy-kitchen: 1280×704 P1 and P3, upscaled P4 | 3 | 3 "same" |
| SDPA against Sage, 1920×1088, 10 s | 0 | Never rated: the reviewer moved on before it |

comfy-kitchen's quality therefore rests on three blind pairs: P1 and P3 at 1280×704, 5 s, and P4 at 1920×1088, 5 s, upscaled, on one machine. The fast-motion prompt (P2) was never run with comfy-kitchen, and it is where Sage drifted most (18.31 dB) and where the reviewer noted a blend.

Two notes came with a "same" rating, both on the INT8 side, both judged by the reviewer to be the model's own behaviour:

- 1280×704, 5 s, P2 (fast biking): a visible blend or artifact in the Sage clip.
- 1920×1088, 5 s, upscaled, P4 (text): the water's physics looked a little odd in the comfy-kitchen clip.

Neither is evidence against the kernel, but they are the two things to look for in the first real use (see Open items).

### The Hub build

At 1280×704, 5 s, P1 the Hub build of Sage (prebuilt for torch 2.14 with CUDA 13.2) produced a video identical to the source build (every frame's PSNR infinite), in 397.7 s against 397.4 s, with a median forward of 37.41 s against 37.34 s and the same peak memory. The Hub build is the same kernel; the choice between them is about distribution.

## Decision

Ship comfy-kitchen's INT8 attention for the H3 transformer on Windows and Linux, on every card it supports, RTX 50 included. It was the fastest arm (23.5–24.2% less time per clip, against 17.5–20.7% for Sage on the same sizes), rated "same" on all three blind pairs, adds no GPU memory, and installs from PyPI on both platforms with no build step. The evidence for its quality is thin: three pairs and one machine, with the fast-motion prompt untested. SageAttention through the Hub kernel is the documented alternative, not the choice.

## Why comfy-kitchen

| Route | Windows | Linux | GPUs | Notes |
|---|---|---|---|---|
| **comfy-kitchen** 0.2.42 (PyPI, Apache-2.0, Comfy-Org) | Wheels for amd64 and arm64 | Wheels for x86_64 and aarch64 | Compute capability 7.5 and up (RTX 20 to 50): CUDA archs 7.5, 8.0, 8.9, 10.0, 12.0, and 9.0 on Linux | Per platform: `cp310`, `cp311` and `cp312-abi3` wheels (so Python 3.14 uses the abi3 one), plus a pure-Python wheel that installs without the extension and would fall back. No libtorch linkage, custom ops through `torch.library`, so no coupling to a torch build. No required dependencies. About 77 MB (Linux) and 73 MB (Windows) to download, about 215 MB installed on Linux, 178 MB of it an unused HIP library. ComfyUI ships it as `--use-ck-attention`. No trust flag. Measured here. |
| Hub kernel `SageAttention/sage-attention` v3, through `kernels` | No build on any branch | 24 variants, torch 2.10 to 2.15; torch 2.14 has CUDA 13.0 and 13.2 | Archs 8.0, 8.9 and 9.0a: RTX 30 (through 8.0) and 40, not RTX 20 or 50 | Prebuilt, no compile. Needs `DIFFUSERS_TRUST_REMOTE_KERNELS`, a global flag that trusts every untrusted kernel repo, not just Sage. The build's signature points to a build workflow at a source commit that is not in the upstream SageAttention repository. diffusers pins `version=3` with no revision, so it follows a moving branch; an exact pin needs `kernels` called directly with a lockfile. Triton has to come from us. Measured here, identical to the source build. |
| Third-party wheels (woct0rdho `2.2.0-windows.post6`, SageGP 1.0.3) | Yes (cu128 and cu130) | SageGP only | RTX 30 and up; RTX 20 unclear (Wan2GP uses Sage 1.0.6 there) | Single-maintainer forks; no cu132 build, untested with torch 2.14.1 and CUDA 13.2. |
| Our own wheels | We would build them | We would build them | | We would own a build matrix of torch, CUDA and OS for every bump. Not tried. |
| Vendored Triton kernels | Needs `triton-windows` | Yes | The Triton path serves sm86 (INT8 QK, FP16 PV) | We would carry and track kernel code. Not tried. |
| User builds | Not realistic | Not realistic | | The first spike needed a patch to the build script. |

Linux users get PyPI's torch built for CUDA 13.0, which still has the cuBLASLt 13 the kernel loads (driver 580 or newer); Windows gets the cu132 build. The kernel's check, `int8_attention_is_available`, tests only compute capability 7.5 or above and that the extension loaded; cuBLASLt is loaded lazily for the INT8 matrix multiplies, and both torch builds ship it.

**Maintenance.** comfy-kitchen is 0.x with 49 releases in about 11 months and 181 open issues. `int8_attention` landed in August and was last changed on 27 September; a row-limit bug in it was fixed on 28 September. Comfy-Org makes comfy-kitchen's INT8 attention the default in its own H3 checkpoints. The pin is exact and moves deliberately, with one clip run on each bump.

**Licence.** Apache-2.0, with a NOTICE file in the wheel. The app installs it from PyPI (the launcher runs `uv tool install`), so nothing is redistributed. `THIRD_PARTY_LICENSES.md` lists it, and the copied diffusers method (below).

Upstream issues on SageAttention (thu-ml) include black or NaN output on RTX 50 (#164), wrong output on sm120 with CUDA graphs (#392), temporal flicker in video (#367) and a disabled sm90 backend in diffusers after confetti noise. Most come from its per-architecture FP8 paths and carry over less to comfy-kitchen's INT8 kernel, which is pure INT8 with fp32 softmax on every architecture. The one issue specific to comfy-kitchen is its #120 (see Open items).

## Build plan

Windows and Linux. macOS is unchanged: MLX has its own attention.

1. **Dependency.** `comfy-kitchen==0.2.42; sys_platform != 'darwin'` in `pyproject.toml`, then `uv lock` and `scripts/check_wheel_resolves.sh` for the three targets. No launcher release is needed; a fresh install grows by about 215 MB.
2. **A processor, not a backend.** A new `backends/cuda/video/h3/attention.py` holds a small attention processor for the H3 transformer: a copy of diffusers' `MiniMaxH3AttnProcessor.__call__` (fused or separate projections, query and key norms, rotary embedding, output projection) with the attention call replaced by `comfy_kitchen.int8_attention` on `[B, H, S, D]` tensors (transposed from diffusers' `[B, S, H, D]`), `scale=None` (the kernel's default, `head_dim**-0.5`, is SDPA's) and a mask, if one arrives, passed to the kernel's `attn_mask` (same `[B, H, Sq, Skv]` broadcast shape and bool or float dtypes as SDPA). No refusals: dropout is hard-coded to 0.0 and the kernel checks the head dimension itself. An install function calls `transformer.set_attn_processor(processor)` and returns nothing. Chosen over the spike's router, which replaced the transformer module's `dispatch_attention_fn` name, because a processor is diffusers' public extension point and patches nothing. diffusers' backend registry can't take a new backend: it is keyed by a fixed enum. The cost is the copied method, which follows `diffusers==0.42.0` (pinned).
3. **Public API only.** `comfy_kitchen.int8_attention` and `comfy_kitchen.int8_attention_is_available`, both in `__all__`, not the `sage_attention` module the spike called. `comfy_kitchen` is imported inside the install function, so importing the backend needs no comfy-kitchen.
4. **The VAEs stay on SDPA.** Nothing in the app calls `set_attention_backend`, and the processor leaves the process-global backend alone, so there is nothing to reset.
5. **Where it is called.** `_load_transformer` in `backends/cuda/video/h3/backend.py`, the one place the CUDA H3 backend creates the transformer, so every mode (text to video, image to video, extend, upscale refine, references) gets it. Platform selection stays in `backends/__init__.py`; this code runs only because that module already chose the CUDA H3 backend.
6. **No setting.** Install when `int8_attention_is_available(device)` is true. Below sm75 the transformer keeps SDPA silently: an older card is expected, not a fault. When the kernel is unavailable and comfy-kitchen recorded an extension load error (`comfy_kitchen.backends.cuda._EXT_ERROR`), `warnings.warn` it once, documented in troubleshooting, and carry on with SDPA. comfy-kitchen is a hard, exactly pinned dependency on every platform but macOS, so its import is not guarded.
7. **Time estimate.** Today's model is already high against today's SDPA runs: 555 s predicted against 493–503 s measured at 1280×704, 5 s, 277 against 215 s at 864×480, 780 against 663 s upscaled. The non-forward part is modelled as about 159 s at 1280×704 (`_CUDA_FIXED_SECONDS` 116, decode 42.4, export 0.8) against about 97 s measured. First decide whether `_CUDA_FIXED_SECONDS` is stale or the spike ran warm. Then refit `_CUDA_FORWARD_SECONDS` and `_CUDA_LINEAR_SHARE` (`_CUDA_C1` and `_CUDA_C2` follow) from the three comfy-kitchen forward medians (18.08 s at 18,870 rows, 34.51 s at 32,560, 51.80 s at 44,880). A first fit gives 8.14e-4 s per row and 7.57e-9 s per row squared, 14.44 s per forward at 15,499 rows, a linear share of 0.874 and residuals under 0.03 s. `_CUDA_LORA_FORWARD_FACTOR` (1.08) stays at its SDPA fit.
8. **Tests for the estimate.** The pins in `tests/video/test_h3_memory.py` are SDPA runs (279, 597 and 790 s; upscale 424, 598 and 1,069 s). Replace them with INT8 runs measured the same way and named in the test: 864×480, 5 s; 1280×704, 5 s and 8 s; and one upscale. Measured numbers are not edited to match the model.
9. **Docs.**
   - `docs/reference/models.md`, H3 on Windows and Linux: re-measure the measured figures ("`l` 1280×704 about 9 min"; "10 s at 864×480 took about 9 minutes, 14 s about 13") with INT8 attention, and let the estimated one ("an upscaled `l` clip is estimated at about 5½ minutes") follow the refit. User-facing text says about a quarter less time at 1280×704 and larger.
   - `docs/developer/backends.md`, "MiniMax H3 on CUDA": describe the comfy-kitchen processor and its SDPA fallback, and add `cuda/video/h3/attention.py` to what to re-check after a diffusers upgrade.
   - `CHANGELOG.md` under `[Unreleased]`, and `THIRD_PARTY_LICENSES.md` entries for comfy-kitchen and for the diffusers `MiniMaxH3AttnProcessor.__call__` it copies (Apache-2.0).
10. **Tests for the install.** CI runs on macOS, where comfy-kitchen isn't installed, so tests inject a fake with `monkeypatch.setitem(sys.modules, "comfy_kitchen", ...)`. No real kernel runs.
    - The install leaves the processors alone when the kernel is unavailable (with the warning when comfy-kitchen recorded a load error, without it below sm75), and sets the processor on all 52 entries of `transformer.attn_processors` when it is available.
    - The processor matches the stock one on a small random layer on the CPU, with the fake `int8_attention` calling `F.scaled_dot_product_attention` on `[B, H, S, D]`, which catches a wrong transpose.
    - The processor forwards a mask to the kernel and matches the stock one with that mask.
    - `_load_transformer` installs it, and the global attention backend is unchanged.
11. **Windows test.** Still needed: one H3 clip, made with the released app, on a Windows machine with an NVIDIA card. It passes when the clip shows no WARNING "MiniMax H3 is using its standard attention: the INT8 attention kernel could not load: …", takes about the app's estimate (today's attention would be about a quarter slower at 1280×704) and looks right. A later commit records the result.
12. **When the Windows test passes,** set the status to Done, link the release, and move this file to `archive/`.

## Open items

- **RTX 50 is enabled and carries a known risk.** There is no capability ceiling. comfy-kitchen's issue #120 has three reports of "GPU lost, reboot to recover" on an RTX 5060 Ti and a 5070 Ti, on Windows, with INT8 attention on MiniMax H3; the latest is 5 November on torch 2.14.1 with CUDA 13.0, and SDPA was stable. ComfyUI's #17332 reports whole-PC resets with `--use-ck-attention` on an RTX PRO 6000 Blackwell on Windows. The counterpoint: the kernel is pure INT8 with fp32 softmax on every architecture (no FP8 matrix multiplies), so most of SageAttention's RTX 50 issues don't apply. Revisit on reports.
- **RTX 20 and 40 are untested.** Everything was measured on one 10 GB Ampere card (sm86). The wheel covers these cards, and the install falls back to SDPA below sm75.
- **Odd motion or physics.** The two reviewer notes (a blend in fast motion, odd water physics) are the things to check first on real clips, with an SDPA run of the same seed beside them. The fast-motion prompt was never run with comfy-kitchen. If either repeats, this decision is revisited; a setting to turn it off is left out until then.
- **comfy-kitchen at the other sizes.** It ran at three sizes; 864×480, 1280×704 at 8 s and the 10 s upscale ran with Sage only. The refit in step 7 uses the three it has.
- **LTX** could get the same treatment, H3 only for now. comfy-kitchen's `int8_attention` accepts boolean and float masks (it routes them to `int8_attention_masked`); the refusal of LTX's cross-attention mask was Sage's. So LTX may qualify in full. Untested.
- **INT8 linears** are the next step now that attention is faster: see [INT8 weights for the H3 linear layers](h3-int8-linears.md).
