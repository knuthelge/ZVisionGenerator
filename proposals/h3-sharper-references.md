# Sharper MiniMax H3 clips with reference images

**Status:** In progress (2026-12-04: built; macOS check needed)

## What the user sees

An H3 clip made with `<Picture 1>` / `<Picture 2>` comes out soft and waxy next to the same kind of clip without references. Knit, engraving, skin and background detail smooth over, and the picture looks hazy and low in contrast. Continuing it with Extend or Auto chain keeps that look but adds little blur of its own.

The change: reference jobs use a different turbo LoRA and shift. Clips get visibly crisper at the same speed and memory. The extra download is 1.5 GB, and the Ref2VA copy is rebuilt once, automatically. Nothing changes for clips without references.

## Cause, measured

Spike on a 10 GB card, Windows/Linux backend, size `l` (1280×704), 8 steps, 56 frames (plus 124-frame and Extend runs). The prompts and seeds were fixed. The reference pictures (a person and an object) were made with the app. Each comparison used the same prompt and seed, and was judged blind from 100% frame crops under shuffled labels before the key was read. An edge-based sharpness number (Laplacian variance) did **not** track the softness: cobbles and awnings dominate it. Only the blind crops did.

| Suspect | Test | Result |
|---|---|---|
| The reference model path | 5 s clips with and without references; Extend of each | References clearly softer and hazier at every point. Extend adds little. |
| Reference size (1024 px resize) | References shrunk to 512 px first | Not softer. Not a cause. |
| The 6-bit `ref2va_pruned_w6a8` file (re-quantized to NF4) | The same LoRA on `ref2va_pruned_bf16` (40 GB) | Slightly crisper (2/2 blind) but small. |
| The Ref2VA turbo LoRA `ref2v_turbo_8step_v1.1` | `ref2v` v1.0; FL2V v1.0; **FL2V v1.2** | v1.1 is the softest. FL2V v1.0 is no better. v1.0 and FL2V v1.2 are clearly better. |
| Shift with FL2V v1.2 | Shift 6 (today's) vs 12 (lightx2v's for v1.2) | 12 is crisper. 6 still beats today's setup. |

Blind rankings, best first. "Today" is `w6a8` with `ref2v` v1.1 at shift 6.

- Seed 1234: FL2V v1.2 at shift 12 on `w6a8` ≈ the same on `bf16` > `ref2v` v1.0 on `w6a8` > today. Separately: FL2V v1.2 at shift 12 > FL2V v1.2 at shift 6 > today.
- Seed 777: FL2V v1.2 at shift 12 on `w6a8` > today. `ref2v` v1.0 on `bf16` > FL2V v1.2 at shift 12 on `bf16` > `bf16` with v1.1 > today.

FL2V v1.2 at shift 12 wins against today on both seeds and is the only candidate that needs no new transformer file. Likeness (hair, sweater pattern, lantern) holds in every arm. Render time is unchanged (about 250 s per clip in every arm).

FL2V v1.2 on the normal (no-reference) model was compared with today's FL2V v1.0 and came out a tie, so the normal model keeps its LoRA.

Outside evidence agrees. lightx2v says FL2V 8-step v1.2 targets "visual clarity" and also supports Ref2VA, at strength 1.0 with shift 12/3 ([discussion #62](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/62)). Users report that the Ref2V turbo LoRAs blur and that v1.1 is worse than v1.0 (discussions [#33](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/33), [#49](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/49), [#57](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/57)). No Ref2V v1.2 and no distilled Ref2VA checkpoint exist.

## Proposed change

Reference jobs get a turbo LoRA, strength and schedule of their own. Everything else stays.

- `utils/model_metadata.yaml`, h3 family:
  - The `ref2va_lora` companion becomes `lightx2v/Minimax-h3-Turbo@ff0edf44…`, file `minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors` (1.5 GB). Same repository and terms as the LoRAs used today.
  - New `reference_lora_scale: 1.0`. v1.2 has per-module alpha equal to its rank, so 1.0 is its own strength. Today's `lora_scale: 0.0625` is v1.0's alpha/rank.
  - New `reference_schedules`: 8 and 4 steps, video shift 12, audio shift 3. Both shifts must change together, because the 4-step fold keys have to be a subset of the 8-step ones.
  - Fix the `schedules: # Windows/Linux` comment: macOS reads them too.
- `utils/h3_preset.py`: both presets carry `reference_lora_scale` and `reference_schedules`.
- One swap point per platform. The backend replaces the preset's `schedules` and `lora_scale` with the reference ones (`dataclasses.replace`) before anything reads them. Sampling, fold keys, the copy manifest and the refine all follow from there. Superseded by the partition rule under "Decided and built": the swap follows the partition of the weights that load, not whether the job has references.
  - Windows/Linux: `backends/cuda/video/h3/backend.py`, the `references` branch of `load_model` (~line 815).
  - macOS: `backends/mac/h3_video.py`, the `references` branch (~line 706). It passes the reference scale to `ensure_ref2va_copy`, which already takes one, and the reference schedules to `_H3MlxModel`.
- The stored Ref2VA copies (`h3@ref2va-q4`, `h3@ref2va-q8`) rebuild once on their own, because their manifests hold the LoRA, the scale and the fold keys.
- `CHANGELOG.md` under `[Unreleased]`: the **References on MiniMax H3 video** entry, which names the converter's reference-model choice. The models reference lists the new file.
- Tests: the contract test of the metadata pins the new keys, and the backend tests check that a references load runs the reference schedule and scale on both platforms.

### macOS

The Ref2VA copy on macOS merges the LoRA into its INT8 weights (`backends/mac/h3_converted.py`). That merge already reads v1.2: `.default.` names, `.alpha` tensors (dropped losslessly at alpha = rank), and the `adaln_proj` and `norm_out` targets, which it merges by name before quantizing. The normal model's runtime adapter (the vendored `TurboLoRAProvider`) would **refuse** v1.2, but it is not touched, because the normal model keeps v1.0. This is the main reason the change is reference-only and not family-wide.

macOS needs one run on a Mac before release: a reference clip at shift 12 after the copy rebuild, compared with one from today.

## Also: your own H3 model and references

Before this, a converted H3 fine-tune was silently swapped for stock's Ref2VA model on a job with references, on both platforms. A Ref2VA fine-tune shipped as a ComfyUI single file can't be told from an FL2VA one, so it converted as a normal model, and a job with references never ran the model the user had picked.

### Decided and built

- **The choice is explicit, when converting.** `ziv-model model --model-type h3 --reference-model` (refused for other model types), and **Fine-tune of the reference model** on the Models page (shown for H3 only; the web field is `reference`). Normal is the default. Nothing is detected, and no names are read.
- **A reference conversion** records `"partition": "reference"` in the folder manifest (no key means normal) and is built exactly like stock's Ref2VA copy: the reference turbo LoRA at `reference_lora_scale`, fold keys for `reference_schedules` on Windows/Linux, merged before quantizing on macOS. With **Already step-distilled** nothing is merged but the partition is still recorded. The conversion and `ensure_ref2va_copy` share one writer (`write_converted` on Windows/Linux, `_write` on macOS).
- **The model picked is the model that runs.** One rule, `utils/h3_preset.job_preset`, shared by both platforms and applied at the two swap points: the preset follows the partition of the weights that load. Stock `h3` runs the normal preset without pictures and its Ref2VA copy with the reference preset with them. A converted reference model runs the reference preset for every job, with or without pictures. A converted normal model with pictures runs itself with the normal preset, the pictures held in the Ref2VA layout and task tag; stock's Ref2VA copy is never built or downloaded for it.
- **Downloads.** The plan adds the `ref2va` and `ref2va_lora` companions only for a job with references on a model that is not a converted folder.

### Detector measured and rejected

A weights-based detector was researched. A norm fingerprint gives an exact 0 or 1 on stock files and on LoRA-merged ones. Public "ref2va" checkpoints, however, include FL2VA weights under ref2va names and deliberate hybrids, so what the person intends can't be read from the weights.

### Not done

Ref2VA folder layouts (MiniMax's native Ref2VA partition and diffusers' `transformer_ref/`) are still refused by the converter; a reference fine-tune converts from a single file.

## Not adopted

- **The `ref2va_pruned_bf16` file (40 GB, about 24 GB more than today).** A small gain with today's LoRA, and none with FL2V v1.2, where `w6a8` and `bf16` ranked equal. Not worth 24 GB more.
- **FL2V v1.2 on both models.** No visible gain on normal clips, and the macOS runtime adapter can't take it without a vendored update.
- **`ref2v` v1.0 instead of FL2V v1.2.** Also better than today (it won one seed outright), but it keeps the Ref2V line that lightx2v no longer develops, and it has no shift recommendation for v1.1 or later.
- **Taobao's PTD-RefAsymOPD Ref2VA LoRA.** Native to Ref2VA, and its card claims sharper and "less plastic" results. It is a per-step LoRA set with extra output heads (11 GB) and needs its own sampler, which is new code on both platforms. Revisit if FL2V v1.2 is not enough.
- **Reference size and PNG versus JPEG.** Neither changes the result. Pictures are decoded to pixels before the model sees them.

## Open

- A macOS run (see above). The H3 upscale with references at shift 12 was checked on Windows/Linux: the refine runs the tail of the reference schedule and looks natural.
