# HDR copies of videos

**Status:** Done (2026-11-26; built on `feat/hdr`). The colour-label fix landed first, as its own commit.

## Problem

Every clip the app makes is SDR. On an HDR screen it looks flat next to real HDR footage: sky, sun, windows, snow and lamps stop at the same white as a sheet of paper. A model-free curve turns a finished clip into HDR in seconds, and it held up when checked by eye on an HDR display.

A related bug shows up on the way. The video writers convert RGB to YUV with the BT.601 matrix and label nothing, and players read an unlabelled clip as BT.709, so the colours on screen are slightly off from what the model made. The HDR conversion needs the true colours as input, so this is fixed first.

## What the user sees

**Starting it**
- **Computer (mouse, any window size).** **HDR ▾** follows **Upscale** in the viewer's toolbar. It opens a small menu with **Natural** and **Vivid**, each with a one-line hint. Natural brightens highlights and leaves the rest as it was; Vivid also brightens strong colours (neon, sunset glow) and leaves skin alone.
- **Tablet (touch).** The same button in the viewer's dock.
- **Phone.** The four slots stay Reuse, Extend, Download and More. **HDR** is a section of the **More** sheet, after Upscale, with the same two choices.
- The file panel (⋯, right-click, press and hold) lists the same choices.
- HDR isn't offered on an HDR copy. There is no keyboard shortcut and no HDR tag on tiles.

**After the click** a toast names the file and the look (or its place in the queue), and the app opens the Workspace, as it does for Upscale. A video the job can't take (HDR, a variable frame rate, interlaced, non-square pixels, unreadable) gives an error toast with the reason instead.

**In the Workspace** the job has the usual card, queue entry, run log and phone job bar, shown as a gallery upscale is: **HDR**, **Making HDR video**, the source file, one progress ring over the whole job, a plain caption with the look, and **Cancel**. There is no time left, no frame count and no "Load model" step: it takes a few seconds, about 3 s (Natural) or 5 s (Vivid) for a 10 s 720p clip on a GPU. Cancel or a failure leaves no file.

**The result**
- `<name>_hdr.mp4` beside the original (`_hdr_2.mp4` on a repeat): HLG in BT.2020, 10-bit HEVC (`hvc1`), with the original's sound. The original is never changed.
- It is its own gallery item. Details show **Made from**, linking to the original, and **HDR: Natural** (or Vivid). **Reuse settings** loads the original's settings.
- On the copy, **Extend** is greyed with "HDR copies can't be extended. Extend the original.", and neither **Upscale** nor **HDR** is offered.
- Its thumbnail, poster, hover sheet and frame grabs are tone-mapped to SDR, so they look like the original rather than grey.
- It plays as HDR where the browser and screen can (Safari on Mac, iPhone and iPad; Chrome or Edge with HEVC). On a screen that can't show HDR, the viewer shows one line, "This screen can't show HDR. View it on an HDR screen.", with no buttons.

**Colour fix.** New clips from every model on every platform are converted and labelled as BT.709, so what plays is what the model made. Old clips are not changed.

## Evidence

From a prototype that is not in the repository, with contact sheets and checks on an HDR display.

- **Natural** is based on ITU-R BT.2446-1 Method B and is display-referred:
  - Linearise with BT.1886; scale to 203 nits with a gamma of 1.15.
  - A luminance-only gain that keeps RGB ratios, above a knee at SDR signal 0.70 with a quadratic blend and a multiplier of 7.39 (SDR white reaches 1000 nits before the cap).
  - A soft cap from 800 to 1000 nits (white lands at about 930), then the exact BT.2100 inverse HLG EOTF at 1000 nits.
  - The lower 70 % of the signal stays on the standard curve. The median share of pixels above 203 nits over eight clips is 4.9 %.
- **Anti-banding.** A 1-code step of the 8-bit source becomes up to about 2 ΔE ITP above the knee. Before the curve, bright codes are de-quantised by an edge-preserving smoothing (Gaussian sigma 24 px, tolerance 6 codes, mask smoothstep(0.55, 0.70) on the brightest channel); after it, ±1 LSB 10-bit TPDF dither under the same mask. It cut the share of one-code contours that become steps of 1 ΔE or more by 78–84 % on three sky clips (26.3 → 5.7 %, 4.9 → 0.8 %, 7.5 → 1.3 %). Shadows and midtones are bit-identical before encoding.
- **Vivid** adds a soft colour key to Natural, so saturated colours that are dark in luminance rise too:
  - A colour gain from the brightest channel, gated by saturation, with skin hues protected.
  - Cleaned up so it holds still in motion: a self-guided filter on the key, a 7×7 closing and a 2 px blur of the gain field, skin protection relaxed within about 4 px of strong colour (no dark rims round bright letters), and the gain field and skin weight smoothed over time across the whole clip (±12 frames, motion-adaptive, so cuts and moving edges don't ghost).
  - A max-channel soft limiter in the HLG writer, so saturated highlights don't clip per channel.
  - Measured: saturated pixels on a neon clip rise from 10.8 to 29.9 nits mean (sunset glow 31.6 to 93.1); skin on a face clip moves 0.15 ΔE ITP; greys are Natural's within 0.2 %; flicker on boosted colours is at most 1.2× Natural's (without the time smoothing it was up to 2×); no new banding on the sky clips.
- **Speed** for a 10 s 1280x704 clip, whole pipeline with x265 `ultrafast` CRF 14, on an NVIDIA GPU: Natural 3.1 s, Vivid 4.9 s. MPS not measured. Vivid's time smoothing looks 12 frames ahead, so it reads the clip twice: once to build a half-resolution colour field (about 0.4 GB at that size), once to convert. Holding full-resolution frames and field for the whole clip, as the prototype did, would take about 1.5 GB, and about 6 GB for a 2× upscaled clip.
- **The colour bug.** `backends/cuda/video/encode.py` (PyAV) and `backends/mac/h3_video.py::_write_clip` convert with ffmpeg's default (BT.601) and label nothing; so does the vendored macOS LTX writer (`ltx_core_mlx…video_vae.build_ffmpeg_command`). Stills already follow the players (`utils/video_frame.py`), and Extend segments and splices already follow their source's tags (`utils/video_splice.py`).
- **Stills of HLG files.** Tagged clips skip the stills' colour filter, so an HLG file's stills come out flat and grey.
- **The `hvc1` tag** survives the final stream-copy mux that adds the sound and the settings (checked on an HLG test file).

## Proposed change

### 1. Colour labels (first commit)
- **CUDA:** `encode_video` converts with the BT.709 matrix at limited range and tags the stream bt709 for primaries, transfer and matrix.
- **macOS H3:** `_write_clip` passes the bt709 tags to `build_segment_command`, whose colour filter converts and stamps them.
- **macOS LTX:** the vendored writer is not edited. The first generation in a process replaces `build_ffmpeg_command` in the two vendored modules that call it by name; the replacement adds the BT.709 filter just before the output path. A contract test pins what it relies on: the signature, no `-vf` in the vendored argv, the output path last, and the call-time lookups.
- **Segments** (Extend, file upscale, splice) keep following their source's tags, as today.
- **The decode rule**, written down once: pixels turned into something new are converted by the clip's tag; stills and frame grabs read an untagged clip as BT.709, as players do, while the HDR input reads it with ffmpeg's default (BT.601), the matrix the app's old writers used; frames written back with the source's tags keep ffmpeg's default both ways.

### 2. The conversion
- Plain torch in `processing/` (the curve, anti-banding, Vivid's colour key), one code path for CUDA and MPS. The device comes from `backends/__init__.py::hdr_device()`: CUDA on Windows and Linux, MPS on macOS. No config keys: the two looks are constants.
- Frames are decoded by the HDR input's decode rule (a tagged clip by its tags, an untagged one as BT.601) and converted in chunks. Natural streams once. Vivid reads the clip once for its colour field, smooths it over time, then reads it again to convert, keeping only the half-resolution field on the GPU: two passes are the simplest design whose memory stays bounded.
- The encode runs through the ffmpeg CLI (PyAV isn't installed on macOS): libx265 `ultrafast`, CRF 14, `yuv420p10le`, `-tag:v hvc1`, HLG and BT.2020 tags in the container and the stream.

### 3. The job
- It reuses the gallery video upscale's job shell (progress events, Cancel, the work folder, the sound, the final mux with the settings and a unique name) and its source check with its own message ("… can't be made HDR: …"). The shell is generalised where it is, in `video_file_upscale_runner.py` (its job record takes the file suffix, the stage, the failure message and a settings builder), so the upscale and its tests don't change.
- `POST /api/hdr` takes `{asset_id, look}` with `look` `natural` or `vivid`, and queues an exclusive `hdr` job that supports Cancel and is logged in the job log.

### 4. Recorded settings and the gallery
- The copy keeps the source's settings unchanged, plus `copied_from` (so **Made from** and Reuse work as for an Adjust copy) and `generation.hdr = {look}`.
- The gallery needs no new field: `generation.hdr` marks an HDR copy. On it the gallery offers no upscale and greys Extend with its reason, and the Web UI hides the HDR menu and shows the screen note and the look in Details.
- `frame_color_filter` maps HLG stills to SDR with a 3D LUT built from the copy's own curve (ffmpeg's `lut3d`, applied after `scale` has read the BT.2020 matrix into RGB), so one function covers the thumbnail, poster, sprite and frame grabs. ffmpeg's own HLG chain (`zscale` and `tonemap`) was tried first: it over-saturates and clips saturated colours. The pinned launcher builds are checked once by hand; there is no runtime check.

### 5. Web UI, docs, changelog
- The HDR menu on every layout, the jump to the Workspace, the job card (one "file job" rule shared with the gallery upscale, no model-load step, a caption with the look), the Details row and the screen note; then `make frontend-build`.
- Docs: **Make an HDR copy** in the video guide; a short HDR section on the gallery page; `_hdr.mp4` in output files, which records the file it was made from and its look; one troubleshooting heading; developer notes on the decode rule and the vendored writer replacement.
- CHANGELOG: Fixed, video colours (with the first commit); Added, HDR copies of videos.

## Done when

- A fresh clip from each writer (CUDA LTX and H3; macOS LTX one-stage, two-stage and preview; macOS H3) probes as bt709 three times.
- Natural reproduces the prototype's luminance table within 1 nit, and HLG at 203 nits is 0.75. Both looks match the prototype's output within 1/1023 before dither.
- The output probes as HEVC Main 10, `hvc1`, `yuv420p10le`, `bt2020/arib-std-b67/bt2020nc/tv`, with the source's frames, rate, size and sound. On the GPU, a 10 s 1280x704 clip takes at most 1.5× the prototype's time (Natural 4.8 s, Vivid 7.4 s); peak GPU memory is recorded.
- Cancel and failure leave nothing behind; a repeat makes `_hdr_2.mp4`.
- The copy's Details link to the source and name the look, Reuse equals the source's, Extend is greyed with its reason, no Upscale or HDR is offered, and its stills look like the source's.
- The menu, the Workspace card and the screen note work on desktop, tablet and phone.
- `make check` is green and the macOS checks below have passed.

## macOS hand checks (next Mac session)

1. **Colour tags.** Make an `ltx-4` clip, an `ltx-4 --upscale 2` clip with **Review**, and an H3 clip; `ffprobe -show_entries stream=color_space,color_primaries,color_transfer` reads bt709 three times for each, the review preview included.
2. **Joins.** Extend a clip made before the fix and one made after; neither join shows a colour jump.
3. **HDR on MPS.** Natural and Vivid on a 10 s clip: record the time and peak memory, and probe the output.
4. **Safari, iPhone and iPad.** The copy plays as HDR; the stills aren't grey; HDR is reachable from the toolbar, the dock and the More sheet; Made from and the look show in Details; Extend is greyed on the copy.
5. **ffmpeg filters.** The launcher's pinned macOS build and Homebrew's ffmpeg (`brew install ffmpeg`, for Macs without the launcher) both list `libx265` in `ffmpeg -hide_banner -encoders` and `lut3d` in `-filters`. Nothing in HDR needs `zscale`.

## Alternatives considered

- **The LTX-2.3 HDR IC-LoRA:** a full model pass, minutes per clip, gated, and it needs workarounds to fit in GPU memory. The curve takes seconds and was preferred on the HDR display.
- **A fitted operator:** too timid (0–2.6 % of pixels above 203 nits).
- **Stronger curves** (a lower knee): they brighten skin and lit walls and band on smooth skies; Natural keeps the lower 70 % of the signal unchanged. Vivid adds colour instead of a lower knee.
- **Colour boosts in a wider gamut or with an ICtCp chroma gain:** small gains over the colour key, and the chroma gain pushed reds to flat, clipped colour. Dropped.
- **numpy instead of torch:** single-threaded for elementwise work and no GPU; torch already runs on CUDA and MPS.
- **A 3D LUT for the curve** (ffmpeg `lut3d`): anti-banding and Vivid need blurs, masks and a time pass, so the conversion would be split between two runtimes.
- **macOS LTX colour:** routing the final write through the app's own decoder would re-implement the vendored decode and mux; re-encoding afterwards costs a second lossy pass; re-tagging by stream copy leaves BT.601 pixels.
- **A generation-settings toggle:** an action on finished clips covers every model and platform with one path.

## Not doing

- Images, a CLI command, config keys, other strengths or a "recommended" marker.
- A CPU path, or checks for libx265 or lut3d (the launcher's pinned ffmpeg builds include them).
- A Download button or any other button in the screen note; a playback fallback for browsers that can't decode HEVC.
- Retagging or migrating old clips; a gallery index or cache bump.
- A keyboard shortcut, a change to the tiles' screen-reader label, a film-strip badge, a link from the original to its copies.
- HDR10, PQ or Dolby Vision output, tone-mapped stills for PQ files, conversion back to SDR.

## Decisions

- Tone-mapped stills are included (without them every copy's tile and poster look grey).
- The tiles' file panel lists HDR too, so a file's actions are the same everywhere.
- No HDR tag on gallery tiles; the file name ends in `_hdr` and Details name the look.
- No frame or step count and no time left on the job card; one ring over the whole job.
- On an HDR copy, Extend is greyed with its reason and no Upscale or HDR is offered.
