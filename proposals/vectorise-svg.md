# Vectorise an image to SVG

**Status:** Proposed (2026-12-05)

## Idea

**Vectorise** turns a finished image into an SVG you can download: for logos, icons, stickers, cutting machines (Cricut, Silhouette, laser) and print. It runs on the CPU in about a second with VTracer, needs no model and works the same on macOS, Windows and Linux. The SVG is a download, not a new file in the gallery.

## What the user sees and does

**Vectorise** (++v++) is in an image's file panel, after **Cut out**, and in **More** on a phone. It is not offered for videos and audio. It opens a full-screen layer over the viewer, like Adjust:

- **The preview** shows the traced SVG in place of the picture. Hold **Compare**, ++m++ or the picture to see the original.
- **Kind** chips pick a starting point: **Illustration** (the default), **Logo**, **Line art** and **Poster**. Poster is for photos and gives a posterised look.
- **Three sliders** fine-tune it: **Colours** (how many colours the SVG keeps; disabled for Line art, which is black and white), **Detail** (how small a speck it keeps) and **Smoothness** (how much it simplifies the outlines). Each slider starts at the kind's value, and picking another kind resets them.
- **A line under the preview** gives the shape count and the file size, such as `56 shapes · 18 KB`. A preview over 1 MB adds *Large file: try Logo or fewer colours*.
- **Download SVG** saves `<name>.svg` to the computer. Nothing is written to the output folder.
- **Close** or ++esc++ goes back to the viewer.

The preview updates after a slider stops moving. While it works, the old preview stays, dimmed, with a spinner.

A transparent image (from **Cut out** or `--transparent`) traces without a background, so it's ready for stickers and cutters. A plain background is traced as a shape like any other; the guide says to run **Cut out** first.

### Layouts

- **Computer, and tablet held sideways:** the preview in the middle; a side panel on the right with Kind, the sliders, the size line and **Download SVG**.
- **Tablet held upright:** the panel becomes a dock under the preview.
- **Phone, upright:** the preview fills the top; Kind and the sliders are in a sheet at the foot that can be dragged down to see more of the preview; **Download** is in the header beside ✕.
- **Phone, sideways:** the preview on the left, the controls in a rail on the right, as in Adjust.

## How it works

- **Engine: VTracer 1.0** (`vtracer` on PyPI, MIT or Apache-2.0, 2026-11-30). It ships abi3 wheels for Windows x64 and arm64, macOS arm64 and x86-64 and Linux glibc and musl, so it installs on Python 3.14 without Rust. One line in `pyproject.toml` with no platform marker, `make lock`, and an entry in `THIRD_PARTY_LICENSES.md`. `scripts/check_wheel_resolves.sh` already checks it resolves on every platform.
- **`processing/vectorise.py`:** a pure function `vectorise(image_bytes, settings) -> str`. `VectoriseSettings` is a frozen dataclass of kind, colours, detail and smoothness. A table maps each kind to VTracer's `Config`, and the sliders override `max_colors`, `filter_speckle` and `simplify`. Values out of range raise `ValueError`. It shrinks an image over 1 MP to 1 MP first (see below).
- **`POST /api/vectorise`:** takes the asset id and the settings, and returns the SVG with its shape count. It is a synchronous request in the thread pool, like `POST /api/adjust`, not a queued job. It refuses anything that isn't an image. The response is `image/svg+xml` with `X-Content-Type-Options: nosniff`.
- **Frontend:** the SVG is shown through a blob URL in an `<img>`, never inserted into the page, so nothing in it can run. **Download** saves the same blob. Each new request aborts the last one; on the server a run that is no longer wanted finishes and is dropped.
- **The gallery is not touched.** It still lists no SVGs, and `/media` still refuses them.

### Kinds, as measured

Measured on five Klein 4B images at 832×1216 (a flat logo, a sticker, line art, a flat poster and a photo):

| Kind | VTracer settings | Result |
|---|---|---|
| Illustration | `max_colors=16`, stacked, `filter_speckle=4`, `simplify=1` | Good on every flat image; 40–140 KB; under 0.5 s. Safe as the default |
| Logo | `poster` preset, `max_colors=6`, cutout, `filter_speckle=8`, `simplify=1.5`, `optimize=2` | Cleanest and smallest on logos and posters (4–30 KB). Loses colours on a photo; leaves faint slivers at some edges |
| Line art | `bw` preset, adaptive, `filter_speckle=4`, `simplify=1` | Clean on ink drawings (41 KB). Almost empty on a colour image |
| Poster | `photo` preset | A photo becomes a decent posterised picture, but 2 MB and 9 s |

Things the tests settled:

- Transparent areas stay empty and holes stay holes, with no background rectangle.
- Edges wobble slightly at this size.
- Resizing 2× before tracing made it worse (more specks, five times slower), so there is no resize step.

## Tests and docs

- **`tests/image/test_vectorise.py`:** each kind's settings, slider overrides, refused values, and a small RGBA image whose transparent corners produce no shapes.
- **`tests/web/test_vectorise_api.py`:** an unknown asset, a video refused, bad values, and the content type and `nosniff` header.
- **Frontend:** the slider-to-settings mapping, the image-only gate and the ++v++ key in `viewerShortcuts.ts`.
- **Docs:**
  - a "Make an SVG" section in `docs/guides/images.md`, saying what works (flat art, logos, line art) and what doesn't (photos, gradients, text, which becomes outlines)
  - the panel item in `docs/web-ui/gallery.md`
  - the key in `docs/web-ui/shortcuts.md`
  - an entry in `CHANGELOG.md`

  No config keys.

## Not done

- **SVGs in the gallery** (saved beside the source, with thumbnails, the viewer and **Made from**). That needs a new kind of asset, safe serving and every image action shut off for it. Add it only if people ask.
- **Removing the background in Vectorise.** **Cut out** already does that.
- **The CLI.** No CLI command works on an existing file yet; this can come with [Copy a CLI command from any asset](asset-cli-command.md) or a wider command for existing files.
- **Learned vectorisers:**
  - OmniSVG needs 17–26 GB.
  - StarVector loses to VTracer outside simple icons.
  - Baidu's Unlimited-SVG (MIT, 2026-12-01) is CUDA-only, with no macOS path. Look again once it has a tech report and runs on a Mac; it's the only one that keeps text as text.
- **Potrace, AutoTrace and Inkscape's trace** are GPL.

### Traced at most 1 megapixel (decided 2026-12-05, to be confirmed in use)

An image over 1 MP is shrunk to 1 MP (Lanczos) before tracing, for both the preview and the download. An SVG has no pixel size, so the download still scales to any size. The settings are counted in pixels, so a fixed working size also makes each kind and slider behave the same on every image. Measured:

| Image | 1 MP | `xl` (2.5 MP) | 4 MP |
|---|---|---|---|
| Flat logo, line art, sticker | 0.1–0.4 s | 0.2–1.9 s | about 2 s |
| Photo, **Poster** | 9 s | 27 s, 5 MB | 56 s, 7 MB |
| Photo, **Illustration** | 10 s | 23 s, 11 MB | 40 s, 16 MB |

On real `xl` images, the 1 MP trace looked the same as the full-size one: a logo, line art and a sticker. It was 3–5 times smaller, with fewer slivers on the logo. Detail goes only below about 0.5 MP: thin lines turn blobby and small highlights merge. Lower **Detail** and **Smoothness** bring back small specks at 1 MP, but not the shape of very fine marks (an eye's round highlight goes slightly square). Revisit full-size tracing if line-art users find 1 MP too coarse.
