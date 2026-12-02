# Let the prompt enhancer see the images

**Status:** Done (2026-12-02; built on `feat/enhancer-vision`, unreleased): the loaded enhancer looks at each image once per job on macOS and on Windows and Linux together, and the spike's plan below was followed.

## Outcome

- **Both platforms ship together.** Windows and Linux load the enhancers with their vision part; macOS loads vision models through mlx-vlm, and Fast there moved to `TheCluster/Qwen3.5-4B-Heretic-MLX-mxfp4`.
- **Frames get a short description, a reference only a plain name.** The writer puts `image N` (Klein) or `<Picture N>` (H3) after its own word for each reference and says nothing about how the referenced thing looks, since the model takes that from the picture. A start image gets a full description of the finished picture; a first frame is where the clip starts and a last frame where it ends.
- **The enhancer reads descriptions, not pixels,** as planned, and a model that can't see works without them.

## Problem

The prompt enhancer is the small LLM that rewrites prompts in Enhance and writes them in Idea mode. For a job with a start image or first frame, a last frame or reference images it knows only flags: `EnhanceContext` (`utils/prompt_enhance.py`) carries `reference_image`, `end_image` and a `references` count, set in `preflight.py`. It never sees a picture, so:

- **Idea mode invents the action without knowing who is in the first frame.** With no user prompt to lean on, the enhancer has nothing to anchor a clip to. A clip idea like "a quiet moment" is written for nobody in particular.
- **The last-frame rule can't be followed.** `context_rules` says to lead to the last frame and "don't invent a different ending", but the enhancer doesn't know the ending.
- **The first-frame scene rule needs the image.** `FIRST_FRAME_PAIR_RULE` in `prompt_enhance_video.py` says to keep the SCENE to "the style and what the image does not show", which needs to know what the image shows.
- **References get roles blindly.** "image 1" and "image 2" are placed in the prompt without knowing who or what they are.
- **Regular Enhance has the same gap.** `docs/concepts/prompt-enhancer.md` says so: the enhancer knows the flags, "though it never sees the images".

LTX's own image-to-video enhancer prompts show the intent: `gemma_i2v_system_prompt.txt` says to analyse the image and "describe only changes from the image"; `gemma4_i2v_system_prompt.txt` requires the opening to match the reference image. The vendored MLX port can't do it: `base_encoder.py` notes that mlx-lm has no multimodal generation, so the image is dropped.

## History

[Prompt enhancer v2](prompt-enhancer-v2.md) item 3b, "Vision (spike first)", was rejected as too much for the gain. That judged Enhance, where the user's prompt already says most of what the image shows. Idea mode changes the balance: the prompt is written from a one-line idea, so the gap is larger and the user can't fix it by editing a prompt they never wrote.

## What the user sees

Almost nothing changes on screen, which is the point.

- **Idea and Enhance on a job with images** write prompts that name the people and things the images show, start where the first frame is, lead to the last frame and give each reference a fitting role. The user stops needing to describe the images in the idea.
- **Jobs without images** are untouched: no extra model parts, no extra time.
- **UI.** No new control on desktop, tablet or phone. At most the existing enhancing status reads "Looking at the images" while each image is described, which is a sentence in the same slot on every layout. The docs sentence "it never sees the images" is replaced by what it does see.
- **Until this ships, the advice stays:** describe the images in the idea (who is in the first frame, what the last frame shows).

## Model capability (from checkpoint headers)

| Tier | Checkpoint | Vision |
|---|---|---|
| Fast, Windows and Linux | `coder3101/Qwen3.5-4B-heretic` | Weights present (`Qwen3_5ForConditionalGeneration`, `vision_config`); the pinned snapshot has no `preprocessor_config.json`, so the processor files must come from the base model |
| Smart, Windows and Linux | `coder3101/Qwen3.5-9B-heretic` | Weights and `preprocessor_config.json` present |
| Smart, macOS | `TheCluster/Qwen3.5-27B-Heretic-MLX-4bit` | Has vision |
| Fast, macOS | `McG-221/Qwen3.5-4B-heretic-mlx-4Bit` | None |

Mac Fast would need a checkpoint swap to `TheCluster/Qwen3.5-4B-Heretic-MLX` (bf16) or its `-mxfp4` build, which have vision and share a base with the CUDA Fast model. A swap changes every Mac Fast rewrite, including jobs without images, so it needs the full enhancer bench, not just the image cases.

Loaders: the CUDA loader is text-only (`AutoModelForCausalLM` in `backends/cuda/prompt_enhancer.py`) and would move to `AutoModelForMultimodalLM` and `AutoProcessor`. The Mac loader uses mlx-lm. `mlx-vlm==0.6.10` is already a macOS dependency (the H3 staged loader imports it), but whether it supports `qwen3_5` is unverified.

## Proposed change (if the spike passes)

- **Describe each image once per job, before the writer runs.** Each start image, last frame and reference gets a short caption from the same enhancer model, kept for every iteration of the job. All of it happens before the generation model loads, as enhancing already does.
- **The writer reads captions, not pixels** (to be confirmed by the spike), labelled by role: "First frame: ...", "Last frame: ...", "Image 1: ...". The existing rules then have something to work with.
- **No change to the files a job records.** The enhanced prompt is stored as today; captions are working text.
- Nothing leaves the machine: both the captioning and the writing are the local model.

## Cost (estimates, to measure)

- The vision tower adds about 0.7 to 0.9 GB in bf16, and a few seconds of prefill per image, paid once per job.
- The 9B Smart model is already sized near 9 GB (`memory_gb` in `model_metadata.yaml`), so adding a vision tower is tight on a 10 GB card. Smart may need to caption on a lower-precision tower or be unavailable with images below a memory threshold.
- Fast Mac gets a larger download and different writing, if the swap goes ahead.

## Alternatives considered

- **Recorded prompts from the app's own image metadata.** Uneven: uploads and frames taken from clips have none. Stale after an edit. A long written prompt is something a 4B model copies into the new one.
- **Do nothing and describe the images in the idea.** It works today and stays the documented advice, but it makes the user write what the image already shows.

## Spike

On both platforms, with no personal images:

1. Load each enhancer with vision (CUDA Fast and Smart, Mac Smart, and both Mac Fast candidates) and caption 10 to 20 test images made with the app: faces, groups, objects, text, an end frame that differs from its first frame.
2. Add `end_image` and `references` to `CONTEXT_KEYS` in `bench/enhance/cases.py` and give the cases captions, so the bench can run Idea and Enhance cases with and without the image description.
3. Compare the written prompts, with and without the description and without knowing which is which, on: names the right subject, starts where the first frame is, leads to the last frame, gives references the right roles, and does not copy the caption wholesale.
4. Measure VRAM or working set, load time and seconds per image on a 10 GB card and a 16 GB Mac.

**Ship only if** quality clearly improves and macOS and Windows/Linux can ship together. If Mac Fast can't be swapped without hurting jobs with no images, or Smart doesn't fit on 10 GB, reject with the numbers.

## Open questions

- Is the Mac Fast checkpoint swap acceptable, and does mlx-vlm run `qwen3_5`?
- Does Smart fit on 10 GB with a vision tower, and what then?
- Pass the image itself to the writer, or a short caption (the plan assumes a caption: smaller, reusable across iterations, and easier to bench)?
- How long can a caption be before a 4B writer copies it?
