# A last frame for Extend, and for Auto chain

**Status:** Proposed (2026-12-06)

## Problem

An extension can only continue a clip. It can't be steered to end on a picture, the way a New clip with a **Last frame** can. Every layer refuses or drops the combination today:

- `ziv-video` refuses `--end-image` with `--extend` ("an extension continues the source video, not an image").
- The server ignores `end_image_path` on an Extend job (`_parse_video_job` in `web/server.py`), and the Workspace's Extend kind has no **Last frame** field.

This also blocks Auto chain from ending on a picture. A New clip with a **Last frame** is never split (`unsplittable` returns `END_IMAGE`), so a long video that should end on a set image runs as one clip, and that clip is **Too large** whenever the video needed parts in the first place. That is the case for long L videos with upscale, which is what Auto chain is for.

## What the user gets

- **Extend takes a Last frame.** The extension runs from the source's tail to the picture. The field and its rules are the same as for a New clip: optional, any image, fitted to the source's size the way a keyframe is today.
- **Auto chain keeps the Last frame.** Part 1 and the middle parts run as they do today, and only the final part ends on the picture. Each Extend continues the last one as before. A job with a **Last frame** is then split like any other, and `END_IMAGE` goes away as a reason to run as one clip.
- **The command line takes `--end-image` with `--extend`**, and with `--auto-chain`.
- **Reuse brings the last frame back** for an extension, as it already does for a New clip.

### Layouts

The Extend kind gets the same **Last frame** slot as image to video, in the same place in the settings, on desktop, tablet and phone. A frame grabbed in the viewer can be used as the last frame of an extension the same way it is today for a New clip (**Last frame** in the frame menu). No other screen changes.

## Spike first: do the models obey it?

Nobody has checked that a last frame holds inside an Extend window. The window starts with frames carried from the source and ends 4 to 15 s later on the picture. The risk is a jump or pop at the end, or the carried tail and the picture pulling against each other in a short window. Before anything is built, on a 10 GB card and a Mac, for each family:

- Extend with a last frame at a short window (one or two Extend steps) and a long one (about 10 s), with and without upscale.
- Look at whether the end matches the picture, whether there is a pop in the last frames, and whether the seam with the source is still clean.
- Note the GPU peak against today's Extend at the same length.

Each family goes ahead only if it holds. A family that doesn't hold keeps refusing the combination with its own reason, through `unsupported_video_request`.

## How each backend would do it

| Backend | Today's Extend | Last frame in the window |
|---|---|---|
| LTX, Windows and Linux | `extend_video` runs the condition pipeline with the carried tail as an `LTX2VideoCondition` at index 0 | Add a second condition with the picture at index -1, the same call `image_to_video` makes with `end_image`. Probably the smallest change |
| LTX, macOS | Carried latent frames | `_image_conditionings` already places a last-frame keyframe at frame -1 for a New clip; reuse it in the Extend window |
| H3, Windows and Linux | `_extend` builds a `_ClipSpec` with `tail` and no keyframes | `_ClipSpec` already takes `keyframes` with `anchors=("last",)` for image to video, and the refine keeps a last anchor in the final window (`refine.window_conditioning`). The new part is a tail and a last keyframe in the same spec, which the sampler has never been given. This is the riskiest backend |
| H3, macOS | Image to video from the source's last frame | The same as its first and last frame mode, with the source's last frame as the first image. Probably small |

## Other changes

- **Memory:** a last keyframe adds one latent frame of rows on H3 (`h3_sequence_rows(keyframes=)`) and the keyframe encode on both families. The Extend estimate needs that term, and Auto chain applies it to the final part only.
- **Auto chain:** `plan_extend_chain` and `plan_new_chain` judge the final part with the keyframe. The runner passes the last frame to the final part only (`video_runner._run_parts`).
- **Record and Reuse:** the extension's record keeps the last frame, as a New clip's does. Reuse of a chained video brings it back.
- **Prompt enhancer:** it skips the images for an extension today (`prompt_enhance` checks `not context.extends`). It should look at the last frame of an extension, as it does for a New clip.
- **Docs:** the Extend and Auto chain sections in `docs/guides/video.md`, the `--end-image` row in `docs/cli/reference.md`, and the sentence in the Auto chain docs that says a **Last frame** runs as one clip.

## Not done

- **A last frame on every part of a chain.** One picture per part would be a storyboard. That is what [Studio](studio.md) is for.
- **Choosing which part ends on the picture.** It is always the final part.

## Open questions

- Whether H3 on Windows and Linux holds a tail and a last keyframe in one window. The spike answers that, and the backend refuses the combination if not.
- Whether the last part of a chain should be kept from being very short when it carries the picture (with full parts, rest last, it can be one Extend step). Decide from the spike: if a short window with a last frame pops, the planner gives the final part a minimum length.
