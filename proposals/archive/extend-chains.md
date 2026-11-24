# Auto chain: make a long video in parts

**Status:** Done (2026-11-22; built on `feat/extend-chains`)

Shipped as **Auto chain**: a per-job switch on the Video tab (New and Extend, models that can extend) that makes a job that is **Too large** for memory in parts, each continuing the last, into one video. `ziv-video --auto-chain` does the same from a terminal, with the same plan.

- **Documented in:** `docs/guides/video.md` ("Make a long video in parts", what the user sees), `docs/concepts/memory.md`, `docs/web-ui/workspace.md` and `docs/cli/video.md`.
- **Where the code lives:** `docs/developer/workflows.md` ("Videos in parts": split, fit, plan, loop, private parts), `docs/developer/web-server.md` (the `chain` field and the part route), `docs/developer/frontend.md` (the switch, the tag and the preview) and `docs/developer/backends.md` (one model handle for both kinds).

## Problem

A clip that is too long for the machine gets a **Too large** tag and nothing else. The way round it was manual: make a short clip, then Extend it again and again, each Extend set up by hand and each leaving another file.

## Decisions

- **Too large only.** A **Tight** job runs, so splitting it would trade a working clip for seams.
- **A switch, not a parts count:** the count is always the fewest parts that fit, and the command line takes a flag, not a number.
- **One action for all parts.** Per-part actions are a story editor, which is Studio's job, and a list of text boxes does not fit the phone sheet.
- **One video, private parts, one copy at the end.** Overwriting one file in place leaves a window in which it is half written or held open by a viewer (Windows can refuse the replace), and moving a Gallery item from file to file means every list, slot and open viewer has to follow each rename. Parts in a hidden folder never touch a file in use and never reach a list, slot or viewer. The cost is that nothing of an unfinished chain is in the Gallery, and a failure in part 1 leaves no file.
- **Failure or Cancel after part 1 keeps the newest finished part** as the video, recorded as the video of the parts it holds.
- **No new capability key.** `extend` (and `supports_video_extend()`) gates both kinds.
- **Seams are a fact of the models.** The frames carried over are LTX 25, MiniMax H3 22 on Windows and Linux and 1 on a Mac.

## Not in this change

- **Parts with Upscale or a last frame.** An Extend is made at the source's size, and the last frame belongs to the end of the video. Upscale the finished video from the Gallery.
- **A different action per part.** See Studio.
- **A time estimate for a chain.**

## Alternatives considered

- **One queued job per part.** One card, one Cancel and one file are what make it feel like one video.
- **A Parts control next to Duration.** One more setting on every layout, and the right number depends on the card.
- **Name the flag `--chain`.** "Parts" is the user's word.
