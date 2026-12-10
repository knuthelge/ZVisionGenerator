"""Check which fix the next Extend of a MiniMax H3 clip uses, and that the data saved in the clip lines up with its picture.

    uv run python scripts/h3_extend_check.py data "CLIP.mp4"

It says which fix an Extend of the clip takes, with and without Upscale. With saved data it also decodes the data with this platform's
video VAE, applies the saved colour curve and compares the result with the clip's last frames: PASS or FAIL first, then the numbers.
A line starting NO DATA: is a clip with no usable data, which takes the colour match. That is not an error.

Checklist for a Mac and for Windows. Run it from the repository folder after `uv sync`, in order; the first run downloads the model.
A name in capitals, such as "TEXT.mp4", is the path printed after `Video saved:` by the command that made that clip (only the path, not the time after it). A step that
does not give its Good result is a fail: stop and keep the output of that command.

1. The tests of the extend data, the colour match and the review. On a Mac add `tests/backends/mac` at the end. Good: all pass.
       uv run pytest tests/common/test_extend_data.py tests/common/test_h3_tail.py tests/image/test_color_match.py tests/video/test_video_review.py
2. Make a short clip with movement, check it, extend it by 17 frames, check that. Good: both checks say PASS (stop here if not).
       uv run ziv-video -m h3 --size s --frames 39 --steps 4 --prompt "A dog runs across a field, the camera follows it." -o "ziv-check"
       uv run python scripts/h3_extend_check.py data "TEXT.mp4"
       uv run ziv-video -m h3 --extend "TEXT.mp4" --extend-frames 17 --steps 4 -o "ziv-check"
       uv run python scripts/h3_extend_check.py data "EXTENDED.mp4"
3. A clip from a picture (PICTURE.png is any picture of a person). Good: PASS.
       uv run ziv-video -m h3 --size s --frames 39 --steps 4 --image "PICTURE.png" --prompt "The person turns and walks away." -o "ziv-check"
       uv run python scripts/h3_extend_check.py data "IMAGE.mp4"
4. One longer Extend (about 3.75 s in all), to judge the join by eye and ear. Good: PASS, and playing LONGER.mp4 shows no jump, flash or colour shift at the
   join and the sound goes on without a gap.
       uv run ziv-video -m h3 --extend "IMAGE.mp4" --extend-seconds 2 --steps 4 -o "ziv-check"
       uv run python scripts/h3_extend_check.py data "LONGER.mp4"
5. Extend from a point; this one is always colour matched, so it checks the saved curve. Good: the result continues from the picture at
   3 s, its first line says it applies the saved colour curve, and PASS.
       uv run ziv-video -m h3 --extend "LONGER.mp4" --extend-from 3 --extend-frames 17 --steps 4 -o "ziv-check"
       uv run python scripts/h3_extend_check.py data "FROMPOINT.mp4"
6. Both: the Web UI. Start `uv run ziv ui --host local` and open the address it prints (Safari on a Mac, Edge on Windows). Stop it
   with Ctrl+C when done. In Video, choose MiniMax H3 and a small size, set Steps to 4 and leave Upscale off. Review is a switch in
   Settings, in the Video group after Upscale. Auto chain, Duration (s) and Longest part (s) are in Sampling. At a review, the buttons
   are Approve, Retake and a third that names what it keeps.
   a. Switch Review on and make a clip. Press Approve. Good: it plays, and its end can be reached with the player's bar.
   b. Switch Auto chain on, set Duration 3 s and Longest part 2 s (Compose then shows Part 1 and Part 2) and generate. Press Approve at
      part 1. At part 2 click the prompt line above the buttons (it ends in Edit), change the text in the dialog and press Retake there
      (the Retake button on the screen retakes at once, without the edit). When part 2 comes back, press Approve; do not press Keep only
      part 1. Good: the saved video plays, its end can be reached, it has both parts, and the output folder (shown as Output folder in
      Config) has no `.ziv-tmp-` folder (`ls -a "FOLDER"` on a Mac, `dir -Force "FOLDER"` in PowerShell on Windows).
   c. Mac only: open the address the Web UI printed for the network on an iPhone and play the video of b, jumping to its end. Good: it plays.
7. Mac only: Extend with speech, with a sound track and with a reference (TRACK.wav is any speech, FACE.png a portrait). Good: no first
   word clipped, sound in step with the picture, the same face as the reference.
       uv run ziv-video -m h3 --extend "IMAGE.mp4" --extend-frames 34 --steps 4 --prompt 'The person says "Good morning, everyone."' -o "ziv-check"
       uv run ziv-video -m h3 --extend "IMAGE.mp4" --extend-frames 34 --steps 4 --audio-file "TRACK.wav" -o "ziv-check"
       uv run ziv-video -m h3 --extend "IMAGE.mp4" --extend-frames 34 --steps 4 --reference "FACE.png" --prompt "<Picture 1> turns to the camera." -o "ziv-check"
8. Windows only: Review in a terminal. When asked, press r and edit the new prompt with the arrow keys, Backspace and typing, then
   Enter. Good: the cursor moves with the arrow keys (no `^[[D` is printed), the clip is made again from the new prompt, and y keeps it.
       uv run ziv-video -m h3 --size s --frames 39 --steps 4 --review --prompt "A dog runs across a field." -o "ziv-check"
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np

from zvisiongenerator.processing.color_match import apply_color_curves
from zvisiongenerator.utils.h3_preset import h3_mlx_preset, h3_preset
from zvisiongenerator.utils.h3_tail import H3Tail, usable_h3_tail
from zvisiongenerator.utils.hf_snapshot import snapshot_download
from zvisiongenerator.utils.video_extend import load_extend_source
from zvisiongenerator.utils.video_tail import stream_frames

MAX_SIGNED_MEAN = 1.0  # of 255, per channel; the clip's own x264 encode adds up to ~0.4
OFFSETS = (-4, -1, 0, 1, 4)
FIRST_COMPARED, WINDOW = 5, 22
_ON_MAC = sys.platform == "darwin"


def which_fix(tail: H3Tail | None) -> str:
    """Return the fix an Extend takes for *tail* (the table in the design: no data, data with a curve, data without)."""
    if tail is None:
        return "measures a colour match (no usable data)"
    return "pins the saved data and applies its saved colour curve" if tail.curves is not None else "pins the saved data, with no colour curve"


def _vae_dir() -> Path:
    """Return this platform's video VAE folder, from the cache or downloaded (only that folder)."""
    if _ON_MAC:
        files = h3_mlx_preset().components
        return Path(snapshot_download(repo_id=files.repo_id, revision=files.revision, allow_patterns=["FL2VA/video_vae/*"])) / "FL2VA" / "video_vae"
    preset = h3_preset({}, sys.platform)
    return Path(snapshot_download(repo_id=preset.repo, revision=preset.revision, allow_patterns=["vae/*"])) / "vae"


def decode_alone(latents: np.ndarray) -> np.ndarray:
    """Decode normalised float16 latents ``(24, 7, h, w)`` with the video VAE alone into uint8 frames ``(frames, height, width, 3)``."""
    vae_dir = _vae_dir()
    if _ON_MAC:  # the way backends/mac/h3_staged.py's decode does it
        import mlx.core as mx
        from minimax_h3_mlx.load import load_video_vae, read_video_vae_config
        from minimax_h3_mlx.packing import PIXEL_MEAN, PIXEL_STD

        config = read_video_vae_config(vae_dir)
        mean = mx.array(np.array(config.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        std = mx.array(np.array(config.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixels = np.array(load_video_vae(vae_dir).decode((mx.array(latents.astype(np.float32))[None] * std + mean).astype(mx.float32)))
        pixels = pixels * np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1) + np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        return (np.clip(pixels, 0.0, 1.0)[0].transpose(1, 2, 3, 0) * 255.0 + 0.5).astype(np.uint8)
    import torch

    from zvisiongenerator.backends.cuda.video.h3 import decode

    if not torch.cuda.is_available():
        raise RuntimeError("Decoding the saved latents needs a CUDA card.")
    device = torch.device("cuda")
    return np.stack(decode.decode_video(decode.load_video_vae(vae_dir, device), torch.from_numpy(latents).float()[None].to(device)))


def compare(file_frames: np.ndarray, decoded: np.ndarray) -> tuple[list[float], dict[int, float]]:
    """Return the signed mean (file minus decoded, per channel, of 255) and the mean absolute difference per offset over frames 5-21."""
    f, d = file_frames.astype(np.float32), decoded.astype(np.float32)
    signed = [float(v) for v in (f[FIRST_COMPARED:] - d[FIRST_COMPARED:]).mean((0, 1, 2))]
    absolute = {k: float(np.mean([np.abs(f[i] - d[i + k]).mean() for i in range(FIRST_COMPARED, WINDOW) if 0 <= i + k < len(d)])) for k in OFFSETS}
    return signed, absolute


def passes(signed: list[float], absolute: dict[int, float]) -> bool:
    """Return whether the colour is within the limit on every channel and zero offset has the lowest difference."""
    return all(abs(v) <= MAX_SIGNED_MEAN for v in signed) and all(absolute[0] < v for k, v in absolute.items() if k)


def check_data(clip: str) -> int:
    """Print the fix for *clip* and, with data, the PASS or FAIL of its saved latents; return the exit code."""
    try:
        source = load_extend_source(clip)
    except (OSError, ValueError) as error:
        print(f"Cannot read {clip}: {error}")
        return 2
    for upscale in (False, True):
        print(f"Extend {'with' if upscale else 'without'} Upscale: {which_fix(usable_h3_tail(source, upscale=upscale))}")
    tail = usable_h3_tail(source)
    if tail is None:
        print("NO DATA: this clip has no saved data to check, so its next Extend takes the colour match. That is not an error.")
        return 0
    decoded = decode_alone(tail.full)
    if tail.curves is not None:
        decoded = np.stack([apply_color_curves(frame, tail.curves) for frame in decoded])
    last = deque(stream_frames(source.path, width=source.width, height=source.height), maxlen=WINDOW)
    signed, absolute = compare(np.stack(last), decoded)
    ok = passes(signed, absolute)
    print(f"{'PASS' if ok else 'FAIL'}: the saved data {'lines up' if ok else 'does not line up'} with the picture.")
    print(f"Signed mean difference per channel (limit {MAX_SIGNED_MEAN:g} of 255): " + " ".join(f"{v:+.2f}" for v in signed))
    print("Mean absolute difference by offset (lowest must be at 0): " + " ".join(f"{k:+d}: {v:.2f}" for k, v in absolute.items()))
    if not ok:
        print("A clip with almost no movement can fail with good data: try a clip where something moves across the picture.")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    """Run the command line; return the exit code."""
    parser = argparse.ArgumentParser(description="Check an H3 clip's Extend data.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="Say which fix the next Extend uses and check the saved data against the picture.").add_argument("clip")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # a Windows console may not hold every character of a file name
    return check_data(args.clip)


if __name__ == "__main__":
    sys.exit(main())
