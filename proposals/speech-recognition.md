# Fill in what a voice recording says, with Whisper

**Status:** Proposed (2026-11-28: trimmed to the transcript)

## Idea

Cloning a voice with Qwen3-TTS needs the recording's transcript (`ref_text`, `backends/audio/qwen3_tts.py`). Today you type it by hand: the CLI refuses a recording without it ("Add --voice-text: what the voice recording says.", `audio_cli.py`), and the Web UI's Voice section and voice save need the box filled in too (`web/audio_job.py`, `web/server.py`). Whisper (OpenAI, MIT licence) can fill it in.

## What the user gets

- **Web UI:** dropping a voice recording on **Voice** fills in the transcript box, which stays editable. A saved voice keeps the text as edited.
- **CLI:** `--voice <recording>` without `--voice-text` transcribes the recording and prints the text it used, instead of refusing.

## How

- `whisper-large-v3-turbo` (809M, MIT) on both platforms: through `transformers` on Windows and Linux (already a dependency) and through `mlx-audio` on macOS (already pinned for Qwen3-TTS). No new Python dependency; it needs a model entry, a licence record and a download like any other model.
- It runs as its own step before the speech model loads, since one model is resident at a time. In the Web UI it goes through the job queue.
- Whisper invents text over silence and music ("Thank you for watching"), so the text is always shown for editing, never used silently in the Web UI.

## Not done

- **A check that a speech take matches its text.** Whisper's invented text on music and pauses makes the warning unreliable.
- **Captions.** For the app's own speech the text and part timings are already known, so an SRT needs no speech recognition; for outside video it's a separate feature nobody has asked for.

## Open

- Time and memory of large-v3-turbo on a 10 GB card and a 16 GB Mac, for a 10–30 s recording.
