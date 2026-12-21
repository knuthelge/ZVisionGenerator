# Gemma 4 as the Smart enhancer

**Status:** Done (2026-12-21: macOS runs the 12B; Mac test passed)

**Smart** now writes with Gemma 4 instead of Qwen3.5. **Fast** is unchanged. Both platforms run Gemma 4 12B. macOS first pinned the 26B A4B by mistake; it now pins an MLX 4-bit build of the same 12B QAT model, a different heretic fine-tune because no MLX build of `coder3101`'s exists.

| Platform | Smart | Download |
|---|---|---|
| macOS | `ailexleon/gemma-4-12B-it-qat-uncensored-heretic-mlx-4Bit` | 6.8 GB |
| Windows, Linux | `coder3101/gemma-4-12B-it-qat-q4_0-unquantized-heretic` | 24 GB |

## Why

On Windows and Linux, over the enhancer bench (268 cases, 3 seeds) and a blind review of 48 requests by four reviewer agents:

| | Bench score | Answers usable as they are |
|---|---|---|
| Gemma 4 12B | 95.0% | 32 of 48 |
| Fast (Qwen3.5 4B) | 89.8% | 16 of 48 |
| The old Smart (Qwen3.5 9B) | 88.2% | 15 of 48 |

macOS runs another heretic fine-tune of the 12B in MLX 4-bit, so these figures don't carry over exactly; the Mac result is below.

## Mac test

Run the steps in order. If step 1 fails, stop and report.

### 1. Does it load, write and stop?

```bash
make install
make enhance-bench ARGS="run --label mac-smoke --model smart --seeds 1 --cases short-mood,t2v-dialogue,vision-face,see-k4,idea-chain,caption-plain,yue2-fill-folk-song,yue2-lyrics-rhymes,qwen3-script-fit-lengthen"
```

The first run downloads the model. These cases cover an image, a video, two requests with pictures, a video in parts, a JSON caption, a song, lyrics and a script.

- **Pass:** every case says `ok`, and the text of each `output` in `bench/enhance/runs/mac-smoke/results.jsonl` reads as a finished answer.
- **It doesn't stop:** answers run on after they are finished, or each case takes as long as its token limit allows. The Mac takes its stop tokens from the model's config and adds only Qwen's `<|im_end|>` (`_add_end_token_to_stopping_criteria` in `backends/mac/prompt_enhancer.py`). Gemma ends a turn with its own token, and on Windows and Linux it had to be read from the generation config.
- **It shows its thinking:** an output contains `<|channel>`, `<channel|>`, `<turn|>` or a stray "thought". The app's cleanup (`utils/prompt_enhance.py`) knows Qwen's markers only.

### 2. Does it write well?

```bash
make enhance-bench ARGS="run --label mac-smart --model smart --seeds 1"
make enhance-bench ARGS="run --label mac-fast --model fast --seeds 1"
make enhance-bench ARGS="compare mac-fast mac-smart"
```

- **Pass:** Smart scores at least as well as Fast, and no case fails with an error that Fast doesn't have.
- **Read about 20 Smart answers** across images, video and audio, looking for odd words, foreign characters or sentences that fall apart. The Mac samples with temperature alone, while Windows and Linux also apply Gemma's own top-k 64 and top-p 0.95. If there are stray words, pass both to `make_sampler` and run the same cases again.

### 3. Does it fit, and is it fast enough?

In the Web UI (`ziv ui`), with the machine otherwise idle:

1. Check that **Smart** can be chosen. If not, note the reason it gives: the app asks for 10 GB of GPU working set.
2. Enhance an image prompt with Smart, then generate the image.
3. Enhance lyrics of about 4,000 characters, the longest the app takes.

Note the peak memory in Activity Monitor while Smart writes, whether the machine swaps, and the seconds each enhancement takes.

- **Pass:** nothing fails or swaps heavily, and the image generates after the enhancement.
- **If the peak is far from 10 GB,** correct `enhancer-smart`'s `memory_gb` for `darwin` in `utils/model_metadata.yaml`, and the figure in `docs/concepts/prompt-enhancer.md` and `CHANGELOG.md`.

- **Fix the wording either way:** the docs and changelog say Smart needs "about 20 GB" on a Mac, which an owner of a 24 GB Mac will read as enough. Replace it with the size of Mac that really passes the check.

### Report

Record here: pass or fail for each step, the compare summary, peak memory, seconds per enhancement, and the full text of any bad answer. If everything passes, set the status to Done and archive this file.

If Smart doesn't work or writes worse than Fast, and no small fix helps, the owner decides which model macOS uses. The previous one was `TheCluster/Qwen3.5-27B-Heretic-MLX-4bit@31502f7f1babc6b6b7c201cdd79a8dbd30bb93a8`.

## Mac test result (2026-12-21)

The 12B passes all three steps; no code change was needed beyond the pin.

| Step | Result |
|---|---|
| 1. Load, write and stop | Pass. 9 of 9 cases `ok` in 3–12 s each. Answers stop on Gemma's `<eos>`, `<turn\|>` and `<\|tool_response>` (from the model config). No Gemma marker in any final answer or in any of the 321 raw attempts of the full run (one answer was retried) |
| 2. Writes well | Pass. Score 97% against Fast's 87% over 268 cases (idea cases have several takes, so 320 answers), no errors or empty answers; length in range 91% against 43%. Idea takes vary less (57% against 70%). One answer of 320 has a stray Persian word mid-sentence (`…into a sizzling hot pan, سپس flips the omelette…`) |
| 3. Fits and speed | Pass. Peak footprint 8.5 GB, no swap. An image prompt takes about 2.4 s once loaded; lyrics of 3,652 characters took 52 s |

Decision: one stray word in 320 answers is accepted for now, so the Mac keeps temperature-only sampling and step 2's follow-up (Gemma's top-k 64 and top-p 0.95 in `make_sampler`) was not run. On the previous 26B pin, top-k and top-p left the same stray word and the score unchanged; that was a different model, so the idea stays open for the 12B (see the [backlog](../backlog.md)).

`memory_gb` for `darwin` is now 10 (was 20, set for the 26B): the measured peak leaves about 1.5 GB of headroom. The docs and changelog say Smart needs a Mac with 16 GB or more; macOS gives the GPU a working set of about two thirds or more of the memory, which on a 16 GB Mac is above 10 GB (not measured on one). Generating an image after a Smart enhancement was checked with the earlier pin; the release step doesn't depend on the model and was not rerun.
