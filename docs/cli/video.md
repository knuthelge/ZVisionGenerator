# Make video

`ziv-video` makes clips with sound from a prompt or a starting image, and continues clips you already have. It needs [ffmpeg](reference.md#ffmpeg). The guide [Make video](../guides/video.md) says what each setting does and why.

## Make a clip

A video prompt has two parts: `--scene` says who and where, the look and the camera, and `--prompt` says what happens.

```bash
ziv-video -m ltx-4 --scene "A knight in a grey castle courtyard, overcast, handheld camera." --prompt "She draws her sword and turns to the gate."
```

You get a 5 second clip with sound, 768×448, saved as `prompt_<date>_<time>.mp4` in the current folder. `--prompt` alone works too. The model sees the scene first, then the action; see [Describe the scene and the action](../guides/video.md#scene-and-action).

A vertical clip of about three seconds:

```bash
ziv-video -m ltx-4 --ratio 9:16 --size m --frames 73 --prompt "A cat walking through a garden, birds singing"
```

`--frames` is a frame count, not seconds; see [How seconds map to frames](#how-seconds-map-to-frames). `-m` is `ltx-4`, `ltx-8`, `ltx25-4` or `h3`; the models are compared in [Models and licences](../reference/models.md#video-models).

## Animate a still

```bash
ziv-video -m ltx-4 --image harbour.png --scene "A fishing harbour at dawn, calm water." --prompt "Gulls take off from the pier as a boat slides past."
```

The clip starts from `harbour.png`. The image is scaled to cover the video size and the overflow is cut from the centre, so pick a `--ratio` close to the image's shape. Say in the scene what the image shows and in the prompt what moves.

## First and last frame

```bash
ziv-video -m ltx-4 --image start.png --end-image end.png --prompt "The lamp turns on"
```

The clip runs from one image to the other. A last frame needs a first frame, and every video model takes one. The clip ends close to the last image, not exactly on it, and two images of the same scene from about the same place work best. See [First and last frame](../guides/video.md#first-and-last-frame).

## Follow an audio track

```bash
ziv-video -m ltx25-4 --image face.png --audio-file voice.wav --prompt "She talks to the camera"
ziv-video -m ltx-4 --audio-file song.mp3 --audio-start 90 --prompt "A band plays on a dark stage"
```

The picture is made to match the sound, and the clip's sound is exactly that track, so `--no-audio` has no effect. `--audio-start` is the second of the track where the clip starts. The clip keeps its length, and the sound is silence after the track ends. After each clip, the part of the track it used is printed, for example `Audio track: song.mp3 1:30.0–1:34.0`. The file can also be a video (MP4, MOV, M4V, MKV or WebM), and its first audio stream is the track. A clear voice syncs best. See [Follow an audio track](../guides/video.md#audio-track).

## Continue a clip (--extend) { #extend }

```bash
ziv-video --extend clip.mp4 --prompt "She turns back to the sea."
ziv-video --extend clip.mp4 --extend-seconds 4 --prompt "She turns back to the sea."
ziv-video --extend clip.mp4 --extend-from 3.2 --prompt "She turns back to the sea."
ziv-video --extend clip.mp4 --upscale 2 --prompt "She turns back to the sea."
```

You get a new file: the clip, followed by what happens next, with sound. The source is never changed. It uses the source's size, frame rate, scene, model and LoRAs unless you name others, so leave `-m` out. `--prompt` is what happens next and may be empty, which continues naturally.

- `--extend-seconds 4` sets the length to add (the default is `2`), and `--extend-frames 96` does the same in frames. The length is rounded to whole steps of 8 frames, or 17 with MiniMax H3.
- `--extend-from 3.2` continues from 3.2 seconds into the clip instead of its end: the frame there is the last one kept, and what follows it is dropped from the new file. The clip needs at least 25 frames before that point.
- `--upscale 2` makes the new part at half the clip's size and upscales it to the clip's size, so the file keeps its size. The clip's width and height must then be multiples of 64, which a clip made with `--upscale` always has. `--review` pauses before the upscale, as in [Review each clip](#review).
- The size and length are the source's, so the options that choose them are refused; the list is in the [command reference](reference.md#ziv-video).
- To carry a track on, extend with the same file: `ziv-video --extend clip.mp4 --audio-file song.mp3`. Without `--audio-start`, the extension starts where the source's sound ended.

See [Extend a clip](../guides/video.md#extend-a-clip) for what can be extended and how the scene and action carry over.

## Make a long video in parts (--auto-chain) { #parts }

```bash
ziv-video -m ltx-4 --frames 481 --auto-chain --prompt "A rider crosses a salt flat at sunset"
ziv-video --extend clip.mp4 --extend-seconds 20 --auto-chain --prompt "She walks on along the shore."
```

`--auto-chain` is the command-line [Auto chain](../guides/video.md#auto-chain), with the same plan; the guide says when a video is made in parts and how.

- Before the model loads, a **Too large** job, or one longer than `--longest-part`, prints the plan, for example `Auto chain: 5 parts, each continuing the last.`, or the reason it is made as one clip.
- **A prompts file is made in parts too.** With `-p` (or no prompt source at all, which reads the default file), the job is planned once and every prompt is made in the same parts. Part 1 gets the prompt; each later part gets the entry's `scene:` (or the `--scene`) alone, or continues from the last frames when there is none; without `--enhance` the command notes that the later parts have no action of their own. Add `--enhance`, or an `enhance:` in an entry, to have the enhancer write each prompt's parts; see [Write the parts with --enhance](#parts-enhance).
- A video you stop with `q` or `n`, or that fails after its first part, is still saved.

### Give a part its own action (--next-part) { #next-part }

```bash
ziv-video -m ltx-4 --frames 481 --auto-chain --scene "A cabin kitchen, warm light, a woman with a low voice" --prompt "She stirs a pot" --next-part "She says \"It needs more salt.\"" --next-part "" --next-part "She laughs."
```

`--scene` says how things look and is sent with every part. `--prompt` is the action of part 1 and each `--next-part` is the action of the next part in order, so part *k* is sent the scene and the (*k* − 1)-th `--next-part`. `""` keeps a place: that part is sent the scene only, or with no `--scene` continues from the last frames of the part before it. A text past the last part joins the last part. Choices such as `{a|b}` are picked for each part. The texts are used only when the video is made in parts; a one-clip job ignores them and prints nothing.

- **Not with `--idea` or a prompts file.** `--next-part` is refused with `--idea` (the enhancer writes each part's action from the idea) and with a prompts file (`--next-part can't be used with a prompts file; --enhance writes the later parts of each prompt.`). A run with only `--scene` or `--extend`, and no `--prompt`, may still use it.
- **A prompt alone is part 1 only.** With `--prompt` and no `--next-part` or `--enhance`, a job made in parts prints once `Parts 2-5 have no action: --prompt goes to part 1 only and they get the scene only. Use --enhance to spread it over all parts, or add --next-part for each.` The range ends at the video's last part; a two-part video prints the form for one part, `Part 2 has no action: …`. With no `--scene`, the line says they continue from the last frames instead. A video with no `--prompt` at all gets no such line: its parts are sent the scene alone, or continue from the last frames with no scene.

### Write the parts with --enhance { #parts-enhance }

```bash
ziv-video -m ltx-4 --frames 481 --auto-chain --enhance --scene "A rider in a dust-red coat, a salt flat at sunset" --prompt "She rides toward the far hills and stops at a lone well."
```

With `--auto-chain`, `--enhance` writes the scene and one action per part before the model loads, once for each clip, and shows how the text is read:

- **Scene only** (no `--prompt`, no `--next-part`): the enhancer writes what happens in that scene, one action per part, in order.
- **A lone `--prompt`:** it is the whole story, spread over all the parts in order.
- **`--prompt` and some `--next-part`:** each filled text, `--prompt` included, is rewritten as its own part and keeps its events and quoted lines. A blank one stays blank and gets the scene only.

By default the scene is rewritten to say only how things look; `--enhance parts=action` keeps your scene exactly and writes only the actions. If the enhancer can't write a text for every part, the job is made with your own texts and a warning; see [The enhancer could not write a text for each part](../reference/troubleshooting.md#parts-not-written). A job made as one clip is enhanced as before.

## Review each clip (--review) { #review }

```bash
ziv-video -m ltx-4 --review --prompt "A sailing boat crossing a bay at golden hour"
```

`--review` needs a terminal. Each clip, extension or part pauses once, before its upscale when `--upscale` is given, and the command prints the clip's path. Press ++y++ to keep it, ++r++ to make it again with a new seed, ++n++ to end the video and keep its earlier parts (a single clip or part 1 is discarded; the prompt says what is kept, such as `discard video` or `keep only part 1`) or ++q++ to quit the batch. After ++r++ it asks for a new action and then a new scene, for this part and the ones after it; Enter keeps each. In a video made in parts, ++e++ is offered on every part but the last: it keeps the clip and asks for the next part's text and then the scene, and Enter keeps each. It works with `--extend` and `--auto-chain` too. See [Review a clip](../guides/video.md#review-a-clip).

## Use MiniMax H3 { #minimax-h3 }

```bash
ziv-video -m h3 --prompt "A rider gallops across a salt flat at sunset, dust trailing behind" --frames 124 --steps 4
```

MiniMax H3 is stronger on dynamic scenes and much larger and slower than LTX. It has its own rules:

- **Frames** are `17k+5`: 22, 39, 56 … 124 (the default) … Another count moves up to the next one, with a warning.
- **Steps** are `4` or `8`; the default is `8`. Another count moves to the nearest, a tie to `8`.
- **The estimated time** of the job is printed when it starts. It leaves out the one-time preparation of the first run.
- **Upscale** (`--upscale 2`) works on Windows and Linux only, and not for a clip made from `--audio-file`.
- **Extend** takes only 24 fps sources whose width and height are multiples of 32 (64 with `--upscale`). Clips the app made pass.
- **`--low-memory`** changes nothing: H3 always streams its blocks.
- **`--lora`** takes MiniMax H3 LoRAs only.

### Use references (--reference) { #use-references-reference }

```bash
ziv-video -m h3 --reference man.png --prompt "The man from <Picture 1> walks into the kitchen."
ziv-video -m h3 --extend clip.mp4 --reference man.png --extend-seconds 4 --prompt "The man from <Picture 1> turns to the window."
```

`--reference` takes up to nine images, comma-separated, named `<Picture 1>`, `<Picture 2>` and so on in `--prompt` in the order you list them. Pass it again on every `--extend`. See [Keep a person or place in a clip](../guides/video.md#references).

## Upscale while generating

```bash
ziv-video -m ltx-4 --upscale 2 --prompt "A sailing boat crossing a bay at golden hour"
```

The clip is rendered at half size, enlarged 2× and refined at full size. Width and height are rounded to 64 pixels so the half-size stage stays on the 32 pixel grid. `--upscale` also works with `--extend` and `--auto-chain`; with `--auto-chain` every part is upscaled. The first use downloads the upsampler on Windows and Linux. See [Upscaling](../concepts/upscaling.md#video-upscale).

## Use a LoRA or save memory

```bash
ziv-video -m ltx-8 --lora my-video-style:0.8 --prompt "A rainy street at night, neon signs"
ziv-video -m ltx-8 --no-low-memory --prompt "A rainy street at night, neon signs"
```

`--lora` works as for images: `name:weight`, comma-separated; see [LoRAs](../concepts/loras.md). `--low-memory` is on for LTX and frees each part of the model once it has run; `--no-low-memory` keeps every part loaded, which needs more memory. `ziv-video` warns when a clip may not fit in memory and carries on. See [Fit a clip in memory](../guides/video.md#fit-a-clip-in-memory).

## Make several clips from an idea

```bash
ziv-video -m ltx-4 --idea "a fox running through deep snow" -r 4 --enhance camera=tracking
```

You get four clips, each from its own scene and action that the enhancer writes from the idea before the model loads. `-r` sets how many, and `--enhance` and `--enhance-note` guide every prompt. With `--image`, the first frame fixes who and where and the prompts vary the action, the camera move and the moment. A clip whose prompt can't be written isn't made. With `--auto-chain`, a video made in parts also gets a written action for each part. `--idea` overrides `-p` and can't be combined with `--scene`, `--extend` or `--next-part`; the full list is in the [command reference](reference.md#ziv-video). See [Start from an idea](../guides/better-results.md#start-from-an-idea).

## Run a prompt file

```bash
ziv-video -m ltx-4 -p clips.yaml -r 2
```

Every prompt of the file makes a clip, and `scene:` in an entry sets its scene. See [Batches and prompt files](batches.md).

## How seconds map to frames { #how-seconds-map-to-frames }

`--frames` counts frames, and both models run at 24 frames per second. Take seconds × 24 and the model moves it to a count it can make: LTX to the nearest `8k+1`, MiniMax H3 up to the next `17k+5`.

| Length | LTX | MiniMax H3 |
|---|---|---|
| 2 s | 49 | 56 |
| 3 s | 73 | 73 |
| 5 s (the default) | 121 | 124 |
| 8 s | 193 | 192 |
| 10 s | 241 | 243 |

A count that isn't valid is moved with a warning, so a close number works. There is no upper limit, but a longer clip needs more memory.

## Flags

Every flag, with its default and limits, is in the [command reference](reference.md#ziv-video).

| Flag | Does | In the Web UI |
|---|---|---|
| `-m` | The model | **Model** |
| `--scene` | Who and where, the look, the camera | **Scene** |
| `--prompt` | What happens | **Action** |
| `--idea` | An idea the enhancer writes a scene and action from for every clip | **Prompt source** → **Idea** |
| `-p` | A prompt file | **Prompt source** → **Prompt file** |
| `-r` | How many times to run each prompt | **Batch size** |
| `--ratio`, `--size` | Shape and resolution | **Ratio**, **Resolution** |
| `-W`, `-H` | Exact width and height | **W × H** |
| `--frames` | Length in frames | **Duration (s)** |
| `--steps` | Steps | **Steps** |
| `--seed` | The seed, used for every run | **Seed** |
| `--image`, `--end-image` | First and last frame | **First frame**, **Last frame** |
| `--audio`, `--no-audio` | Keep or remove the sound | **Audio** |
| `--audio-file`, `--audio-start` | An audio track to follow, and where in it to start | **Audio track**, **Start at** |
| `--extend` | Continue this video | **Extend**, **Extend from** |
| `--extend-from` | Continue from a point inside it | **Extend from** |
| `--extend-seconds`, `--extend-frames` | How much to add | **Extend by (s)** |
| `--auto-chain` | Make a video that is too large in parts, each continuing the last | **Auto chain** |
| `--longest-part` | The longest a part may be, in seconds | **Longest part (s)** |
| `--next-part` | The action of one part after the first, repeated for more parts | **Parts** boxes |
| `--lora` | LoRAs and their weights | **LoRAs** |
| `--upscale 2` | Upscale while generating | **Upscale** |
| `--review` | Pause on each clip or part to approve, retake or discard it | **Review** |
| `--low-memory`, `--no-low-memory` | Free each part of the model once it has run | **Low memory** |
| `-o` | The output folder | **Output folder** (Config page) |
| `--format` | Output format; only `mp4` | |
| `--enhance`, `--enhance-note`, `--no-enhance` | Rewrite the prompt first | ✨ **Enhance**, **Direction** |
| `--enhance-model` | The enhancer model | **Prompt enhancer model** (Config page) |
