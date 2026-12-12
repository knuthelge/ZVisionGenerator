# Make video

Make a clip with sound from a prompt or from a starting image, give it a first and last frame or an audio track of your own, and continue a clip you already have. Videos are made with LTX or MiniMax H3. The controls are described in [Workspace](../web-ui/workspace.md); this page says what they do and how to use them.

Everything here is in the **Video** tab. Its **Extend** kind continues a clip. **On a phone,** tap a chip in the strip under the preview, or **All** for every setting; see [Phones, tablets and other computers](../web-ui/devices.md#video-on-a-phone).

## Pick a model { #pick-a-model }

Every video model makes video with sound from a prompt or a starting image, takes an optional last frame, and can extend a clip. They differ in what they need:

| Model | Alias | Choose it for |
|---|---|---|
| LTX-2.3 4-bit | `ltx-4` | The least memory of the LTX models |
| LTX-2.3 8-bit | `ltx-8` | Closer to the full model, with more memory |
| LTX-2.5 4-bit | `ltx25-4` | The newer LTX, with the memory need of `ltx-4` |
| MiniMax H3 | `h3` | Dynamic scenes; much larger and slower |

On a 32 GB Windows or Linux machine, use **LTX-2.3 4-bit** or **LTX-2.5 4-bit**. What each model is like, with its download size, memory and timings, is in [Models and licences](../reference/models.md#video-models).

The first run of a model downloads it and, on Windows and Linux, prepares it for your graphics card, which takes a while. Later runs start much faster.

## Describe the scene and the action { #scene-and-action }

A video prompt holds two kinds of text, in the **Scene** and **Action** boxes:

- **Scene** is who and where, their look, the style and the camera setup. It describes the clip as a whole and stays the same from one clip to the next.
- **Action** is what happens, in time order, with camera moves, sounds and quoted dialogue.

```text title="Scene"
A knight in a grey castle courtyard, overcast, handheld camera.
```

```text title="Action"
She draws her sword and turns to the gate. "Open it," she says. Wind howls over the walls.
```

Both are optional, and you can leave **Scene** empty and write everything in **Action**. A run needs one of them, and a scene alone is a valid run. The model receives the scene first, then the action.

Keeping the scene apart pays off when you make several clips of the same place and when you [extend](#extend-a-clip) a clip: the scene carries over and you only write what happens next. The [prompt enhancer](../concepts/prompt-enhancer.md#video-scene-and-action) writes both parts, or only the action. Prompt files use `prompt:` for the action and `scene:` for the scene; see [Prompt syntax](../concepts/prompt-syntax.md).

## Set the length, size and steps

- **Duration (s)** is the clip's length in seconds, not frames. It snaps to a length the model can make, at the model's frame rate, and shows the frame count beside it. The default is 5 s (121 frames for LTX, 124 for MiniMax H3). There is no upper limit, but a longer clip needs more memory; [Auto chain](#auto-chain) makes one that is too large in parts.
- **Ratio** and **Resolution** set the size. The default is `16:9` at `s` (768×448). `xs` is for quick tests; `m` and `l` are 576p and 720p. Every preset is a multiple of 64, so a 2× [upscale](../concepts/upscaling.md#video-upscale) keeps its exact size.
- **Higher resolution:** to make a finished clip bigger, [upscale it](../concepts/upscaling.md#upscaling-an-existing-video) from the Gallery; see [Upscale a video](../web-ui/gallery.md#upscale-a-video).
- **Steps** is at most 8 for LTX, which is also its default; fewer steps are faster and rougher. MiniMax H3 takes 4 or 8, with 8 the default.

??? note "Sizes and frame counts"

    ### Video sizes and frame counts { #sizes }

    | Preset | 16:9 | 9:16 | 1:1 |
    |---|---|---|---|
    | `xs` | 576×320 | 320×576 | 384×384 |
    | `s` | 768×448 | 448×768 | 576×576 |
    | `m` | 1024×576 | 576×1024 | 768×768 |
    | `l` | 1280×704 | 704×1280 | 960×960 |
    | `xl` | 1600×896 | 896×1600 | 1216×1216 |

    The models have rules for size and length, and other values are corrected with a warning:

    - **Width and height** are multiples of 32, or 64 with upscaling.
    - **Frames** follow `8k+1` for LTX (9, 17, 25 … 121) and `17k+5` for MiniMax H3 (22, 39 … 124, 141). LTX moves another count to the nearest valid one; H3 moves it up to the next.

## Start from an image (and end on one) { #start-from-an-image }

Add the starting image as the **First frame** in the **Images** section of **Video**: browse the server, upload from your device or drop a file on the row. Without one, the clip is made from the prompt alone. **On a phone,** the **Images** chip holds it.

The image is scaled to cover the video size, keeping its shape, and whatever overflows is cut from the centre. Pick a **Ratio** close to the image's shape to keep all of it.

Describe what the image shows in **Scene** and what happens in **Action**. The [enhancer looks at the image](../concepts/prompt-enhancer.md#what-the-enhancer-knows-about-the-job) before it writes, so it makes the scene match the first frame and writes the action as motion and change.

### First and last frame { #first-and-last-frame }

Add a **Last frame** under the first frame and the clip runs from one image to the other. Every video model takes one. A last frame needs a first frame. The frames' orientation and transparent areas are handled as for a [start image](images.md#start-from-an-image).

- **The last frame is a looser match than the first.** The clip ends close to the image, not on it. With MiniMax H3 the first frame is a close re-render of the image too.
- **Use two images of the same scene,** seen from about the same place. If they show different places, the clip cuts (LTX) or dissolves (MiniMax H3) to the last image near the end.
- **Give a big change time.** A new pose or a long camera move needs a few seconds.

With a last frame, the enhancer writes the change that leads from one image to the other instead of inventing an ending. A clip made from two images records both, and **Reuse settings** loads both.

### Use a frame of a video { #a-frame-of-a-video }

A moment in a video you already have can be the first or last frame of a new clip, or a reference. Pause the video in the viewer or the Workspace preview, click its time and choose **First frame**, **Last frame** or **Reference**; see [Use a paused frame](../web-ui/gallery.md#use-a-paused-frame). The frame is read at the video's full size.

- **First frame** and **Last frame** open **Video** with the frame in that slot.
- **First frame** also puts the clip's scene in **Scene** and empties **Action**. A clip with no recorded scene leaves your text alone.
- **Last frame** touches no text, and a frame already in the other slot stays, even one from another video.
- **Reference** joins the Video tab's [references](#references) when **Video** is open on a model that takes them (MiniMax H3), and otherwise the Image tab's [references](images.md#references). No text changes.

## Keep a person or place in a clip { #references }

MiniMax H3 takes up to nine [references](images.md#references) in **Images** on **Video**: a person, an object or a place the clip keeps. LTX takes none; with an LTX model, make the first frame with FLUX.2 Klein and references, then use it as the **First frame** (in the viewer, **Use as** → **First frame**). For a longer or bigger change, make a second image the same way and use it as the **Last frame**. On H3 too, the best start is a Klein still as the **First frame** plus the portrait as a reference.

1. Choose **MiniMax H3** and add the pictures as **References**. They are labelled `<Picture 1>`, `<Picture 2>` and so on.
2. Name them in **Action** as the labels show, for example: *The man from `<Picture 1>` walks into the kitchen.*
3. Press **Generate**.

- **They work** in text to video, image to video (with or without a last frame) and Extend, with an audio track and with upscale. In Extend a reference keeps the face from drifting from one extension to the next.
- **Extend** in the Web UI keeps its own references, apart from **New**'s, and fills them with the clip's own; remove one you don't want. On the command line, pass `--reference` again on each Extend.
- **A big camera move in the default 2 s Extend can cut to a new shot,** so give it a longer Extend, for example 4 s.
- **On stock `h3`, a clip with references runs MiniMax's reference model;** your LoRAs still apply. A [converted](models.md#minimax-h3-video-fine-tunes) fine-tune always runs itself, with or without references.
- **The first job with references on stock `h3` downloads about 17 GB on top of MiniMax H3** and builds a copy of the model, which needs disk space of its own; later jobs reuse it. A converted model needs neither. See [MiniMax H3](../reference/models.md#minimax-h3).

## Add sound or an audio track { #sound }

Sound is made together with the picture. Turn **Audio** off for a silent clip. On Windows and Linux the LTX track is 48 kHz stereo AAC; MiniMax H3 makes stereo sound at 32 kHz (48 kHz in an extended clip).

With the [prompt enhancer](../concepts/prompt-enhancer.md#sound), its **Sound** options add ambience, effects, dialogue or music, and sounds you wrote are always kept. To use a sound of your own instead, give the video an audio track.

### Follow an audio track { #audio-track }

Give a video an audio file and the clip follows it: the picture is made to match the sound, and the clip's sound is exactly that track. In **Audio track**, which comes after **Images**, choose a file by path, **Browse**, upload or drop: an audio file (WAV, MP3, M4A, FLAC or OGG) or a video, whose sound is used (MP4, MOV, M4V, MKV or WebM); a video with no sound can't be used. Set **Start at**. It works for text to video, image to video and [Extend](#extend-a-clip), on LTX-2.3 (`ltx-4`, `ltx-8`), LTX-2.5 (`ltx25-4`) and MiniMax H3 (`h3`). MiniMax H3 can't upscale a clip made from a track. **On a phone,** the **Track** chip opens it.

- **Start at** is where in the track the clip's sound starts, in seconds.
- **The clip keeps its length.** Where the track runs out, the sound is silence.
- **The track is the sound,** so the **Audio** switch and the enhancer's **Sound** options don't apply while one is set.
- **A music video:** to make a video to a song, give the video the song as its track and the picture follows the music. Make the song first with [Make music](music.md).
- **A clear voice syncs best,** and it should fit the face: a man's face with a woman's voice may not sync. Songs work too.

To use a take from the **Audio** tab as the track, see [Make music](music.md) and [Make speech and sound](speech-and-sound.md).

To cover a track longer than one clip, extend the clip: an extension of a clip made from a track fills in the same file with **Start at** where that clip's sound ended, so the track carries on. Clear the track to get generated sound instead.

## Extend a clip { #extend-a-clip }

Extend continues a clip from where it ends: it generates what happens next, with sound, and writes a new file. Your original clip is never changed.

1. Start from the viewer: **Extend** (++e++) on a video, or its **⋯** menu. Or open **Video**, set the kind to **Extend** and choose the clip with **Browse**.
2. Write in **Action** what happens next, and set **Extend by (s)**.
3. Press **Generate**.

The extension takes the source's size and frame rate, and starts from its model and LoRAs when they're still installed. In the Web UI, Extend keeps its own prompt, model, settings, **Batch size** and **Seed** apart from **New**'s, and offers only the models that can extend: choosing a source never changes what **New** holds. **Reuse settings** on an extension brings back its source, scene, prompt, length, **Upscale** as it was made, and **Auto chain** when it was made in parts. **On a phone,** the **Extend** kind's **Source** chip takes the place of **Images**.

**Upscale** works in Extend as it does in **New**: the new part is made at half the clip's size, upscaled 2× and joined, so the clip keeps its size. The clip's width and height must be multiples of 64 (clips made with Upscale always are). A clip made with Upscale can be extended with Upscale on or off; with it off the extension is made at full size. MiniMax H3 upscales on Windows and Linux only. See [Video as it's made](../concepts/upscaling.md#video-upscale).

### Extend from a point { #from-a-point }

Extend can also continue from a moment inside the clip instead of from its end. The frame you choose is the last one kept: what came after it is dropped from the new file, and the extension carries on from there.

- **In the viewer or the Workspace preview,** pause the video at the frame you want, click its time and choose **Extend from**; see [Use a paused frame](../web-ui/gallery.md#use-a-paused-frame).
- **In the Workspace,** [Source video](../web-ui/workspace.md#source-video) has a handle to move the point. **Total** follows the cut.
- **At least 25 frames** (about one second) must come before the point, because the extension reads the last second of what is kept. A point at the end of the clip keeps all of it.
- **A clip made from an audio track** carries the track on from the point: **Start at** moves back by the dropped frames.

**Reuse settings** keeps the point, and the result records the original clip and the frame it continued from.

### How long the extension is

**Extend by (s)** is in seconds, at the source's frame rate, and snaps to a whole number of steps (8 frames, or 17 with MiniMax H3), so the result can be slightly longer than you typed. The default is 2 s and the minimum is one step. There is no upper limit.

### Scene and action when extending

- **Scene** is kept from the source, and you can edit it. **Use the clip's scene** puts the recorded one back. For a video whose scene changed at a review, that is the scene it ended on.
- **Action** starts empty: write only what happens next. An empty action continues naturally. **Use the clip's prompt** puts the source's own action there.
- With the enhancer on, it writes only the action by default, using the previous clip's action as context without repeating it, so a chain of extensions keeps the same look. For a clip made in parts, that is its last part's action.

Extend a result again to make the clip longer still. Several runs or several prompts make separate extensions of the same source, each with a new seed.

MiniMax H3 holds colours best when you extend its own clips. A clip from another program, an upscale or HDR copy from the Gallery, or an [Extend from a point](#from-a-point) is colour matched to its end instead.

If the source's model isn't downloaded, the default video model runs instead, and a LoRA the source used that is no longer installed is skipped.

??? note "What can be extended"

    ### What can be extended { #what-can-be-extended }

    Generate lists every reason a clip is refused. Before you pick a clip, know that it needs at least 25 frames (about one second), a width and height on the 32-pixel grid (64 with **Upscale**), and, with MiniMax H3, 24 fps. Clips made by the app pass.

??? note "Sound across the join"

    Sound continues across the join: the new sound is generated from the end of the source's sound, and the join is smoothed. A silent source stays silent, unless the extension follows an audio track.

    The original part is kept untouched when the new part can be attached as is, which is the case for clips the app made. Rotated clips, and clips from other tools encoded differently, are re-encoded once at high quality.

If an extension is refused, see [A video can't be extended](../reference/troubleshooting.md#a-video-cant-be-extended).

## Make a long video in parts { #auto-chain }

A clip too large for your computer's memory can be made in parts: each part continues the one before, and the parts join into one video. Switch **Auto chain** on and **Generate** does what you would otherwise do by hand, a short clip and then one [Extend](#extend-a-clip) after another.

**Auto chain** is a switch in **Sampling**, under **Duration (s)** in **New** and under **Total** in **Extend**. **On a phone,** it is in the **Length** sheet. It shows wherever the **Extend** kind does.

### When it makes parts

Auto chain acts on a job the [memory tag](../concepts/memory.md#the-memory-tag) calls **Too large**, as you have set it, and on a job longer than **Longest part**. On Windows and Linux, Auto chain also leaves 0.6 GB of the graphics card free for other programs, so a clip the tag calls **Tight** can still be made in parts. Any other job is made as one clip.

**Longest part (s)** sits under **Auto chain** while it is on, and empty (*Auto*) means no cap. It caps how long each part is, rounded up to whole Extend steps, so a longer video is made in parts even when it would fit in one go. Memory can still make parts shorter. A job with a **Last frame** runs as one clip. A **Prompt file** is planned once, and every prompt in it is made in the same parts: part 1 gets the prompt, and each later part gets the entry's scene alone (or continues from the last frames with none) unless **Enhance each image when generating** writes the parts.

- **When a job can't be split,** the hint says why and the job is made as one clip: a **Last frame** is set, or even the shortest part is **Too large** for this computer (*Even the shortest part is too large for this computer, so this runs as one clip.*). Auto chain never changes **Low memory**: on LTX with it off, a job whose shortest part is **Too large** but would not be with it on reads *Turn on Low memory to make it fit.* Turn it on yourself; see [Fit a clip in memory](#fit-a-clip-in-memory).
- **With Upscale on,** the job is judged with the upscale counted in, and every part is made small and upscaled.
- **A chain has no time estimate.**

### How the parts are made

- **New:** the first part is the longest clip that is not **Too large** and no longer than **Longest part**, then the fewest Extends that are not, each as long as it can be, the last taking what's left. A part may be **Tight**, as a single clip may.
- **Extend:** the fewest Extends that are not **Too large** and no longer than **Longest part**, each as long as it can be, the last taking what's left. The result is your clip followed by the new length, in one file; your clip itself is never changed or removed.
- **The seed** of part *k* is your seed plus *k* − 1, so a locked seed makes the same video again.
- **The Scene goes into every part, and each part has its own action.** Part *k* is sent the Scene and the action for its own seconds, so write the Scene as how things look and keep what happens out of it; see [Give each part its own text](#part-text).
- **With the [enhancer](../concepts/prompt-enhancer.md) on,** it writes the Scene and the actions once, before the first part is made.

### Give each part its own text { #part-text }

A long video needs a story that moves on, so each part is written for its own seconds. While Auto chain makes parts, **Compose** shows **Scene** and then one box for each part, **Part 1** to **Part *N***, each with the seconds it covers. Part 1 is the **Action**.

- **The Scene says how things look:** who is in the video and what they wear, each place, the style, the light and the voices. It is sent with every part, so a lasting trait belongs here. Leave out events and camera moves, or every part acts them out again.
- **A part's box says what happens in its seconds:** carry on from where the last part ended, say how the camera moves, and don't repeat earlier events.
- **Part *k* is sent the Scene and box *k*.** An empty box sends the Scene only, so the part carries on from the last frames of the part before it.
- **A box works like the Action:** `{a|b}` choices are picked again for each part.
- **In an Extend,** the parts' times start after your clip.
- **Boxes past the last part join the last part.** A note under the boxes says so, and each text goes back to its own box when the parts come back.

```text title="Scene"
A woman in a long red wool coat. A narrow wet cobbled street and a small warm café with a green door. Evening rain, cool blue street light, soft film grain.
```

```text title="Part 1 (Action)"
She walks toward the café holding a closed umbrella; the camera tracks beside her at eye level as she opens the door.
```

```text title="Part 2"
She steps inside, shakes the rain off her coat and sits by the window; the camera follows and settles beside the table.
```

```text title="Part 3"
A waiter walks over and stops beside her; the camera holds a steady medium shot.
```

#### What Generate and Enhance do with the boxes { #part-reading }

What happens depends on which boxes hold text:

| What holds text | Generate sends | Enhance writes |
|---|---|---|
| **Scene only** | Every part the Scene alone | What happens in that Scene, one action per part, in order |
| **Part 1 only** (every later box empty) | Part 1 the Scene and the Action; the other parts the Scene alone | The Action as the whole story, spread over all the parts in order |
| **Some later boxes filled** | Each part the Scene and its box; an empty box, the Scene alone | Each filled box, Part 1 included, rewritten as its part, keeping its events and quoted lines. An empty box stays empty |

- **With Part 1 only,** **Generate** sends the Action to part 1 only. To tell a story across the parts, press **Enhance** or fill the later boxes.
- **With Rewrite on Scene and action,** Enhance writes a Scene of looks only, in every case. With **Action only** it keeps your Scene as it is; see [Video: scene and action](../concepts/prompt-enhancer.md#video-scene-and-action).
- **Enhance fills the Enhanced tab,** with an Enhanced box for each part. **Generate** sends each box's Enhanced text when it has any, and yours otherwise; see [The prompt box](../web-ui/workspace.md#the-prompt-box).
- **A note above Generate** says when parts would get only the Scene, and when there is no Scene to keep people and places the same. It never stops **Generate**.
- **From an Idea,** the enhancer writes a Scene of looks and one action for every part, so the boxes are hidden; see [Writing from an idea](../concepts/prompt-enhancer.md#writing-from-an-idea).

**One clip has no parts.** The boxes are hidden, and **Generate** sends the Scene and the Action alone, when Auto chain is off, when the job fits as one clip and is no longer than **Longest part**, and when a **Last frame** is set.

!!! tip "Speech across parts"

    - Put a spoken line in the part where it is said. A line in quotes in the Scene is spoken in every part; a warning says so, and **Move to Part 1** moves the quoted sentences to the end of Part 1.
    - Describe each voice in the Scene, so it sounds the same in every part.
    - Keep a part's speech short and let it end before the part does.

??? note "Seams"

    Each part starts from the last frames of the one before, so a seam can show as a small jump in the picture or the sound. LTX carries 25 frames from one part to the next, and MiniMax H3 carries 22.

### While it makes parts

- **Nothing reaches the Gallery until the video ends.** The Workspace preview plays the newest finished part, muted, and a newer part waits behind a *Part 3 ready* chip while you watch one. When the video ends, the newest part is saved as one normal video.
- **Cancel** and **Skip** keep the parts that finished: the newest one is saved as the video. A part that was stopped is not in the file.
- **A failure after part 1** says *Part 3 of 5 failed*, with the reason, and the saved video keeps the parts that finished. A failure in part 1 saves nothing.
- **If the app is killed mid-run,** nothing is saved.
- **Pause** waits until the running part ends.
- **Repeat** makes the whole video again, with a new seed, after the last part.

### What the file records

The file records the whole video, its Scene and each part's action in order, whether you typed them or the enhancer wrote them. A scene changed at a review is recorded from the part where it changed. **Reuse settings** turns **Auto chain** on, sets **Longest part** as the video was made (empty when it had none), sets **Upscale** as it was made, and brings the Scene back, with Part 1 in the **Action** box and the rest in the later boxes, and **Details** lists the Scene, **Scene from part *k*** where a review changed it, and **Part 1** to **Part *N***; see [Reuse settings](../web-ui/gallery.md#reuse-settings). A later part you retook used a seed of its own, so the recorded seed doesn't make the video again. A part retaken with an edited action, or edited at an approval, is recorded with its edited text, so **Reuse settings** shows it.

## Review a clip { #review-a-clip }

Turn on **Review** (`--review`) to look at each clip before it goes on. It is in the **Video** group of *Settings* and works in **New**, **Extend** and **Auto chain**, with **Upscale** on or off. **On a phone,** it is in the **Audio** chip.

Every clip, extension or part pauses once: before its upscale when **Upscale** is on, otherwise when it is finished.

- **Approve** (++y++) carries on, to the upscale, the next part or the saved video. In a video made in parts, the **▾** beside it has **Approve and edit next part…** (++e++): an editor opens under the clip, filled in with the next part's text (the enhancer's text when it wrote it). Edit it and press **Approve and continue**; the next part uses your text as it is, and only that part's action changes. A blank text carries on from the clip.
- **Retake** (++r++) makes the clip or part again with a new seed. To change what happens, press the prompt line, edit the action in the editor under the clip and press **Retake**. The parts after a retaken part continue from the new one.
- **Scene** is a line in the editor of a retake and of **Approve and edit next part…**. Press **Edit** to change it: the new scene is used from that part on after a retake and from the next part on after **Approve and edit next part…**, and the box says which parts. It shows the scene the model gets, the enhancer's when it wrote it. A blank scene sends the action alone, and **Undo changes** puts it back.
- The third button (++n++) ends the video and says what is kept: **Discard video**, **Discard extension** (the clip you extended stays as it was), **Keep only part 1**, **Keep only parts 1–2** and so on. A batch carries on with its next video.

## Make an HDR copy { #hdr }

**HDR** on a video makes `<name>_hdr.mp4`, a copy with a wider range of brightness, in a **Natural** or a **Vivid** look. The original is never changed.

The copy plays as HDR only on a screen that can show it: Safari on a Mac, iPhone and iPad, and Chrome or Edge with HEVC on an HDR display. Elsewhere it plays without the extra brightness, and a browser that can't play HEVC can't play it at all; use **Download** and open the file in another player.

## Fit a clip in memory { #fit-a-clip-in-memory }

The [memory tag](../concepts/memory.md#the-memory-tag) beside **Model** says when a clip may not fit; it never blocks **Generate**. If the clip is slow or fails:

- **Make it shorter or smaller:** lower **Duration (s)** or **Resolution**. An extension needs only the memory of about the last second of the source plus the new frames, not of the whole result.
- **Make it in parts:** switch **Auto chain** on to keep the length; see [Make a long video in parts](#auto-chain).
- **Use fewer references.** On MiniMax H3 each one adds memory and time.
- **Keep Low memory on.** It is on by default for LTX and frees each part of the model once it has run; MiniMax H3 always streams its blocks. On Macs with 24 GB or less it also streams the transformer from disk, which is slower. Turn it off to keep every part loaded.
- **Switch to the smaller model.** On Windows and Linux, a model that needs more system memory than the machine has stops with an error before it loads. See [Switch to the smaller model](../concepts/memory.md#switch-to-the-smaller-model).

## From the command line

`ziv-video` takes the settings above as flags. It needs [ffmpeg](https://ffmpeg.org/) and offers to install it.

```bash
ziv-video -m ltx-4 --image start.png --end-image end.png --prompt "The lamp turns on"
ziv-video --extend clip.mp4 --extend-from 3.2 --prompt "She turns back to the sea."
```

More recipes and every flag are in [Make video](../cli/video.md).
