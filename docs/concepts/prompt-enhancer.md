# Prompt enhancer

The prompt enhancer rewrites a prompt with more visual detail before an image or video is made. It works on images and video; the audio tab has its own helpers, described in [Make music](../guides/music.md#enhance-the-prompt) and [Make speech and sound](../guides/speech-and-sound.md#script-helper).

## What it does

The enhancer is a small language model that runs on your machine. Nothing is sent anywhere.

```text title="Your prompt"
a fox in snow
```

```text title="Enhanced, with Natural photo and Serene (an example)"
A red fox curled in fresh powder snow at the edge of a birch forest, soft overcast morning light, frost on its whiskers, shot on a 200mm lens at eye level, muted whites and warm orange fur.
```

## Fast and Smart { #fast-and-smart }

There are two built-in enhancer models. **Fast** is the default. **Smart** is larger and follows your options and wording more closely: it keeps counts, adds fewer things you didn't ask for, and writes better JSON captions. It needs more memory and a larger download: about 24 GB on Windows and Linux (it needs about 9 GB of graphics memory) and 6.8 GB on macOS (it needs a Mac with 16 GB or more).

| Platform | | Model |
|---|---|---|
| macOS | Fast | `TheCluster/Qwen3.5-4B-Heretic-MLX-mxfp4` |
| macOS | Smart | `ailexleon/gemma-4-12B-it-qat-uncensored-heretic-mlx-4Bit` |
| Windows, Linux | Fast | `coder3101/Qwen3.5-4B-heretic` |
| Windows, Linux | Smart | `coder3101/gemma-4-12B-it-qat-q4_0-unquantized-heretic` |

Fast is an uncensored variant of Qwen3.5 and Smart one of Google's Gemma 4, because small instruction-tuned models often refuse or tone down ordinary creative prompts, such as a battle scene, a horror shot or a villain's portrait.

- **When Smart doesn't fit,** the Web UI says why and Fast runs; the command line warns and uses Fast.
- **The download** happens the first time a model is needed (the Web UI asks first, with its size), or ahead of time from the [Models page](../web-ui/models.md).
- **Memory:** see [Memory](memory.md#the-prompt-enhancer).
- **Without a CUDA GPU,** Windows and Linux run only the enhancer on the CPU (image and video generation still need the GPU). It works, but each rewrite can take a few minutes and about 10 GB of memory.

??? note "Use your own enhancer model"

    Any chat model works, but only one that can see images looks at your [images](#what-the-enhancer-knows-about-the-job); with any other the prompts are written from the text. Set **Prompt enhancer model** on the [Config page](../web-ui/config.md) to a Hugging Face `owner/name` (optionally `@revision`) or a local folder, or pass `--enhance-model` for one run. Thinking-tuned or heavily merged models are slower and follow the length and style options less reliably.

## Options { #options }

**Nothing is picked by default.** With every choice at Keep, the enhancer still rewrites: it adds concrete visual detail where your prompt is thin. Options steer that rewrite.

Options are Style, Mood, Theme, Shot, Angle, Palette, Focus on and Length, plus Camera, Pace, Describe and Sound for video and a free-text Direction. Each is described in its menu, and the command line and prompt files take them as keys and short values: every one is in [the spec](../cli/reference.md#the-spec).

### Length

When you pick no Length, **Same** applies, except that with reference pictures the default Length shortens a long text and leaves a short one about as it is: the pictures supply the look, so a long text only adds filler. Length is a target, not a guarantee: **Same** grows a very short prompt a little, **Shorter** keeps every element you named, so a prompt full of named things shrinks only a little, and results are capped. The numbers are the [`prompt_enhancer.length` settings](../reference/configuration.md#prompt_enhancer).

## What it keeps and knows

This is what **Enhance** promises, for a prompt you wrote. An idea is written differently; see [Writing from an idea](#writing-from-an-idea).

The enhancer keeps your subject and every detail you describe. It adds only things that can be seen, no smells or story, and never adds new people, animals or major objects.

- **Names and quoted text are copied exactly.** A name, and text in quotes such as a sign's `"OPEN 24 HOURS"` or a line of dialogue, stay word for word. If a rewrite changes it, the enhancer tries once more; if that also fails, the rewrite is used with a note (*A quoted text was changed in the rewrite*) so you can fix it.
- **Random choices are picked first.** A `{a|b}` in your prompt is resolved before the rewrite, so the rewrite has none left. Enhance again for a different pick. See [Prompt syntax](prompt-syntax.md#random-choices).

### Sound { #sound }

For video with audio on:

- Every sound and quoted line of speech you wrote is kept, word for word. Spoken and sung words are written in double quotes.
- When your text says someone speaks or sings ("he tells a joke", "a song for the last night of summer"), the enhancer writes the words itself, in quotes. This holds for every video, with or without images, and whichever Sound options are picked.
- With no Sound option picked, no other sounds are added.
- **Ambience** and **Sound effects** describe the setting's soundscape and sounds that match the action. **Music** describes music in the scene or a score.
- **Dialogue** also writes short lines that fit the scene when your text doesn't mention anyone speaking, says who speaks and in what voice, and lets only people already in the scene talk.

With audio off, and for images, no sounds are described. In a silent video, quoted speech may be dropped, but quoted lettering is kept.

### What it knows about the job { #what-the-enhancer-knows-about-the-job }

The enhancer knows the frame's shape, the clip length, whether there is a start or last image, and any [references](../guides/images.md#references).

It also looks at the images. With a start image or first frame, a last frame or references, and when you extend a clip, it looks at each image once, before it writes, and writes the prompt with what it saw. This takes a few seconds per image, and the status reads *Looking at the images*. It applies to **Enhance** and **Idea**, in the Web UI and on the command line, and to the Workspace **Enhance** button. In the Web UI the button and the jobs you start share what the enhancer saw, so an image you haven't changed is not looked at again. A job without images looks at nothing.

- **A start image** gets a full description of the finished picture: what stays, with the changes you ask for.
- **A first frame** is where the clip starts, so the scene matches it and the action carries what moves and changes. With a **last frame**, the clip ends there, and the action says how it gets from one to the other.
- **The frame a clip continues from** is described when you extend a clip: the clip's last frame, or the frame you extend from. The new action starts from what is on screen, so you only write what happens next. With MiniMax H3, it also looks at the references you give an extension.
- **References** are given a plain name, such as "woman" or "street", and the enhancer writes "image 1" (`<Picture 1>` in a video prompt) right after its own word for each one. It doesn't describe how a referenced person or thing looks, because the model takes that from the picture. So with a picture of a woman, "she dances" is enough, and with a woman and a street, "she dances in this street" works.
- **Picture numbers you write are kept.** Phrases such as "image 1" stay as you wrote them. If a rewrite drops one, the enhancer tries once more, then uses the rewrite and warns you.
- **What it can't tell, you still say.** The enhancer sees a picture, not what should happen next, so name the action or the change you want in your own words.
- **If it can't look,** because your own enhancer model can't see images or because one image can't be read, the prompts are written without it and a warning says so on the command line and on the **Enhance** button. See [Troubleshooting](../reference/troubleshooting.md#prompt-enhancer).

## Video: scene and action { #video-scene-and-action }

For video, one rewrite returns two parts, a **scene** and an **action** (see [Make video](../guides/video.md#scene-and-action)).

Style, Mood, Theme, Shot, Angle, Palette and Focus on shape the scene; Camera, Pace, Describe and Sound shape the action; Direction and Length shape both. **Rewrite** chooses between **Scene and action** (`both`) and **Action only** (`action`).

The default depends on the workflow, and on whether a first frame is set. The choice is remembered separately for runs with and without a first frame:

- **Video without a first frame** rewrites both, splitting what you wrote: setting, look and camera setup go to the scene, events in order to the action.
- **Video with a first frame** rewrites the action only when you gave a scene (what the image shows), so it isn't restyled. With a blank scene it writes a short scene too.
- **Extend** rewrites the action only when the clip has a scene, so a chain of extensions keeps its look. It uses the previous clip's prompt and the frame it continues from as context, so it doesn't repeat its actions or lines.

Action only needs a scene: with a blank one, both parts are written, and the scene options have no effect with Action only. If the enhancer doesn't return both parts, its rewrite is used as the action and a warning says so.

### Video made in parts { #enhance-for-parts }

With [Auto chain](../guides/video.md#auto-chain), **Enhance** writes the Scene and a text for every part, and reads the boxes this way:

- **Scene only:** the enhancer writes what happens in that Scene, one action per part, in order.
- **Part 1 only** (every later box empty): your Action is the whole story, and it is spread over all the parts in order.
- **Some later boxes filled:** each filled box, Part 1 included, is rewritten as its part and keeps its events and quoted lines. An empty box stays empty, and its part gets the Scene only.

With **Scene and action** the Scene is rewritten to say only how things look; with **Action only** your Scene is kept as it is, and a blank Scene falls back to **Scene and action**. If the enhancer can't write a text for every part in two tries, nothing is replaced and your own texts are used; see [Troubleshooting](../reference/troubleshooting.md#parts-not-written). The boxes and what **Generate** sends are in [Give each part its own text](../guides/video.md#part-text).

## JSON captions (Ideogram 4) { #json-captions-ideogram-4 }

[Ideogram 4](../reference/models.md#ideogram-4-instant) reads structured JSON captions. With `ideo`, **Write as: JSON** (`--enhance-format json`) writes a full caption from your prompt: a summary, the look, lighting and colours, the background, one element per thing you named, and the lettering you asked for.

- The same options apply: Style decides photo or artwork, Mood and Theme shape the look, Focus on and Length decide how much is described.
- A palette's exact colours go into the caption's colour palette, and its colour names into the descriptions of the things in the picture. Shot and Angle are asked for in the camera line. Ideogram 4 often keeps eye level whatever the angle.
- Quoted text (`"OPEN"`, `'LISBOA'`, `「パン屋」`) and names after *called* or *named* become text elements, copied exactly. Signs you mention without their words may get short words that fit, in the language you name.
- The caption appears in the **Enhanced** tab, laid out for reading, and you can edit it there.
- If the enhancer returns no usable caption twice, the run reports it and keeps your prompt.

**Smart** writes noticeably better captions than Fast.

## Writing from an idea { #writing-from-an-idea }

**Idea** (`--idea`) uses the same enhancer and the same options, but starts from what you'd like to see, not from a prompt to rewrite. Each image or clip in a job gets its own prompt, written from the idea before the model loads. The steps are in [Start from an idea](../guides/better-results.md#start-from-an-idea).

- **It invents within the idea.** What the idea leaves open is filled in, differently for every item: an image's subject details, setting, composition and light, or a clip's who and where and what happens. What the idea says stays.
- **A start image or references fix the subjects.** The enhancer looks at them (see [What it knows about the job](#what-the-enhancer-knows-about-the-job)), and the prompts then vary the rest. For an image that is style, mood, light and detail with a start image, and composition, pose, light, mood and detail around the references. For a clip it is the action, the camera move and the moment.
- **Options are guidance.** Style, Mood, Theme, Shot, Angle, Palette, Focus on, Length, Direction and, for video, Camera, Pace, Describe and Sound apply to every prompt. A choice left at Keep (*Left to the idea* in the panel) adds nothing, so the idea decides. Length counts from the idea's own length, or about 50 words when it is shorter. For a clip, one writing gives the scene and the action together, so there is no **Rewrite** choice.
- **Prompts are in English,** whatever language the idea is in. Quoted text, names and "image 1" are copied as you wrote them.
- **Trigger words in the idea are kept.** A LoRA trigger word that your idea contains is in every written prompt: if the writer drops it, it is put back at the start (at the start of a video's scene, so every part of a video made in parts has it). A trigger word the idea doesn't contain is never added.
- **A video made in parts gets a scene of looks and an action for each part.** With [Auto chain](../guides/video.md#auto-chain), one writing gives a scene that says only how things look (who and what they wear, each place, the light, the voices) and one action for each part, with that part's own camera. The scene goes into every part and each action is only that part's events, so no part acts out the others. Speech goes in the part where it is said: with a sound track, a quoted line in the scene is moved to Part 1, or dropped when a part already says it. A try that loses a spoken line is made once more, then used with a warning. A reply without an action for every part counts as a failed try.
- **An item with no prompt isn't made.** A prompt that can't be written after two tries is never replaced by the idea itself. The other items go on; if none is written, the job fails before the model loads (see [Troubleshooting](../reference/troubleshooting.md#idea-prompt-not-written)). **Skip** while the prompts are written leaves the current item unmade too; if you skip every one and none failed, the job ends as stopped, not failed.

On Ideogram 4, an idea is written as a plain text prompt, never a JSON caption: **JSON caption** isn't shown in Idea mode.

## Enhancing every prompt in a job or file { #enhance-every-prompt }

A rewrite can be made by hand, for one prompt, or as part of a job, for every prompt in it. A job rewrites each prompt after its random choices are picked, and works with inline prompts and prompt files. The [Workspace](../web-ui/workspace.md) describes the Enhance controls; the steps for a batch are in [Run batches from prompt files](../guides/batches.md#enhance-a-whole-batch).

- **In the Web UI,** the **Enhance each image when generating** setting (**Enhance each clip when generating** on the Video tab) rewrites each prompt as its image or clip starts. The job card shows *Enhancing prompt N of M*, and a prompt that couldn't be enhanced is generated from the original.
- **On the command line,** `--enhance` rewrites every prompt of the run.
- **Before the model loads.** All rewrites happen first; see [Memory](memory.md#the-prompt-enhancer).
- **Repeat and automatic retries** keep the image's random choices and its enhanced prompt, and change only the seed.

### In prompt files { #in-prompt-files }

An entry with an [`enhance:` key](prompt-syntax.md#the-enhance-key) is enhanced on every run. On the command line:

- `--enhance` enhances every prompt and overrides the entries' settings;
- `--no-enhance` turns all of it off;
- `--enhance-format json` with a prompt file writes captions only for entries with their own `enhance:`, unless you add `--enhance`.

## What is recorded { #what-is-recorded }

The enhanced prompt is what's stored in the image or video, so the Gallery shows and reuses the prompt that was actually used. The file also keeps your own prompt and how it was enhanced: the options, the enhancer model and Text or JSON. **Reuse settings** brings both back.

A prompt written from an idea is stored the same way, without the idea: the file's own prompt is the written text, and **Details** reads *Fast · From an idea* (or *Smart*), followed by the options you picked. **Reuse settings** brings back that prompt as plain text, in **Prompt** mode. A video made in parts also keeps the action of each part, and **Reuse settings** puts Part 1 in the **Action** box and the rest in the later part boxes. The idea itself isn't saved with the file or in **Recent prompts**; **Load settings** on the job in the [Job log](../web-ui/job-log.md) brings back the idea and its options.

The command line prints the rewrite while prompts are enhanced and again before each image or clip.

## Where you set it

- **Web UI:** the ✨ **Enhance** button in the prompt box and **Enhance each image when generating** (**clip** on the Video tab; see [Workspace](../web-ui/workspace.md)); **Prompt enhancer model** on the [Config page](../web-ui/config.md).
- **Command line:** `--enhance [SPEC]`, `--enhance-note`, `--enhance-model` and `--enhance-format`, as in `ziv-image -m klein9b --prompt "a fox in snow" --enhance style=photo,mood=serene` (see [the spec](../cli/reference.md#the-spec)). For an idea, `--idea TEXT` with the same options.
