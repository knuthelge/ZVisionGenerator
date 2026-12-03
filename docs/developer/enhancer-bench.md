---
search:
  exclude: true
---

# Prompt-enhancer bench

The unit tests mock the enhancer, so they cover how a rewrite is asked for and parsed, not what a real model writes. The bench in `bench/enhance/` runs the real enhancer over fixed cases and counts how well the rewrites follow the request. Run it before and after changing the enhancer's wording (rules, option instructions, length plans) or a pinned enhancer model, and put the compare summary in the commit body or PR.

```bash
make enhance-bench ARGS="run --label main-fast"                  # all cases, Fast, 3 seeds each
make enhance-bench ARGS="run --label main-smart --model smart"
make enhance-bench ARGS="run --label try --tags quotes,short --seeds 1"   # tags include audio, lyrics, script and fill
make enhance-bench ARGS="compare main-fast try"                  # writes bench/enhance/runs/compare-main-fast-try.md
make enhance-bench ARGS="rescore main-fast try"                  # recompute checks from stored outputs, no model
make enhance-bench ARGS="sheet main-fast try --label look --tags quotes"   # render the rewrites of image cases as a picture sheet
make enhance-bench ARGS="run --label idea-fast --tags idea"                 # Idea cases: write several prompts per seed from one idea
make enhance-bench ARGS="run --label chain-fast --tags parts --skip-tags holdout"   # every chain case (Idea and Enhance) without the held-out ones
make enhance-bench ARGS="run --label enh-parts-fast --tags enhance --skip-tags holdout --seeds 10"   # the Enhance chain cases without the held-out ones
make enhance-bench ARGS="compare idea-fast idea-smart"            # variety and near repeats, overall and per tag
make enhance-bench ARGS="run --label vision-fast --tags vision --seeds 6"                          # the vision cases with notes
make enhance-bench ARGS="run --label vision-fast-plain --tags vision --seeds 6 --no-notes"         # the same cases and seeds without notes
make enhance-bench ARGS="run --label nonvision --skip-tags vision"                                 # every case without images
make enhance-bench ARGS="run --label see-fast --tags see --seeds 3"                                # the see cases
```

- **Cases** live in `bench/enhance/cases.yaml`: a prompt (and a scene for video), the `enhance:` settings, the job context (ratio, frames, fps, audio, reference image, the extend source's prompt) and optional expectations (`keep`, `count`, `forbid`). Seeds come from the case id, so a run repeats with the same model, platform and settings.
- **A run** loads the enhancer once and calls the same functions preflight uses (`enhance_prompt`, `enhance_video_prompt`, `enhance_caption`, `enhance_audio_caption`, `improve_lyrics`, `edit_script`, `fill_in`). It writes `results.jsonl` (one line per case and seed, with the system prompt, the output, every model call and the checks) and `meta.json` (commit, model, revision, temperature) to `bench/enhance/runs/<label>/`, which is ignored by version control.
- **Vision cases** (tag `vision`; the reference cases also `refs`) list their images under `context.images` as file names in `bench/enhance/images/`: `first` (or `start`), `last` (or `end`) and `references`. The files set `reference_image`, `end_image` and `references`, so a case that lists images sets none of those itself; a case may also set the three flags without images. The committed JPEGs are larger than the notes cap and were made with the app for this purpose.
  - **Describing.** Right after the load, a run describes each image once with the loaded enhancer (a frame and a reference have their own instruction, so one file can be described as both), shrunk to the app's cap (262,144 pixels). Every result keeps the `notes` the writers got and the `describe_seconds`; `meta.json` keeps the descriptions made and whether notes were used. `--no-notes` keeps the image flags and leaves the notes out, with the same seeds, so a with and a without run compare case by case. A model that can't see images runs the vision cases without notes and says so.
  - **See cases** (tag `see`, `see-k1` to `see-l3`) run on `see-*.jpg` pictures made with the app for these cases: `k` Klein reference pictures, `s` a Klein start picture, `l` an LTX first (and last) frame, `h` H3 reference pictures. Each binds a word of the idea ("she", "the dog", "this street") to one picture, and `forbid` lists the other pictures' places so a leak shows. With reference pictures the default Length works as Shorter when Shorter would cut the text (`with_reference_length`; an idea always counts from its 50 base words), and the bench length check follows it.
  - **Case set.** The keeps follow the images: the first item is what the first frame (or first reference) shows and the second what the last frame (or second reference) shows.

| Case | Mode | Images | Gates |
|---|---|---|---|
| `vision-face`, `vision-group` | Idea video | first frame | the first frame's subject in the prompt |
| `vision-cafe-first-last` | Idea video | first and last frame | the first frame's subject and the last frame's end state |
| `vision-r1-dog-room` | Idea image | two references (a dog, a room) | `image N` phrases, the dog running through the room at night, not a studio |
| `vision-r2-man-alley-idea-image`, `-idea-video`, `-enhance-image` | Idea image, idea video, enhance image | two references, the place first and the person second | `image N` or `<Picture N>` phrases, the man resting in (video: walking down) the alley, not the pier of his own photo |
| `vision-r3-bicycle-library` | Idea image | two references (an object, a room) | the object in the room, not in its own surroundings |
| `vision-r4-storm-alley` | Idea image | one reference (a place) | the place in a storm |
| `vision-img2img-idea` | Idea image | start image | the idea (alley at night in the rain, a cat on the step) applied to the start image, not its sunlight |
| `vision-img2vid-action` | Enhance video, action only | first frame | the action fits the frame; the scene is kept |
| `vision-img2vid-sign` | Enhance video, blank scene | first frame with lettering | a scene and action pair, not the format fallback; lettering quoted exactly or left out |

- **Checks:** usable, first try (no retry), format (scene and action pair, caption shape, audio shape), length within the planned range, quoted text kept exactly, `keep`, `count`, `forbid`, and for extensions no repeat of the earlier prompt. A silent video checks only quoted lettering, since it drops quoted speech by design. The vision cases add `references_kept` (the final text names every described reference by its exact phrase, "image N" or "<Picture N>"), `references_first_try` (the first model answer already did) and the report-only `notes_copied` (a run of eight words from a note appears in the text; lower is better, and it is left out of the case score). The reference checks apply only to references that have a note. The audio modes add their own, below.
- **Audio cases** name a `family`, the model whose rules the rewrite follows (`yue2`, `stable_audio_3` or `qwen3_tts`), and run through the function of their task. Each mode takes a `settings` shape and a `context`:

| Mode | Runs | `settings` | `context` | Checks |
|---|---|---|---|---|
| `audio-sound` | `enhance_audio_caption` | Sound axes | `seconds`, `sound_type` | `format`, `length_in_range`, `banned` |
| `audio-style` | `enhance_audio_caption` | Music axes | `lyrics`, `instrumental`, `tempo`, `key` | `format`, `length_in_range`, `banned`, `marks_kept` |
| `audio-lyrics` | `improve_lyrics` | `improve`, `note`, `section`, `action` | `style` | `format`, `tags_kept`, `scope_kept`, `quotes_kept` |
| `audio-script` | `edit_script` | `actions`, `seconds`, `pace` | none | `format`, `words_kept`, `marks_known`, `fit_in_range`, `marks_kept`, `quotes_kept` |
| `audio-fill` | `fill_in` | `fields` | what the user already set | `fields_filled`, `only_empty`, `values_valid`, `fill_tags`, `banned`, `format` |

  A case the task would refuse fails to load. `keep`, `count`, `forbid` and quoted text work as for images.
- **Audio checks.** `format` is the expected shape (plain text, no markdown). `length_in_range` is the word range of the family's shape. `banned` is true when the text avoids the words the family's rules rule out. `marks_kept` is true when every `[mark]` or section tag of the input survives. `tags_kept` is true when the output has the same section tags in the same order. `scope_kept` is true when the task stayed in its scope. `words_kept` is true when Add delivery changed no word. `marks_known` is true when no bracketed word is one the server would refuse. `fit_in_range` is true when a Fit reads within 15% of the target time, and `length_ratio` shows whether a model runs long or short. `fields_filled` is the share of the asked fields the answer holds; `only_empty`, `values_valid` and `fill_tags` read the first answer.
- **`keep`** items match case-insensitively, each word as a stem ("river" finds "riverbank"), with up to two words in between ("green lamp" finds "green desk lamp"); `|` lists alternatives ("old man|elderly man"). **`count`** accepts a number word or digit with up to two words before the noun ("three fluffy cats").
- **Idea cases** (`idea-image`, `idea-video`, all tagged `idea`) test the Idea mode, which writes a prompt from a short idea instead of rewriting one. The idea goes in `prompt`, and `takes` (default 4) is how many prompts each seed writes. A run calls `write_from_idea` once per take, each written on its own: a take's seed comes from the case seed and the take number, and every take is a result line with its `take`.
  - **Videos in parts.** `part_seconds` in an `idea-video` case's context writes a video in parts (`idea-chain`, `idea-chain-long`). The format check then needs one text per part, and the length is measured over the scene and every part's text.
    - **Real part lengths.** `idea-chain` and `idea-chain-long` use made-up lengths. The `real-plan` cases (`idea-chain-h3-3`, `idea-chain-h3-5`, `idea-chain-h3-10` and the `holdout` pair) take theirs from the Auto chain plan of `h3` (MiniMax H3) at size `l` on the reference 10 GB GPU and 32 GB machine from [Backends](backends.md) and Low memory on: part 1 is 7.29 s and the Extends are shorter, from 3.54 to 6.38 s. They run from 3 parts (15 s) to 10 parts (`idea-chain-h3-10`, 60 s, which tests the token budget). The plan comes from `memory_response` in `zvisiongenerator/web/memory_api.py` (the `POST /api/memory` answer), which needs no model. Re-derive the lengths when the memory estimate changes. Use `--skip-tags holdout` while tuning and run the `holdout` cases once to confirm.
    - **Storytelling checks** run on each take of a video in parts (Idea, and Enhance below) and are true when passed, scored over all N parts: `scene_no_events` (the SCENE has no event verb such as "begins" or "gathers"; for a kept scene, the user's), `light_steady` (a time-of-day word in a part is also in the SCENE or the user's text), `part_has_camera` (every written part names its own camera), `parts_no_repeat` (no part from part 2 on shares two or more content words with an earlier part, leaving out the scene's own words). With audio, the quoted lines are scored too: `speech_in_scene` (no quoted line in the SCENE, where it would be spoken in every part), `speech_one_part` (each quoted line sits in exactly one part) and `speech_all_lines` (every quoted line is in some part); all three are empty for a silent case or text without a quote. The word lists are constants in `checks.py`. `part_has_camera` is reported, not gated.
  - **Per take** the usual checks run: usable, first try, format (video), length against the idea's word plan, quotes, `keep` and `forbid`. Every idea take also forbids the meta-references in `IDEA_META_FORBID` ("this time", "unlike the", "previous", "another version"), on top of its own `forbid`.
  - **Per case and seed** two numbers are computed over the word sets of the takes, kept in the last take's checks and not part of the case score: `variety` is 1 minus the mean pairwise Jaccard similarity (higher is more varied), and `near_repeats` is the share of pairs with a similarity of 0.6 or more (lower is better). Failed takes are left out.
  - **Compare** shows both numbers overall and per tag, so a start-image tag (`img2img`, `img2vid`) can be read apart from `txt2img`. The idea cases build on `IDEA_BASE_WORDS` in `prompt_idea.py`; rerun them after changing it.
- **Enhance chain cases** (tags `enhance`, `txt2vid`, `parts`, `real-plan`; mode `video`) rewrite the user's Scene and one box per part through `enhance_parts`, as Enhance does for a job in parts. `part_seconds` in the context sets the parts (the same real `h3` plan lengths as the Idea cases), `prompt` is the Action (part 1) and `next_parts` is a list with one text for each later part, `""` for a box left empty. Each seed is one take. The reading follows from the boxes:

| Reading | Case | Parts (s) | Boxes |
|---|---|---|---|
| Lone Action | `enhance-chain-story-3`, `enhance-chain-story-5` (typed scene, `parts: action`), `enhance-chain-story-holdout` | 3, 5, 7 | Action only |
| Parts | `enhance-chain-filled-3` | 3 | Action, Part 3 |
| Parts | `enhance-chain-filled-5` | 5 | Action, Part 2, Part 4 |
| Parts | `enhance-chain-filled-dialogue` (audio) | 4 | Action, Part 2, Part 4 with a quote |
| Parts | `enhance-chain-filled-no-action` | 3 | Part 2, Part 3 (Action empty) |
| Scene only | `enhance-chain-scene`, `enhance-chain-scene-holdout` | 3, 4 | none, only a scene |

  The Parts cases hold 10 filled boxes per seed. The same checks run as for Idea chains, plus `empty_kept`, which is true when every box the user left empty comes back `""` (only in the Parts reading). It must be 100%: the writer never asks for an empty box, so any miss is a bug and not a rate. The format check expects the PART numbers the reading asks for (only the filled boxes in the Parts reading) and no scene when the typed one is kept; a kept scene is not in the record's `scene`, and the scene checks read the case's own. The length plan counts only the parts the writer writes. A run records the written texts as `parts`, one for each part with `""` for an empty box; Idea chain takes record `parts` too. The `enhance` tag belongs only to these cases, so `--tags enhance` selects them without the Idea chains.
- **Rescore** recomputes the checks of stored runs from their outputs, after a check or a case's expectations change. A video's format result is kept, since the stored text can't show whether the pair needed the fallback.
- **Compare** reports each check overall and per tag, speed, and the ten cases that changed most, side by side with a diff of their system prompts.
- **Sheet** answers what the checks cannot: whether a different rewrite makes a different picture. Given the labels of one or more runs, it renders every image case's rewrites through the image CLI (`--model`, default `zit`; this loads that model, so it needs the hardware) and lays the pictures out in `index.html` in `bench/enhance/runs/<label>/`, one row per case and one column per run after the user's own prompt. One seed, ratio and size apply to every image (`--seed`, `--ratio`, `--size`), so only the prompt differs.

The bench loads one enhancer model (and, for `sheet`, one image model). `tests/prompts/test_enhance_bench.py` covers its checks and plumbing with a fake model.

## Other benches

Two more benches in `bench/` are spikes for one decision each, run by hand and not part of any check:

- `bench/transparent/` measures background-removal methods on rendered cases. Its `render` steps drive the image CLI in the app's environment; its `matte` and `sheet` steps need matting libraries and run in a separate environment, so the app's dependencies stay as they are. Its module docstring lists the commands.
- `bench/video_upscale/` (macOS) renders source clips, upscales them with LTX's stage 2 against a bicubic baseline and records time and peak memory per phase; `sheet` and `review` write a blind comparison page. Its module docstring lists the commands.
