"""Run bench cases through a real enhancer, recording every model call, and write the results as JSON lines."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.audio_writers import WRITER_TASKS, FillResult, render_fill, run_writer
from PIL import Image

from zvisiongenerator.utils.image_notes import NoteSources, describe_sources, load_note_image
from zvisiongenerator.utils.prompt_enhance import EnhanceContext, ImageNotes, enhance_context, enhance_prompt, reference_restorer, resolve_enhance_ceiling, word_count
from zvisiongenerator.utils.prompt_enhance_audio import enhance_audio_caption
from zvisiongenerator.utils.prompt_enhance_caption import enhance_caption
from zvisiongenerator.utils.prompt_enhance_video import enhance_video_prompt
from zvisiongenerator.utils.prompt_idea import write_from_idea
from zvisiongenerator.utils.prompt_parts import enhance_parts

from bench.enhance.cases import IMAGES_DIR, Case, case_seeds
from bench.enhance.checks import GROUP_METRICS, caption_format, failed_checks, group_metrics, length_plan, score_output

if TYPE_CHECKING:
    from zvisiongenerator.core.prompt_enhancer import PromptEnhancer

RESULTS_FILE = "results.jsonl"
META_FILE = "meta.json"
TAKE_SEED_STRIDE = 1000
"""How far apart the seeds of one idea's takes are, so no take's retry seed (its seed plus one) meets another take's seed."""


@dataclass
class RecordingEnhancer:
    """Pass every call through to *inner* and keep its messages, raw output and timings in ``calls``."""

    inner: PromptEnhancer
    calls: list[dict[str, Any]] = field(default_factory=list)
    describes: list[dict[str, Any]] = field(default_factory=list)
    clock: Callable[[], float] = time.perf_counter

    @property
    def repo(self) -> str:
        return self.inner.repo

    @property
    def revision(self) -> str | None:
        return self.inner.revision

    @property
    def sees_images(self) -> bool:
        """Whether *inner* can describe images (False for a text-only adapter)."""
        return self.inner.sees_images

    def describe(self, image: Image.Image, instruction: str, *, max_tokens: int, cancelled: Callable[[], bool] | None = None) -> str:
        """Return *inner*'s description of *image* and record the call in ``describes`` (seconds, pixels, text), also when it fails."""
        start = self.clock()
        text = ""
        try:
            text = self.inner.describe(image, instruction, max_tokens=max_tokens, cancelled=cancelled)
            return text
        finally:
            self.describes.append({"seconds": round(self.clock() - start, 3), "pixels": image.width * image.height, "instruction": instruction, "text": text})

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        max_tokens: int,
        temperature: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Yield *inner*'s text deltas and record the call once the stream ends."""
        start = self.clock()
        first: float | None = None
        raw = ""
        try:
            for delta in self.inner.generate(messages, seed=seed, max_tokens=max_tokens, temperature=temperature, cancelled=cancelled):
                if first is None and delta:
                    first = self.clock() - start
                raw += delta
                yield delta
        finally:
            seconds = self.clock() - start
            self.calls.append(
                {
                    "messages": messages,
                    "seed": seed,
                    "raw": raw,
                    "seconds": round(seconds, 3),
                    "first_text_seconds": None if first is None else round(first, 3),
                    "words": word_count(raw),
                }
            )

    def close(self) -> None:
        self.inner.close()


def case_context(case: Case, notes: ImageNotes | None = None) -> EnhanceContext:
    """Return the rewrite context for *case*, built as production builds it from a job's shape, with *notes* (what the enhancer saw in the images) when given."""
    context = case.context
    base = enhance_context(
        mode=case.media,
        width=context.get("width"),
        height=context.get("height"),
        ratio=context.get("ratio"),
        frames=context.get("frames"),
        fps=context.get("fps"),
        audio=bool(context.get("audio")),
        reference_image=bool(context.get("reference_image")),
        references=int(context.get("references") or 0),
        end_image=bool(context.get("end_image")),
        extends=bool(context.get("extends")),
        previous=context.get("previous"),
        extract_from=context.get("extract_from"),
        prompt_is_original=bool(context.get("prompt_is_original")),
        new_frames=context.get("new_frames"),
    )
    return base if notes is None else replace(base, notes=notes)


def _ceiling(case: Case, config: dict[str, Any]) -> int:
    """Return the word ceiling of an image or video case; an audio case has none (its family's rules set the range)."""
    return 0 if case.is_audio else resolve_enhance_ceiling(config, family=case.family, mode=case.media)


@dataclass(frozen=True)
class CaseNotes:
    """What the enhancer saw in one case's images, and how long each image took.

    Attributes:
        notes: The notes the writers get; ``""`` marks an image that was not described.
        seconds: The describe seconds of each image, keyed ``start``, ``end`` and ``references`` (a list); only the case's own images are present.
        failures: The file names of the images that could not be described.
    """

    notes: ImageNotes
    seconds: dict[str, Any]
    failures: tuple[str, ...] = ()


def describe_case(
    enhancer: RecordingEnhancer,
    case: Case,
    cache: dict[tuple[str, str], dict[str, Any]],
    *,
    images_dir: Path,
    echo: Callable[[str], None] = print,
) -> CaseNotes:
    """Return the notes of *case*'s images, describing each file once per run: *cache* maps (file name, ``frame`` or ``reference``) to its description.

    The first and last frames and the start image are frames and share one instruction; a reference has its own.
    """
    mode = "video" if case.media == "video" else "image"

    def note(name: str, kind: str) -> dict[str, Any]:
        if (name, kind) not in cache:
            before = len(enhancer.describes)
            path = str(images_dir / name)
            sources = NoteSources(start=path) if kind == "frame" else NoteSources(references=(path,))
            outcome = describe_sources(enhancer, sources, mode=mode, read_image=load_note_image)
            calls = enhancer.describes[before:]
            text = outcome.notes.start if kind == "frame" else outcome.notes.references[0]
            seconds = round(sum(call["seconds"] for call in calls), 3)
            cache[(name, kind)] = {"image": name, "kind": kind, "seconds": seconds, "pixels": calls[-1]["pixels"] if calls else None, "text": text, "failed": bool(outcome.failures)}
            echo(f"Described {name} ({kind}) in {seconds:.1f}s{'' if text else ': FAILED'}")
        return cache[(name, kind)]

    images = case.images
    start = note(images.start, "frame") if images.start else None
    end = note(images.end, "frame") if images.end else None
    references = [note(name, "reference") for name in images.references]
    seconds: dict[str, Any] = {}
    if start:
        seconds["start"] = start["seconds"]
    if end:
        seconds["end"] = end["seconds"]
    if references:
        seconds["references"] = [reference["seconds"] for reference in references]
    notes = ImageNotes(start=start["text"] if start else "", end=end["text"] if end else "", references=tuple(reference["text"] for reference in references))
    failures = tuple(item["image"] for item in (start, end, *references) if item and item["failed"])
    return CaseNotes(notes=notes, seconds=seconds, failures=failures)


def describe_cases(
    enhancer: RecordingEnhancer,
    cases: tuple[Case, ...],
    *,
    images_dir: Path,
    echo: Callable[[str], None] = print,
) -> tuple[dict[str, CaseNotes], list[dict[str, Any]]]:
    """Describe the images of every case that has some, each file once, and return the notes by case id and the descriptions made (image, kind, seconds, pixels, text)."""
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    by_case = {case.id: describe_case(enhancer, case, cache, images_dir=images_dir, echo=echo) for case in cases if not case.images.empty}
    described = [{key: item[key] for key in ("image", "kind", "seconds", "pixels", "text")} for item in cache.values()]
    return by_case, described


def notes_record(notes: ImageNotes | None) -> dict[str, Any] | None:
    """Return *notes* as the JSON mapping a result record keeps, or None without notes."""
    return None if notes is None else {"start": notes.start, "end": notes.end, "references": list(notes.references)}


def notes_from_record(record: dict[str, Any]) -> ImageNotes | None:
    """Return the notes a result record kept (``None`` for a record written without notes)."""
    stored = record.get("notes")
    return None if stored is None else ImageNotes(start=stored["start"], end=stored["end"], references=tuple(stored["references"]))


def take_seed(seed: int, take: int) -> int:
    """Return the seed of the 1-based *take* of an idea written with the case seed *seed*."""
    return seed + (take - 1) * TAKE_SEED_STRIDE


def written_text(case: Case, *, scene: str, output: str) -> str:
    """Return the text of one idea take that the variety metrics compare.

    A video whose start image or references fix who and where varies its action only, so only the action counts; any other video counts its scene and action.
    """
    context = case_context(case)
    if case.media == "video" and not (context.reference_image or context.references > 0):
        return f"{scene} {output}".strip()
    return output


def run_case(
    enhancer: RecordingEnhancer,
    case: Case,
    seed: int,
    *,
    config: dict[str, Any],
    options: dict[str, Any],
    take: int | None = None,
    notes: CaseNotes | None = None,
) -> dict[str, Any]:
    """Enhance *case* once with *seed* through the entry point preflight uses, and return its scored result record.

    *notes* are what the enhancer saw in the case's images (None runs the case without notes, as before); the record keeps them and their describe seconds.

    An audio case runs through ``enhance_audio_caption`` with the token budget of its family's caption rules; a lyrics case runs the lyrics task with
    the budget of its length. An idea case writes one prompt from its idea with ``write_from_idea``, seeded for its 1-based *take*, which the record carries;
    a video made in parts (``part_seconds`` in its context, an idea or an Enhance of the user's boxes) also records the written ``parts`` (one action per part, ``""`` for a box an Enhance left
    empty), and its output is each part's text on its own line.
    """
    ceiling = _ceiling(case, config)
    shared = dict(
        seed=seed,
        ceiling=ceiling,
        context=None if case.is_audio else case_context(case, None if notes is None else notes.notes),
        length_cfg=options["length"],
        temperature=options["temperature"],
        max_tokens=options["max_new_tokens"],
    )
    enhancer.calls.clear()
    output, scene, error, format_ok = "", "", None, None
    parts: tuple[str, ...] = ()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if case.is_audio and case.task in WRITER_TASKS:
                result = run_writer(case.task, enhancer, case.prompt, case.settings, context=case.audio_context, family=case.family, seed=seed, temperature=options["temperature"], cancelled=None)
                output = render_fill(result.fields, instrumental=result.instrumental) if isinstance(result, FillResult) else result.prompt
            elif case.is_audio:
                result = enhance_audio_caption(enhancer, case.prompt, case.settings, task=case.task, family=case.family, context=case.audio_context, seed=seed, temperature=options["temperature"])
                output = result.prompt
            elif case.is_idea:
                mode = "video" if case.media == "video" else "image"
                written = write_from_idea(enhancer, case.prompt, case.settings, mode=mode, part_seconds=case.part_seconds, **{**shared, "seed": take_seed(seed, take or 1)})
                parts = (written.prompt, *written.next_parts) if case.part_seconds else ()
                output, scene = "\n".join(parts) if parts else written.prompt, written.scene
                format_ok = bool(scene) if mode == "video" else None
            elif case.part_seconds:
                written = enhance_parts(enhancer, case.scene, case.part_texts, case.settings, part_seconds=case.part_seconds, **shared)
                parts, output, scene = written.actions, "\n".join(written.actions), written.scene
            elif case.mode == "video":
                pair = enhance_video_prompt(enhancer, case.scene, case.prompt, case.settings, **shared)
                output, scene, format_ok = pair.prompt, pair.scene, not pair.format_fallback
            elif case.mode == "caption":
                output = enhance_caption(enhancer, case.prompt, case.settings, **shared).prompt
                format_ok = caption_format(output)
            else:
                output = enhance_prompt(enhancer, case.prompt, case.settings, mode="image", **shared).prompt
        except Exception as exc:  # noqa: BLE001 - a failed rewrite is a result to record, not a crash
            error = str(exc) or type(exc).__name__
    calls = list(enhancer.calls)
    checks, plan_record = _score(
        case,
        output=output,
        scene=scene,
        error=error,
        attempts=len(calls),
        format_ok=format_ok,
        ceiling=ceiling,
        options=options,
        first_raw=calls[0]["raw"] if calls else "",
        parts=parts,
        notes=None if notes is None else notes.notes,
    )
    first = calls[0]["messages"] if calls else []
    idea_fields = {"parts": list(parts)} if case.part_seconds else {}
    if case.is_idea:
        idea_fields = {"take": take, **idea_fields}
        checks = {**checks, **dict.fromkeys(GROUP_METRICS)}
    return {
        "case": case.id,
        "seed": seed,
        **idea_fields,
        "tags": list(case.tags),
        "mode": case.mode,
        "input": {"prompt": case.prompt, "scene": case.scene, "settings": case.raw_settings, "context": case.context, **({"next_parts": list(case.next_parts)} if case.next_parts else {})},
        "notes": notes_record(None if notes is None else notes.notes),
        "describe_seconds": None if notes is None else notes.seconds,
        "output": output,
        "scene": scene,
        "error": error,
        "warnings": [str(warning.message) for warning in caught],
        "system_prompt": next((message["content"] for message in first if message["role"] == "system"), ""),
        "user_message": next((message["content"] for message in first if message["role"] == "user"), ""),
        "plan": plan_record,
        "checks": checks,
        "attempts": [{key: call[key] for key in ("seed", "raw", "seconds", "first_text_seconds", "words")} for call in calls],
    }


def _score(
    case: Case,
    *,
    output: str,
    scene: str,
    error: str | None,
    attempts: int,
    format_ok: bool | None,
    ceiling: int,
    options: dict[str, Any],
    first_raw: str = "",
    parts: tuple[str, ...] = (),
    notes: ImageNotes | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return the checks of one result and the length plan they measured against (None for captions and failures).

    *first_raw* is the model's first raw answer (its reference tokens read as the phrases of the case's mode, as the writers do), which the fill checks, the reference check and the PART format of a video made in parts read to tell what it got right before any retry.
    *parts* are the written parts of a video made in parts, which its storytelling checks read. *notes* are what the enhancer saw in the case's images.
    """
    first_raw = reference_restorer(case.context.get("references", 0), video=case.media == "video")(first_raw)
    if error is not None:
        return failed_checks(case, first_raw), None
    plan, measures = length_plan(case, ceiling=ceiling, length_cfg=options["length"], max_tokens=options["max_new_tokens"])
    checks = score_output(case, output=output, scene=scene, attempts=attempts, format_ok=format_ok, plan=plan, measures=measures, first_raw=first_raw, parts=parts, notes=notes)
    plan_record = None if plan is None else {"measures": measures, "target": plan.target, "lo": plan.lo, "hi": plan.hi, "clamped": plan.clamped}
    return checks, plan_record


def run_idea_case(enhancer: RecordingEnhancer, case: Case, seed: int, *, config: dict[str, Any], options: dict[str, Any], notes: CaseNotes | None = None) -> list[dict[str, Any]]:
    """Write ``case.takes`` prompts from the idea of *case* in order, and return one result record per take.

    Each take is written on its own, with its own seed (``take_seed``). The variety numbers of the group sit in the last take's checks.
    """
    records = [run_case(enhancer, case, seed, config=config, options=options, take=take, notes=notes) for take in range(1, case.takes + 1)]
    set_group_metrics(records, case)
    return records


def set_group_metrics(records: list[dict[str, Any]], case: Case) -> None:
    """Put the variety numbers of one (case, seed) group of take *records* into the last take's checks, and clear them on the others.

    Failed takes are left out; with fewer than two usable takes both numbers are None.
    """
    texts = [written_text(case, scene=record["scene"], output=record["output"]) for record in records if record["error"] is None]
    for record in records:
        record["checks"].update(dict.fromkeys(GROUP_METRICS))
    if records:
        records[-1]["checks"].update(group_metrics(texts))


def rescore_record(record: dict[str, Any], case: Case, *, config: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """Return *record* with its checks recomputed from its stored output and the current *case* expectations; no model runs.

    A video's format (whether the pair parsed without fallback) cannot be told from the stored text, so it is kept.
    """
    format_ok = caption_format(record["output"]) if case.mode == "caption" else record["checks"].get("format")
    ceiling = _ceiling(case, config)
    checks, plan_record = _score(
        case,
        output=record["output"],
        scene=record["scene"],
        error=record["error"],
        attempts=len(record["attempts"]),
        format_ok=format_ok,
        ceiling=ceiling,
        options=options,
        first_raw=record["attempts"][0]["raw"] if record["attempts"] else "",
        parts=tuple(record.get("parts") or ()),
        notes=notes_from_record(record),
    )
    return {**record, "tags": list(case.tags), "checks": checks, "plan": plan_record}


def rescore_run(run_dir: Path, cases: tuple[Case, ...], *, config: dict[str, Any], options: dict[str, Any]) -> int:
    """Recompute the checks of every result in *run_dir* whose case still exists, rewrite ``results.jsonl``, and return how many."""
    path = run_dir / RESULTS_FILE
    by_id = {case.id: case for case in cases}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rescored = [rescore_record(record, by_id[record["case"]], config=config, options=options) if record["case"] in by_id else record for record in records]
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for record in rescored:
        if record["case"] in by_id and by_id[record["case"]].is_idea:
            groups.setdefault((record["case"], record["seed"]), []).append(record)
    for (case_id, _seed), takes in groups.items():
        set_group_metrics(takes, by_id[case_id])
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in rescored), encoding="utf-8")
    return sum(record["case"] in by_id for record in records)


def git_state(cwd: Path | None = None) -> dict[str, Any]:
    """Return the current commit and whether the working tree has changes; empty values outside a git checkout."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=cwd).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=cwd).stdout.strip())
    except OSError, subprocess.CalledProcessError:
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def run_bench(
    cases: tuple[Case, ...],
    *,
    factory: Callable[[str, str | None], PromptEnhancer],
    repo: str,
    revision: str | None,
    model_choice: str,
    config: dict[str, Any],
    options: dict[str, Any],
    seeds: int,
    out_dir: Path,
    echo: Callable[[str], None] = print,
    use_notes: bool = True,
    images_dir: Path = IMAGES_DIR,
) -> Path:
    """Load the enhancer once, run every case with *seeds* seeds, and write ``results.jsonl`` and ``meta.json`` to *out_dir*.

    Results are appended and flushed per case and seed (an idea's takes together), so a stopped run keeps what it finished.

    The images of the vision cases are described once, right after the load, each shrunk to the app's cap (``NOTE_MAX_PIXELS``), and the
    writers get the notes. With *use_notes* False, or an enhancer that can't see images, those cases run with their image flags set
    and no notes (the run says so); ``meta.json`` records whether notes were used and the descriptions made.

    Raises:
        FileExistsError: When *out_dir* already holds results.
    """
    results_path = out_dir / RESULTS_FILE
    if results_path.exists():
        raise FileExistsError(f"{results_path} already exists; pick another label.")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    enhancer = RecordingEnhancer(factory(repo, revision))
    load_seconds = round(time.perf_counter() - start, 3)
    notes_by_case: dict[str, CaseNotes] = {}
    described: list[dict[str, Any]] = []
    if use_notes and any(not case.images.empty for case in cases):
        if enhancer.sees_images:
            notes_by_case, described = describe_cases(enhancer, cases, images_dir=images_dir, echo=echo)
        else:
            echo("The enhancer model can't see images: the vision cases run without notes.")
    meta = {
        "label": out_dir.name,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "model_choice": model_choice,
        "repo": repo,
        "revision": revision,
        "temperature": options["temperature"],
        "max_new_tokens": options["max_new_tokens"],
        "seeds": seeds,
        "cases": len(cases),
        "load_seconds": load_seconds,
        "notes": bool(notes_by_case),
        "describes": described,
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    echo(f"Loaded {repo} in {load_seconds:.1f}s; running {len(cases)} cases x {seeds} seeds.")
    try:
        with results_path.open("a", encoding="utf-8") as handle:
            for index, case in enumerate(cases, start=1):
                for seed in case_seeds(case.id, seeds):
                    notes = notes_by_case.get(case.id)
                    records = (
                        run_idea_case(enhancer, case, seed, config=config, options=options, notes=notes)
                        if case.is_idea
                        else [run_case(enhancer, case, seed, config=config, options=options, notes=notes)]
                    )
                    for record in records:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    for record in records:
                        seconds = sum(attempt["seconds"] for attempt in record["attempts"])
                        status = "FAILED" if record["error"] else "ok"
                        take = f" take {record['take']}" if record.get("take") else ""
                        echo(f"[{index}/{len(cases)}] {case.id} seed {seed}{take}: {status} ({seconds:.1f}s, {len(record['attempts'])} call(s))")
    finally:
        enhancer.close()
    return results_path
