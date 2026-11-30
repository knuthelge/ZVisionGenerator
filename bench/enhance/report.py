"""Compare two bench runs as a Markdown report: check rates overall and per tag, speed, and the cases that changed most."""

from __future__ import annotations

import difflib
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.enhance.checks import CHECK_NAMES, GROUP_METRICS, REPORT_ONLY_CHECKS, case_score
from bench.enhance.runner import META_FILE, RESULTS_FILE

_TOP_CHANGED = 10


@dataclass(frozen=True)
class Run:
    """One bench run read back from disk."""

    label: str
    meta: dict[str, Any]
    records: tuple[dict[str, Any], ...]


def load_run(run_dir: Path) -> Run:
    """Read a run's ``meta.json`` and ``results.jsonl``.

    Raises:
        FileNotFoundError: When *run_dir* has no results.
    """
    results = run_dir / RESULTS_FILE
    if not results.exists():
        raise FileNotFoundError(f"No {RESULTS_FILE} in {run_dir}.")
    meta_path = run_dir / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    records = tuple(json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line.strip())
    return Run(label=run_dir.name, meta=meta, records=records)


def check_rates(records: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, tuple[float | None, int]]:
    """Return each check's mean over the records where it applies, with how many records that was; the report-only checks are included."""
    rates: dict[str, tuple[float | None, int]] = {}
    for name in (*CHECK_NAMES, *REPORT_ONLY_CHECKS):
        values = [float(record["checks"][name]) for record in records if record["checks"].get(name) is not None]
        rates[name] = (sum(values) / len(values) if values else None, len(values))
    return rates


def mean_score(records: list[dict[str, Any]]) -> float | None:
    """Return the mean ``case_score`` of *records*, or None when there are none."""
    return statistics.fmean(case_score(record["checks"]) for record in records) if records else None


def rewrite_seconds(record: dict[str, Any]) -> float:
    """Return the model time of one record: all its calls, retries included."""
    return sum(attempt["seconds"] for attempt in record["attempts"])


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def _delta(base: float | None, new: float | None) -> str:
    if base is None or new is None:
        return "–"
    points = (new - base) * 100
    return f"{points:+.0f}"


def _median(values: list[float]) -> str:
    return f"{statistics.median(values):.1f}s" if values else "–"


def _fence(text: str) -> str:
    return "```text\n" + (text.strip() or "(empty)") + "\n```"


def _by_tag(records: tuple[dict[str, Any], ...]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for tag in record["tags"]:
            groups[tag].append(record)
    return groups


def _by_case(records: tuple[dict[str, Any], ...]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["case"]].append(record)
    return groups


def _header(base: Run, new: Run) -> list[str]:
    lines = [f"# Enhancer bench: {base.label} → {new.label}", "", "| | " + base.label + " | " + new.label + " |", "|---|---|---|"]
    for key in ("repo", "revision", "commit", "dirty", "platform", "temperature", "seeds", "cases", "load_seconds"):
        lines.append(f"| {key} | {base.meta.get(key, '–')} | {new.meta.get(key, '–')} |")
    return lines


def _checks_table(base: Run, new: Run) -> list[str]:
    base_rates, new_rates = check_rates(base.records), check_rates(new.records)
    lines = ["", "## Checks", "", f"| Check | {base.label} | {new.label} | Δ points | n |", "|---|---|---|---|---|"]
    for name in (*CHECK_NAMES, *REPORT_ONLY_CHECKS):
        (b, bn), (n, nn) = base_rates[name], new_rates[name]
        label = f"{name} (report only, lower is better)" if name in REPORT_ONLY_CHECKS else name
        lines.append(f"| {label} | {_pct(b)} | {_pct(n)} | {_delta(b, n)} | {bn}/{nn} |")
    lines.append(f"| **score** | {_pct(mean_score(list(base.records)))} | {_pct(mean_score(list(new.records)))} | {_delta(mean_score(list(base.records)), mean_score(list(new.records)))} | |")
    base_ratio = [record["checks"]["length_ratio"] for record in base.records if record["checks"].get("length_ratio") is not None]
    new_ratio = [record["checks"]["length_ratio"] for record in new.records if record["checks"].get("length_ratio") is not None]
    if base_ratio or new_ratio:
        median = lambda values: f"{statistics.median(values):.2f}" if values else "–"  # noqa: E731
        lines.append(f"| median length ratio | {median(base_ratio)} | {median(new_ratio)} | | |")
    return lines


def group_means(records: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, tuple[float | None, int]]:
    """Return each ``GROUP_METRICS`` number's mean over the (case, seed) groups of idea takes in *records*, with how many groups that was."""
    means: dict[str, tuple[float | None, int]] = {}
    for name in GROUP_METRICS:
        values = [float(record["checks"][name]) for record in records if record["checks"].get(name) is not None]
        means[name] = (statistics.fmean(values) if values else None, len(values))
    return means


def _variety_table(base: Run, new: Run) -> list[str]:
    """Return the variety section: both metrics, overall and per tag, over the groups of idea takes; nothing when neither run has any."""
    base_tags, new_tags = _by_tag(base.records), _by_tag(new.records)
    rows = [("all", group_means(base.records), group_means(new.records))]
    rows += [(tag, group_means(base_tags.get(tag, [])), group_means(new_tags.get(tag, []))) for tag in sorted(set(base_tags) | set(new_tags))]
    rows = [row for row in rows if any(count for _mean, count in (*row[1].values(), *row[2].values()))]
    if not rows:
        return []
    lines = [
        "",
        "## Variety of idea takes",
        "",
        "Per (case, seed): variety is 1 minus the mean word-set overlap of its takes (higher is more varied); near repeats is the share of pairs overlapping 60% or more (lower is better).",
        "",
        f"| Tag | variety {base.label} | variety {new.label} | Δ points | near repeats {base.label} | near repeats {new.label} | Δ points | groups |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag, b, n in rows:
        (bv, bc), (nv, nc) = b["variety"], n["variety"]
        (br, _), (nr, _) = b["near_repeats"], n["near_repeats"]
        lines.append(f"| {tag} | {_pct(bv)} | {_pct(nv)} | {_delta(bv, nv)} | {_pct(br)} | {_pct(nr)} | {_delta(br, nr)} | {bc}/{nc} |")
    return lines


def _length_groups(records: tuple[dict[str, Any], ...]) -> dict[str, list[dict[str, Any]]]:
    """Group the records that have a length plan by Length choice and what the plan measures, e.g. ``same / prompt``."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["checks"].get("length_ratio") is not None and record.get("plan"):
            groups[f"{record['input']['settings'].get('length', 'same')} / {record['plan']['measures']}"].append(record)
    return groups


def _length_table(base: Run, new: Run) -> list[str]:
    base_groups, new_groups = _length_groups(base.records), _length_groups(new.records)
    lines = [
        "",
        "## Length by choice",
        "",
        f"| Length / measures | n | {base.label} in range | {new.label} in range | {base.label} median ratio | {new.label} median ratio |",
        "|---|---|---|---|---|---|",
    ]
    for key in sorted(set(base_groups) | set(new_groups)):
        b, n = base_groups.get(key, []), new_groups.get(key, [])
        in_range = lambda group: _pct(statistics.fmean(bool(r["checks"]["length_in_range"]) for r in group)) if group else "–"  # noqa: E731
        ratio = lambda group: f"{statistics.median(r['checks']['length_ratio'] for r in group):.2f}" if group else "–"  # noqa: E731
        lines.append(f"| {key} | {len(b)}/{len(n)} | {in_range(b)} | {in_range(n)} | {ratio(b)} | {ratio(n)} |")
    return lines


def _tags_table(base: Run, new: Run) -> list[str]:
    base_tags, new_tags = _by_tag(base.records), _by_tag(new.records)
    lines = ["", "## Score per tag", "", f"| Tag | {base.label} | {new.label} | Δ points |", "|---|---|---|---|"]
    for tag in sorted(set(base_tags) | set(new_tags)):
        b, n = mean_score(base_tags.get(tag, [])), mean_score(new_tags.get(tag, []))
        lines.append(f"| {tag} | {_pct(b)} | {_pct(n)} | {_delta(b, n)} |")
    return lines


def _speed_table(base: Run, new: Run) -> list[str]:
    lines = ["", "## Speed", "", f"| | {base.label} | {new.label} |", "|---|---|---|"]
    lines.append(f"| median seconds per rewrite | {_median([rewrite_seconds(r) for r in base.records])} | {_median([rewrite_seconds(r) for r in new.records])} |")
    first = lambda run: [a["first_text_seconds"] for r in run.records for a in r["attempts"][:1] if a["first_text_seconds"] is not None]  # noqa: E731
    lines.append(f"| median time to first text | {_median(first(base))} | {_median(first(new))} |")
    describe = lambda run: [float(image["seconds"]) for image in run.meta.get("describes", [])]  # noqa: E731
    if describe(base) or describe(new):
        lines.append(f"| median seconds to describe an image | {_median(describe(base))} | {_median(describe(new))} |")
        longest = lambda run: f"{max(describe(run)):.1f}s" if describe(run) else "–"  # noqa: E731
        lines.append(f"| longest describe | {longest(base)} | {longest(new)} |")
    return lines


def _record_block(label: str, record: dict[str, Any]) -> list[str]:
    checks = record["checks"]
    failed = [name for name in CHECK_NAMES if checks.get(name) is False or (name == "keep" and checks.get(name) not in (None, 1.0))]
    take = f", take {record['take']}" if record.get("take") else ""
    lines = [f"**{label}** (seed {record['seed']}{take}, score {_pct(case_score(checks))}{', failed: ' + ', '.join(failed) if failed else ''})", ""]
    if record["error"]:
        lines.append(f"Error: {record['error']}")
    if record["scene"]:
        lines += ["Scene:", _fence(record["scene"])]
    lines.append(_fence(record["output"]))
    if record["warnings"]:
        lines.append("Warnings: " + "; ".join(record["warnings"]))
    return lines


def _changed_cases(base: Run, new: Run) -> list[str]:
    base_cases, new_cases = _by_case(base.records), _by_case(new.records)
    shared = sorted(set(base_cases) & set(new_cases))
    deltas = [(abs((mean_score(new_cases[case]) or 0) - (mean_score(base_cases[case]) or 0)), case) for case in shared]
    deltas.sort(key=lambda item: (-item[0], item[1]))
    lines = ["", f"## Cases that changed most (top {_TOP_CHANGED})"]
    for delta, case in deltas[:_TOP_CHANGED]:
        b_record, n_record = base_cases[case][0], new_cases[case][0]
        lines += ["", f"### {case} ({_pct(mean_score(base_cases[case]))} → {_pct(mean_score(new_cases[case]))})", ""]
        lines += ["Input:", _fence((b_record["input"]["scene"] + "\n" if b_record["input"]["scene"] else "") + b_record["input"]["prompt"]), ""]
        lines += _record_block(base.label, b_record) + [""] + _record_block(new.label, n_record)
        if b_record["system_prompt"] != n_record["system_prompt"]:
            diff = difflib.unified_diff(b_record["system_prompt"].splitlines(), n_record["system_prompt"].splitlines(), base.label, new.label, lineterm="")
            lines += ["", "System prompt diff:", "```diff", *diff, "```"]
    return lines


def compare_runs(base: Run, new: Run) -> str:
    """Return the Markdown report comparing *base* with *new*."""
    lines = _header(base, new) + _checks_table(base, new) + _variety_table(base, new) + _length_table(base, new) + _tags_table(base, new) + _speed_table(base, new) + _changed_cases(base, new)
    return "\n".join(lines) + "\n"
