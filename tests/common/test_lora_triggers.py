"""Tests for zvisiongenerator.utils.lora_triggers — the trigger words of the LoRAs a job uses."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from zvisiongenerator.utils import lora_triggers
from zvisiongenerator.utils.lora_triggers import job_triggers, trigger_words


def _lora(path: Path, metadata: dict[str, str] | None = None) -> None:
    """Write a header-only safetensors file with *metadata*."""
    header: dict = {"x.lora_A.weight": {"dtype": "F16", "shape": [4, 8], "data_offsets": [0, 0]}}
    if metadata:
        header["__metadata__"] = metadata
    payload = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(payload)) + payload)


class TestTriggerWords:
    def test_every_non_blank_entry_is_a_word_with_inner_spaces_collapsed(self):
        assert trigger_words(" ohwx ,, red   dress , x") == ("ohwx", "red dress", "x")

    def test_repeats_in_any_case_are_dropped_and_the_first_spelling_stays(self):
        assert trigger_words("Ohwx, ohwx, OHWX, red") == ("Ohwx", "red")

    def test_none_and_blank_give_none(self):
        assert trigger_words(None) == () and trigger_words(" , ") == ()


class TestJobTriggers:
    @staticmethod
    def _lines(monkeypatch, by_name: dict[str, str | None]) -> list[tuple[str, list[str]]]:
        asked: list[tuple[str, list[str]]] = []

        def _triggers(folder, facts):
            asked.append((str(folder), list(facts)))
            return {name: (by_name.get(name), None) for name in facts}

        monkeypatch.setattr(lora_triggers, "installed_rows", lambda names, **_kwargs: {})
        monkeypatch.setattr(lora_triggers, "lora_triggers", _triggers)
        return asked

    def test_every_word_of_each_lora_in_order(self, monkeypatch):
        asked = self._lines(monkeypatch, {"a": "ohwx, red dress", "b": "  t3chnic4lly  "})

        assert job_triggers(["/l/a.safetensors", "/l/b.safetensors"]) == ("ohwx", "red dress", "t3chnic4lly")
        assert asked == [("/l", ["a"]), ("/l", ["b"])]

    def test_a_lora_without_a_trigger_a_repeat_in_any_case_and_a_folder_give_none(self, monkeypatch):
        self._lines(monkeypatch, {"a": None, "b": "OHWX", "c": "ohwx, more", "d": "never"})

        assert job_triggers(["/l/a.safetensors", "/l/b.safetensors", "/l/c.safetensors", "/l/d"]) == ("OHWX", "more")

    def test_no_loras_give_none(self):
        assert job_triggers([]) == ()

    def test_a_file_names_its_trigger_through_the_same_order_of_trust_as_the_menu(self, tmp_path):
        _lora(tmp_path / "style.safetensors", {"ss_tag_frequency": json.dumps({"10_x": {"t3chnic4lly": 30}})})
        _lora(tmp_path / "plain.safetensors")

        assert job_triggers([str(tmp_path / "plain.safetensors"), str(tmp_path / "style.safetensors")]) == ("t3chnic4lly",)
