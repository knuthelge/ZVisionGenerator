"""Tests for the LoRA sources store and the trigger order of trust."""

from __future__ import annotations

import dataclasses
from contextlib import closing

import pytest

from tests._factories import safetensors_bytes
from zvisiongenerator.utils import app_db, lora_index
from zvisiongenerator.utils.curated_loras import load_curated_loras
from zvisiongenerator.utils.lora_family import LORA_FAMILY_VERSION
from zvisiongenerator.utils.lora_sources import LoraSourceRow, LoraSources, LoraSourcesError
from zvisiongenerator.utils.lora_triggers import resolve_trigger


@pytest.fixture
def sources() -> LoraSources:
    return LoraSources(app_db.app_db_path)


def _row(name: str = "style", size: int = 10, **fields) -> LoraSourceRow:
    return LoraSourceRow(name=name, size_bytes=size, repo="o/r", revision="a" * 40, file="f.safetensors", sha256="b" * 64, curated_id=None, **fields)


class TestStore:
    def test_a_recorded_row_reads_back_by_name(self, sources):
        sources.record(_row(auto_trigger="t3chnic4lly", trigger_source="card"))

        found = sources.rows(["style", "missing"])

        assert list(found) == ["style"]
        assert (found["style"].repo, found["style"].file, found["style"].sha256, found["style"].auto_trigger, found["style"].trigger_source) == (
            "o/r",
            "f.safetensors",
            "b" * 64,
            "t3chnic4lly",
            "card",
        )
        assert found["style"].downloaded_at > 0

    def test_recording_a_name_again_keeps_the_trigger_the_user_typed(self, sources):
        sources.record(_row())
        sources.set_user_trigger("style", 10, "mine")

        sources.record(_row(size=20, auto_trigger="card trigger", trigger_source="card"))

        row = sources.rows(["style"])["style"]
        assert (row.size_bytes, row.auto_trigger, row.user_trigger) == (20, "card trigger", "mine")

    def test_a_typed_trigger_for_a_file_with_no_source_makes_a_row_that_holds_only_it(self, sources):
        sources.set_user_trigger("hand_copied", 7, "ohwx")

        row = sources.rows(["hand_copied"])["hand_copied"]
        assert (row.repo, row.user_trigger, row.size_bytes) == (None, "ohwx", 7)

    def test_clearing_the_typed_trigger_removes_a_row_that_held_nothing_else_and_keeps_a_source_row(self, sources):
        sources.set_user_trigger("hand_copied", 7, "ohwx")
        sources.record(_row())
        sources.set_user_trigger("style", 10, "mine")

        sources.set_user_trigger("hand_copied", 7, None)
        sources.set_user_trigger("style", 10, None)

        assert set(sources.rows(["hand_copied", "style"])) == {"style"}
        assert sources.rows(["style"])["style"].user_trigger is None

    def test_a_hugging_face_download_keeps_its_facts_and_preview_image_until_forgotten(self, sources):
        sources.record(_row(author="owner", downloads=1234, licence="mit"), ("image/webp", b"IMG"))

        row = sources.rows(["style"])["style"]
        assert (row.author, row.downloads, row.licence, row.has_image) == ("owner", 1234, "mit", True)
        assert sources.image("style") == ("image/webp", b"IMG")

        sources.forget("style")
        assert sources.image("style") is None

    def test_recording_again_without_an_image_drops_the_old_one(self, sources):
        sources.record(_row(), ("image/webp", b"IMG"))

        sources.record(_row())

        assert (sources.rows(["style"])["style"].has_image, sources.image("style")) == (False, None)

    def test_an_image_added_later_is_kept_only_for_the_file_it_was_fetched_for(self, sources):
        sources.record(_row())
        size = sources.rows(["style"])["style"].size_bytes

        assert sources.set_image("style", size + 1, ("image/webp", b"OLD")) is False
        assert sources.set_image("gone", size, ("image/webp", b"OLD")) is False
        assert sources.image("style") is None
        assert sources.set_image("style", size, ("image/webp", b"IMG")) is True

        assert (sources.rows(["style"])["style"].has_image, sources.image("style")) == (True, ("image/webp", b"IMG"))

    def test_a_database_written_by_a_newer_ziv_is_left_alone_and_reported(self, sources):
        with closing(app_db.connect()) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_versions (component TEXT PRIMARY KEY, version INTEGER NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO schema_versions VALUES ('lora_sources', 99)")

        with pytest.raises(LoraSourcesError, match="newer"):
            sources.rows(["style"])

    def test_a_family_rules_version_bump_leaves_the_sources_intact(self, sources, tmp_path, monkeypatch):
        sources.record(_row(auto_trigger="keep me", trigger_source="card"))
        loras = tmp_path / "loras"
        loras.mkdir()
        (loras / "style.safetensors").write_bytes(safetensors_bytes(metadata={"ss_base_model_version": "zimage"}))
        assert lora_index.lookup(loras, ["style"])["style"].family == "zimage"
        bumped = LORA_FAMILY_VERSION + 1
        monkeypatch.setattr(lora_index, "LORA_FAMILY_VERSION", bumped)
        monkeypatch.setattr(lora_index, "_TABLE", f"{lora_index._TABLE_PREFIX}{bumped}")
        monkeypatch.setattr(lora_index, "_COMPONENT", app_db.Component("loras", bumped, lora_index._migrate))

        assert lora_index.lookup(loras, ["style"])["style"].family == "zimage"

        row = sources.rows(["style"])["style"]
        assert (row.repo, row.auto_trigger) == ("o/r", "keep me")
        with closing(app_db.connect()) as conn:
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert f"loras_entries_v{bumped}" in tables
        assert f"loras_entries_v{LORA_FAMILY_VERSION}" not in tables
        assert "lora_sources_v1" in tables


def _curated(**fields):
    base = dataclasses.replace(load_curated_loras()[0], name="curated_one", id="curated-one", size_bytes=10, trigger="curated trigger")
    return dataclasses.replace(base, **fields)


class TestTriggerOrderOfTrust:
    ROW = LoraSourceRow(name="x", size_bytes=1, repo="o/r", auto_trigger="card trigger", trigger_source="card", user_trigger="typed")

    def test_what_the_user_typed_comes_first(self):
        assert resolve_trigger(curated=_curated(), row=self.ROW, header="header caption") == ("typed", "user")
        assert resolve_trigger(curated=None, row=self.ROW, header=None) == ("typed", "user")

    def test_then_the_curated_entrys_trigger(self):
        row = dataclasses.replace(self.ROW, user_trigger=None)

        assert resolve_trigger(curated=_curated(), row=row, header="header caption") == ("curated trigger", "curated")

    def test_then_the_model_cards_instance_prompt(self):
        row = dataclasses.replace(self.ROW, user_trigger=None)

        assert resolve_trigger(curated=None, row=row, header="header caption") == ("card trigger", "card")
        assert resolve_trigger(curated=_curated(trigger=None), row=row, header="header caption") == ("card trigger", "card")

    def test_then_a_header_caption(self):
        row = dataclasses.replace(self.ROW, auto_trigger=None, trigger_source=None, user_trigger=None)

        assert resolve_trigger(curated=None, row=row, header="header caption") == ("header caption", "header")

    def test_otherwise_there_is_none(self):
        assert resolve_trigger(curated=None, row=None, header=None) == (None, None)
