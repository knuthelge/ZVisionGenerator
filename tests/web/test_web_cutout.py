"""Tests for the Web UI's Remove background on a gallery image: the request body, the job context and the routes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests._images import write_cutout
from zvisiongenerator.downloads import DownloadFlights, DownloadTarget, SpaceNeed, TargetCheck
from zvisiongenerator import cutout_runner
from zvisiongenerator.cutout_runner import CutoutCheck
from zvisiongenerator.utils.provenance import embed_png_config
from zvisiongenerator.web import cutout_api
from zvisiongenerator.web import job_downloads as job_downloads_module
from zvisiongenerator.web import model_download_plan as plan_module
from zvisiongenerator.web import server as web_server
from zvisiongenerator.web.job_contract import CUTOUT_SUPPORTED_CONTROLS
from zvisiongenerator.web.web_runner import JobConflictError

_GIB = 1024**3
_MATTE = DownloadTarget("owner/matte", allow_patterns=("*.safetensors",))

# ── The request body and the job context ────────────────────────────────────


def test_a_body_with_an_asset_id_is_accepted():
    assert cutout_api.cutout_json_request({"asset_id": "set/a.png"}) == "set/a.png"


@pytest.mark.parametrize("body", [None, [], "x", {}, {"asset_id": ""}, {"asset_id": "  "}, {"asset_id": 3}])
def test_a_bad_body_is_refused(body):
    with pytest.raises(ValueError):
        cutout_api.cutout_json_request(body)


def test_the_context_describes_the_job_and_saves_into_the_source_project(tmp_path):
    check = CutoutCheck(path=tmp_path / "Reel" / "a.png", width=832, height=1216, prompt="a red lake")
    web_config = SimpleNamespace(output_dir=str(tmp_path))

    context = cutout_api.cutout_job_context(check, web_config)

    assert (context["workflow"], context["job_type"], context["prompt"], context["model"], context["model_label"]) == ("cutout", "Remove background", "a red lake", "", "")
    assert (context["runs"], context["meta"], context["width"], context["height"], context["notices"], context["settings"]) == (1, "", 832, 1216, [], {})
    assert context["output_dir"] == str(tmp_path)
    assert context["save_project"] == "Reel"
    assert context["inputs"] == [{"role": "source", "name": "a.png", "kind": "image"}]
    assert context["created_at"]


def test_a_source_without_a_prompt_gives_an_empty_prompt(tmp_path):
    check = CutoutCheck(path=tmp_path / "a.png", width=4, height=4, prompt=None)

    assert cutout_api.cutout_job_context(check, SimpleNamespace(output_dir=str(tmp_path)))["prompt"] == ""


# ── The routes ──────────────────────────────────────────────────────────────


@pytest.fixture
def cutout_client(monkeypatch, tmp_path):
    submitted: list[dict] = []
    state = SimpleNamespace(present=set(), flights=DownloadFlights())
    web_config = SimpleNamespace(output_dir=str(tmp_path))
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)
    monkeypatch.setattr(web_server, "_media_output_root", lambda: tmp_path.resolve())
    # The matte plan is not stubbed by conftest; the routes only read the bundled targets.
    monkeypatch.setattr(job_downloads_module, "matte_plan", lambda: (_MATTE,))
    monkeypatch.setattr(web_server.download_flights, "active", state.flights.active)
    monkeypatch.setattr(web_server.web_runner, "committed_targets", lambda: ())
    monkeypatch.setattr(web_server.download_lane, "committed_targets", lambda: ())
    real_summary = plan_module.parts_summary
    monkeypatch.setattr(
        web_server,
        "parts_summary",
        lambda parts, **kwargs: real_summary(
            parts,
            **kwargs,
            check=lambda target: TargetCheck(missing_files=3, missing_bytes=2 * _GIB),
            present=lambda target: target.repo_id in state.present,
            space=lambda items, *, cache_dir: SpaceNeed(path=cache_dir, needed_bytes=sum(c.missing_bytes for _, c in items), free_bytes=100 * _GIB),
            cache_dir=lambda: tmp_path,
        ),
    )

    def _submit(**kwargs):
        submitted.append(kwargs)
        return "job-cut"

    monkeypatch.setattr(web_server.web_runner, "submit_cutout_job", _submit)
    # A route checks the header only; reading the pixels is the job's work.
    monkeypatch.setattr(cutout_runner, "read_cutout_source", lambda *_a, **_kw: pytest.fail("a route must not decode the image"))
    with TestClient(web_server.app) as client:
        yield SimpleNamespace(client=client, root=tmp_path, submitted=submitted, state=state, monkeypatch=monkeypatch, web_config=web_config)


def _png(path: Path, *, size=(8, 6), prompt: str | None = "a red lake") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    if prompt is not None:
        info.add_text("Description", prompt)
    embed_png_config(info, {"model": "m"})
    Image.new("RGB", size, (200, 30, 30)).save(path, pnginfo=info)
    return path


def _submit(client, asset_id="set/a.png"):
    return client.client.post("/api/cutout", json={"asset_id": asset_id})


def _plan(client, asset_id="set/a.png"):
    return client.client.post("/api/cutout/plan", json={"asset_id": asset_id})


def test_the_route_queues_the_job_and_answers_with_it(cutout_client):
    source = _png(cutout_client.root / "set" / "a.png")

    response = _submit(cutout_client)

    assert response.status_code == 200
    payload = response.json()
    assert (payload["job_id"], payload["workflow"], payload["job_type"], payload["runs"]) == ("job-cut", "cutout", "Remove background", 1)
    assert payload["supported_controls"] == list(CUTOUT_SUPPORTED_CONTROLS) == ["quit"]
    assert payload["events_url"] == "/jobs/job-cut/events"
    submitted = cutout_client.submitted[0]
    assert submitted["source"] == source.resolve()
    assert submitted["planned_targets"] == (_MATTE,)
    assert callable(submitted["admission_check"])
    context = submitted["context"]
    assert (context["workflow"], context["prompt"], context["width"], context["height"], context["save_project"]) == ("cutout", "a red lake", 8, 6, "set")
    assert context["inputs"] == [{"role": "source", "name": "a.png", "kind": "image"}]


def test_the_plan_lists_the_matte_part_when_it_is_missing(cutout_client):
    _png(cutout_client.root / "set" / "a.png")

    response = _plan(cutout_client)

    assert response.status_code == 200
    plan = response.json()
    assert [(part["model"], part["bytes"]) for part in plan["parts"]] == [("matte", 2 * _GIB)]
    assert cutout_client.submitted == []


def test_the_plan_lists_nothing_when_the_models_are_present(cutout_client):
    _png(cutout_client.root / "set" / "a.png")
    cutout_client.state.present = {"owner/matte"}

    assert _plan(cutout_client).json()["parts"] == []


@pytest.mark.parametrize("route", ["/api/cutout", "/api/cutout/plan"])
class TestRefusals:
    def test_a_non_json_body_is_422(self, cutout_client, route):
        response = cutout_client.client.post(route, content=b"nope", headers={"content-type": "application/json"})

        assert (response.status_code, response.json()["detail"]) == (422, "Request body must be JSON.")

    @pytest.mark.parametrize("body", [[], {}, {"asset_id": ""}, {"asset_id": 5}])
    def test_a_bad_body_is_422(self, cutout_client, route, body):
        assert cutout_client.client.post(route, json=body).status_code == 422

    def test_a_file_outside_the_output_folder_is_422(self, cutout_client, route):
        response = cutout_client.client.post(route, json={"asset_id": "../outside.png"})

        assert (response.status_code, response.json()["detail"]) == (422, "The file must be inside the output folder.")

    def test_a_missing_file_is_404(self, cutout_client, route):
        response = cutout_client.client.post(route, json={"asset_id": "set/gone.png"})

        assert (response.status_code, response.json()["detail"]) == (404, "Unknown image: set/gone.png")

    @pytest.mark.parametrize("name", ["clip.mp4", "song.wav", "notes.txt"])
    def test_a_video_or_other_file_is_404(self, cutout_client, route, name):
        (cutout_client.root / name).write_bytes(b"\x00")

        response = cutout_client.client.post(route, json={"asset_id": name})

        assert (response.status_code, response.json()["detail"]) == (404, f"Unknown image: {name}")

    def test_a_cutout_is_422_with_the_exact_message(self, cutout_client, route):
        write_cutout(cutout_client.root / "cut.png")

        response = cutout_client.client.post(route, json={"asset_id": "cut.png"})

        assert (response.status_code, response.json()["detail"]) == (422, "cut.png already has a transparent background.")

    def test_an_unreadable_image_is_422(self, cutout_client, route):
        (cutout_client.root / "bad.png").write_bytes(b"not an image")

        response = cutout_client.client.post(route, json={"asset_id": "bad.png"})

        assert (response.status_code, response.json()["detail"]) == (422, "bad.png can't have its background removed: the file isn't a readable image.")


def test_a_file_deleted_between_the_checks_is_404(cutout_client):
    _png(cutout_client.root / "set" / "a.png")
    cutout_client.monkeypatch.setattr(web_server, "check_cutout_source", lambda path: (_ for _ in ()).throw(FileNotFoundError(str(path))))

    assert _submit(cutout_client).status_code == 404


def test_a_busy_queue_passes_its_409_through(cutout_client):
    _png(cutout_client.root / "set" / "a.png")

    def busy(**_kw):
        raise JobConflictError("Another job is running.")

    cutout_client.monkeypatch.setattr(web_server.web_runner, "submit_cutout_job", busy)

    response = _submit(cutout_client)

    assert (response.status_code, response.json()["detail"]) == (409, "Another job is running.")
