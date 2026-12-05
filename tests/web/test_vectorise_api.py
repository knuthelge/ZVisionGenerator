"""Tests for the Web UI Vectorise action: the request contract, the trace worker and the POST /api/vectorise route."""

from __future__ import annotations

import re
import threading
from concurrent.futures import CancelledError, Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from tests._images import SIDEWAYS_UPRIGHT_SIZE, write_sideways_photo
from tests.web._helpers import make_web_config
from zvisiongenerator.processing.vectorise import VectoriseSettings
from zvisiongenerator.web import server as web_server
from zvisiongenerator.web.trace_worker import TraceSuperseded, TraceWorker, trace_file
from zvisiongenerator.web.upload_folders import UPLOADS_FOLDER
from zvisiongenerator.web.vectorise_api import vectorise_json_request

_ORIGIN = {"Origin": "http://testserver"}
_BODY = {"kind": "illustration", "colours": 16, "detail": 7, "smoothness": 4}


class _InProcessWorker:
    """Stands in for the worker process pool: traces in the calling thread."""

    def run(self, source: Path, settings: VectoriseSettings):
        return trace_file(source, settings)

    def shutdown(self) -> None:
        """Nothing to stop."""


@pytest.fixture
def vectorise_env(monkeypatch, tmp_path):
    web_config = make_web_config()
    root = tmp_path / "out"
    root.mkdir()
    web_config.output_dir = str(root)
    monkeypatch.setattr(web_server, "load_web_config", lambda: web_config)
    monkeypatch.setattr(web_server, "_media_output_root", lambda: root.resolve())
    monkeypatch.setattr(web_server, "trace_worker", _InProcessWorker())
    with TestClient(web_server.app) as client:
        yield SimpleNamespace(client=client, root=root, monkeypatch=monkeypatch)


def _picture(size: tuple[int, int] = (48, 32)) -> Image.Image:
    image = Image.new("RGB", size, (250, 250, 250))
    ImageDraw.Draw(image).rectangle((4, 4, size[0] // 2, size[1] - 5), fill=(200, 20, 30))
    return image


def _save_png(path: Path, image: Image.Image | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (image or _picture()).save(path)
    return path


def _post(env, **body):
    return env.client.post("/api/vectorise", json={"asset_id": "lake.png", **_BODY, **body}, headers=_ORIGIN)


def _listing(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


class TestRequestContract:
    def test_a_full_body_is_parsed(self):
        request = vectorise_json_request({"asset_id": "a/b.png", "kind": "poster", "colours": 64, "detail": 0, "smoothness": 10})

        assert request.asset_id == "a/b.png"
        assert request.settings == VectoriseSettings("poster", 64, 0, 10)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            pytest.param({"asset_id": None}, "'asset_id'", id="no asset id"),
            pytest.param({"asset_id": "  "}, "'asset_id'", id="blank asset id"),
            pytest.param({"kind": None}, "'kind'", id="no kind"),
            pytest.param({"kind": "sketch"}, "'kind'", id="unknown kind"),
            pytest.param({"colours": None}, "'colours'", id="no colours"),
            pytest.param({"colours": 1}, "'colours'", id="colours under"),
            pytest.param({"colours": 65}, "'colours'", id="colours over"),
            pytest.param({"colours": True}, "'colours'", id="colours bool"),
            pytest.param({"colours": "16"}, "'colours'", id="colours text"),
            pytest.param({"detail": -1}, "'detail'", id="detail under"),
            pytest.param({"detail": 1.5}, "'detail'", id="detail float"),
            pytest.param({"smoothness": 11}, "'smoothness'", id="smoothness over"),
            pytest.param({"smoothness": False}, "'smoothness'", id="smoothness bool"),
        ],
    )
    def test_a_bad_field_names_itself(self, change, message):
        body = {"asset_id": "a.png", **_BODY, **change}
        body = {key: value for key, value in body.items() if value is not None}

        with pytest.raises(ValueError, match=message):
            vectorise_json_request(body)

    def test_a_body_that_is_not_an_object_is_refused(self):
        with pytest.raises(ValueError, match="JSON object"):
            vectorise_json_request([])


class TestTraceWorker:
    def test_a_picture_is_traced_in_a_worker_process(self, tmp_path):
        tiny = Image.new("RGB", (8, 6), (250, 250, 250))
        tiny.paste((200, 20, 30), (0, 0, 4, 6))
        source = _save_png(tmp_path / "tiny.png", tiny)
        worker = TraceWorker()
        try:
            result = worker.run(source, VectoriseSettings("illustration", 16, 7, 4))
        finally:
            worker.shutdown()

        assert "<svg" in result.svg
        assert result.shapes == result.svg.count("<path")

    def test_shutting_down_a_worker_that_never_ran_is_harmless(self):
        TraceWorker().shutdown()


class _FakePool:
    """Stands in for the process pool: each submitted trace waits for the test to finish it."""

    def __init__(self, ending: type[BaseException] | None = BrokenProcessPool) -> None:
        self.submitted: list[Future] = []
        self.terminated = False
        self._ending = ending
        self.arrived = threading.Condition()

    def submit(self, fn, source: Path, settings: VectoriseSettings) -> Future:
        future: Future = Future()
        with self.arrived:
            self.submitted.append(future)
            self.arrived.notify_all()
        return future

    def terminate_workers(self) -> None:
        """End the unfinished traces the way a killed worker does: broken, or cancelled when still queued."""
        self.terminated = True
        for future in self.submitted:
            if future.done():
                continue
            if self._ending is CancelledError:
                future.cancel()
            else:
                future.set_exception(BrokenProcessPool("worker killed"))

    def wait_for(self, count: int) -> None:
        with self.arrived:
            assert self.arrived.wait_for(lambda: len(self.submitted) >= count, timeout=5)


class _Call(threading.Thread):
    """One `TraceWorker.run` call on its own thread, like a request in the thread pool."""

    def __init__(self, worker: TraceWorker, source: Path = Path("lake.png")) -> None:
        super().__init__(daemon=True)
        self.outcome: object = None
        self._worker, self._source = worker, source

    def run(self) -> None:
        try:
            self.outcome = self._worker.run(self._source, VectoriseSettings("illustration", 16, 7, 4))
        except BaseException as exc:  # noqa: BLE001 - the test inspects what the call raised
            self.outcome = exc

    def finished(self) -> bool:
        self.join(timeout=5)
        return not self.is_alive()


def _worker_with_pools(monkeypatch, *pools: _FakePool) -> TraceWorker:
    """A worker that starts the given fake pools in turn instead of spawning a process."""
    remaining = list(pools)
    monkeypatch.setattr(TraceWorker, "_new_pool", staticmethod(lambda: remaining.pop(0)))
    return TraceWorker()


class TestNewestTraceWins:
    @pytest.mark.parametrize("ending", [BrokenProcessPool, CancelledError])
    def test_a_running_trace_is_ended_when_a_newer_request_arrives(self, monkeypatch, ending):
        first, second = _FakePool(ending), _FakePool()
        worker = _worker_with_pools(monkeypatch, first, second)
        a, b = _Call(worker), _Call(worker, Path("other.png"))
        a.start()
        first.wait_for(1)
        b.start()
        second.wait_for(1)
        second.submitted[0].set_result("b")

        assert a.finished() and b.finished()
        assert isinstance(a.outcome, TraceSuperseded)
        assert first.terminated
        assert b.outcome == "b"
        assert not second.terminated

    def test_a_worker_that_stops_by_itself_is_a_tracer_failure_and_the_next_request_starts_a_new_one(self, monkeypatch):
        first, second = _FakePool(), _FakePool()
        worker = _worker_with_pools(monkeypatch, first, second)
        a = _Call(worker)
        a.start()
        first.wait_for(1)
        first.submitted[0].set_exception(BrokenProcessPool("crashed"))

        assert a.finished()
        assert isinstance(a.outcome, RuntimeError) and not isinstance(a.outcome, TraceSuperseded)
        assert not first.terminated

        b = _Call(worker)
        b.start()
        second.wait_for(1)
        second.submitted[0].set_result("b")
        assert b.finished()
        assert b.outcome == "b"

    def test_only_the_newest_of_several_quick_requests_is_traced_to_the_end(self, monkeypatch):
        pools = [_FakePool() for _ in range(3)]
        worker = _worker_with_pools(monkeypatch, *pools)
        calls = []
        for pool in pools:
            call = _Call(worker)
            calls.append(call)
            call.start()
            pool.wait_for(1)
        pools[-1].submitted[0].set_result("newest")

        assert all(call.finished() for call in calls)
        assert [type(call.outcome) for call in calls[:-1]] == [TraceSuperseded, TraceSuperseded]
        assert calls[-1].outcome == "newest"

    def test_a_finished_trace_is_not_ended_by_the_next_request(self, monkeypatch):
        pool = _FakePool()
        worker = _worker_with_pools(monkeypatch, pool)
        for expected in ("a", "b"):
            call = _Call(worker)
            call.start()
            pool.wait_for(1 if expected == "a" else 2)
            pool.submitted[-1].set_result(expected)
            assert call.finished()
            assert call.outcome == expected

        assert not pool.terminated


class TestVectoriseRoute:
    def test_the_svg_is_answered_with_its_headers_and_nothing_is_written(self, vectorise_env):
        _save_png(vectorise_env.root / "lake.png")
        before = _listing(vectorise_env.root)

        responses = [_post(vectorise_env) for _ in range(3)]

        response = responses[-1]
        assert [r.status_code for r in responses] == [200, 200, 200]
        assert response.headers["content-type"].startswith("image/svg+xml")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "no-store"
        assert int(response.headers["x-shape-count"]) == response.text.count("<path") > 0
        assert 'viewBox="0 0 48 32"' in response.text
        assert _listing(vectorise_env.root) == before

    def test_a_sideways_photo_is_traced_upright(self, vectorise_env):
        write_sideways_photo(vectorise_env.root / "phone.jpg")

        response = _post(vectorise_env, asset_id="phone.jpg")

        width, height = SIDEWAYS_UPRIGHT_SIZE
        assert response.status_code == 200
        assert f'width="{width}" height="{height}"' in response.text

    def test_a_transparent_picture_is_traced_with_its_own_view_box(self, vectorise_env):
        picture = Image.new("RGBA", (48, 32), (0, 0, 0, 0))
        ImageDraw.Draw(picture).rectangle((10, 8, 30, 24), fill=(20, 120, 60, 255))
        picture.save(vectorise_env.root / "cut.png")

        response = _post(vectorise_env, asset_id="cut.png")

        assert response.status_code == 200
        assert re.search(r'viewBox="1 1 48 32"', response.text)

    def test_a_trace_replaced_by_a_newer_one_is_a_conflict(self, vectorise_env):
        _save_png(vectorise_env.root / "lake.png")
        vectorise_env.monkeypatch.setattr(web_server, "trace_worker", _Failing(TraceSuperseded("A newer trace replaced this one.")))

        response = _post(vectorise_env)

        assert response.status_code == 409
        assert response.json()["detail"] == "A newer trace replaced this one."

    def test_a_tracer_failure_is_a_server_error_naming_the_file(self, vectorise_env):
        _save_png(vectorise_env.root / "lake.png")
        vectorise_env.monkeypatch.setattr(web_server, "trace_worker", _Failing(RuntimeError("the tracer stopped")))

        response = _post(vectorise_env)

        assert response.status_code == 500
        assert response.json()["detail"] == "Could not make an SVG of lake.png: the tracer stopped"

    def test_a_file_that_disappears_before_it_is_read_is_unknown(self, vectorise_env):
        _save_png(vectorise_env.root / "lake.png")
        vectorise_env.monkeypatch.setattr(web_server, "trace_worker", _Failing(FileNotFoundError(2, "gone", "/private/lake.png")))

        response = _post(vectorise_env)

        assert response.status_code == 404
        assert response.json()["detail"] == "Unknown image: lake.png"

    def test_the_picture_is_traced_off_the_event_loop(self, vectorise_env):
        _save_png(vectorise_env.root / "lake.png")
        seen: list[Any] = []
        real = web_server.run_in_threadpool

        async def spy(func, *args, **kwargs):
            seen.append(func)
            return await real(func, *args, **kwargs)

        vectorise_env.monkeypatch.setattr(web_server, "run_in_threadpool", spy)

        assert _post(vectorise_env).status_code == 200
        assert web_server._vectorise_from_body in seen


class _Failing(_InProcessWorker):
    """Stands in for a worker whose trace raises *exc*."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def run(self, source: Path, settings: VectoriseSettings):
        raise self._exc


class TestRefusals:
    @pytest.mark.parametrize(
        ("body", "status", "detail"),
        [
            pytest.param({"asset_id": "../outside.png"}, 422, "The file must be inside the output folder.", id="outside the root"),
            pytest.param({"asset_id": "/etc/passwd"}, 422, "The file must be inside the output folder.", id="absolute"),
            pytest.param({"asset_id": "missing.png"}, 404, "Unknown image: missing.png", id="no such file"),
            pytest.param({"asset_id": "folder"}, 404, "Unknown image: folder", id="a folder"),
            pytest.param({"asset_id": "clip.mp4"}, 404, "Unknown image: clip.mp4", id="not an image"),
            pytest.param({"asset_id": f"{UPLOADS_FOLDER}/up.png"}, 422, "The file must be inside the output folder.", id="an upload"),
            pytest.param({"kind": "sketch"}, 422, "Field 'kind' must be one of illustration, logo, line_art or poster.", id="unknown kind"),
            pytest.param({"colours": 65}, 422, "Field 'colours' must be an integer from 2 to 64.", id="colours out of range"),
            pytest.param({"detail": -1}, 422, "Field 'detail' must be an integer from 0 to 10.", id="detail out of range"),
            pytest.param({"smoothness": 11}, 422, "Field 'smoothness' must be an integer from 0 to 10.", id="smoothness out of range"),
            pytest.param({"asset_id": "broken.png"}, 422, "broken.png can't be vectorised: the file isn't a readable image.", id="unreadable"),
            pytest.param({"asset_id": "deep.png"}, 422, "deep.png can't be vectorised: its pixel format (I;16) isn't supported.", id="more than eight bits"),
        ],
    )
    def test_each_refusal_has_its_status_and_message_and_writes_nothing(self, vectorise_env, body, status, detail):
        _save_png(vectorise_env.root / "lake.png")
        (vectorise_env.root / "folder").mkdir()
        (vectorise_env.root / "clip.mp4").write_bytes(b"\x00" * 16)
        (vectorise_env.root / "broken.png").write_bytes(b"not a picture")
        Image.new("I;16", (8, 6)).save(vectorise_env.root / "deep.png")
        _save_png(vectorise_env.root / UPLOADS_FOLDER / "up.png")
        before = _listing(vectorise_env.root)

        response = _post(vectorise_env, **body)

        assert response.status_code == status
        assert response.json()["detail"] == detail
        assert _listing(vectorise_env.root) == before

    def test_a_body_that_is_not_json_is_refused(self, vectorise_env):
        response = vectorise_env.client.post("/api/vectorise", content=b"nope", headers=_ORIGIN)

        assert response.status_code == 422
        assert response.json()["detail"] == "Request body must be JSON."

    def test_a_json_body_that_is_not_an_object_is_refused(self, vectorise_env):
        response = vectorise_env.client.post("/api/vectorise", json=[1], headers=_ORIGIN)

        assert response.status_code == 422
        assert response.json()["detail"] == "Request body must be a JSON object."


class TestRouteGuards:
    def test_the_route_is_in_the_openapi_contract(self, vectorise_env):
        paths = vectorise_env.client.get("/openapi.json").json()["paths"]

        assert "post" in paths["/api/vectorise"]

    @pytest.mark.parametrize("headers", [{"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}])
    def test_a_cross_site_post_is_refused_and_traces_nothing(self, vectorise_env, headers):
        _save_png(vectorise_env.root / "lake.png")

        response = vectorise_env.client.post("/api/vectorise", json={"asset_id": "lake.png", **_BODY}, headers=headers)

        assert response.status_code == 403
        assert [p.name for p in vectorise_env.root.iterdir()] == ["lake.png"]
