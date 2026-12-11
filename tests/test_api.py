"""Jobs get an id and a history; preflight can refuse to start them."""

import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient

from navbe import health, jobs, paths, serve


def _client() -> TestClient:
    app = FastAPI()
    serve._routes(app)
    return TestClient(app)


def test_every_panel_route_is_registered() -> None:
    routes = set(_client().get("/openapi.json").json()["paths"])
    assert {"/jobs", "/jobs/history", "/monitor/start", "/status", "/profile", "/synth/summary",
            "/jobs/policy/train", "/calib/event", "/health/preflight"} <= routes


def test_job_runs_once_and_lands_in_history() -> None:
    release = threading.Event()
    job = jobs.start("slow", lambda _stop: release.wait(5))
    client = _client()
    assert client.get("/jobs").json()["id"] == job["id"]
    assert client.post("/jobs/vision").status_code == 409
    release.set()
    jobs.wait(5)

    jobs.start("broken", lambda _stop: 1 / 0)
    jobs.wait(5)

    broken, slow = client.get("/jobs/history").json()
    assert (slow["name"], slow["status"], slow["id"]) == ("slow", "ok", job["id"])
    assert broken["status"] == "failed" and "division" in broken["error"]
    assert client.get("/jobs").json()["status"] == "idle"


def test_failed_preflight_refuses_to_start(monkeypatch) -> None:
    monkeypatch.setitem(health.CHECKS, "follower", lambda: (False, "no está el puerto COM4"))
    monkeypatch.setitem(health.CHECKS, "camera", lambda: (True, "ok"))
    response = _client().post("/jobs/hover")
    assert response.status_code == 412
    assert "COM4" in response.json()["detail"]
    assert jobs.current()["status"] == "idle"


def test_spec_and_pipeline_come_from_the_backend() -> None:
    client = _client()
    assert {"id": "so101", "name": "SO-101"} in client.get("/robots").json()
    spec = client.get("/robots/so101/spec").json()
    assert list(spec["joint_help"]) == spec["joints"]
    assert client.get("/robots/nope/spec").status_code == 404

    pipeline = client.get("/robots/so101/pipeline").json()
    assert [s["id"] for s in pipeline["steps"]] == ["align", "data", "train", "evaluate", "arena", "retrain"]
    assert pipeline["episodes"] == {"usable": 0, "real": 0}  # empty tmp data folder
    assert not any(s["done"] for s in pipeline["steps"])


def test_experiments_lists_only_runs_with_results() -> None:
    for name, body in (("a", '{"id": "a", "evaluation": {}}'), ("b", '{"id": "b"}')):
        (paths.RUNS / name).mkdir(parents=True)
        (paths.RUNS / name / "manifest.json").write_text(body)
    assert [r["id"] for r in _client().get("/experiments").json()] == ["a"]
