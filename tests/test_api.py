import json

import pytest
from fastapi.testclient import TestClient

import api.main as main
from api.main import MAX_SPEED, apply_settings, app

client = TestClient(app)


def receive_until(websocket, message_type: str, limit: int = 200) -> dict:
    for _ in range(limit):
        message = websocket.receive_json()
        if message["type"] == message_type:
            return message
    raise AssertionError(f"no {message_type!r} message within {limit} messages")


def test_health_reports_policy_state():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "policy_loaded": "rl" in main.controllers}


def test_controllers_lists_baselines_and_a_valid_default():
    data = client.get("/api/controllers").json()
    assert {"fixed_time", "actuated", "max_pressure"} <= set(data["controllers"])
    assert data["default"] in data["controllers"]


def test_benchmark_missing_returns_404(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "BENCHMARK_PATH", tmp_path / "absent.json")
    assert client.get("/api/benchmark").status_code == 404


def test_benchmark_serves_saved_results(tmp_path, monkeypatch):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps({"seeds": [1], "controllers": {}}))
    monkeypatch.setattr(main, "BENCHMARK_PATH", path)
    assert client.get("/api/benchmark").json() == {"seeds": [1], "controllers": {}}


def test_index_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_simulation_streams_layout_then_frames():
    with client.websocket_connect(f"/ws/simulation?controller=actuated&seed=3&speed={MAX_SPEED}") as websocket:
        layout = websocket.receive_json()
        assert layout["type"] == "layout"
        assert (layout["controller"], layout["seed"]) == ("actuated", 3)
        assert len(layout["intersections"]) == layout["size"] ** 2

        frames = [receive_until(websocket, "frame") for _ in range(20)]
        times = [frame["time"] for frame in frames]
        assert times == sorted(times) and times[0] > 0
        assert len(frames[-1]["signals"]) == layout["size"] ** 2
        assert all(len(car) == 5 for car in frames[-1]["cars"])


def test_switching_controller_restarts_the_city():
    with client.websocket_connect(f"/ws/simulation?controller=fixed_time&speed={MAX_SPEED}") as websocket:
        receive_until(websocket, "layout")
        receive_until(websocket, "frame")
        websocket.send_json({"controller": "max_pressure"})
        layout = receive_until(websocket, "layout")
        assert layout["controller"] == "max_pressure"
        assert receive_until(websocket, "frame")["time"] == pytest.approx(0.5)


def test_invalid_message_returns_error_and_keeps_streaming():
    with client.websocket_connect(f"/ws/simulation?speed={MAX_SPEED}") as websocket:
        receive_until(websocket, "layout")
        websocket.send_json({"controller": "nonexistent"})
        error = receive_until(websocket, "error")
        assert "nonexistent" in error["detail"]
        websocket.send_text("not json")
        receive_until(websocket, "error")
        assert receive_until(websocket, "frame")["type"] == "frame"


def test_invalid_query_closes_with_error():
    with client.websocket_connect("/ws/simulation?seed=-5") as websocket:
        message = websocket.receive_json()
        assert message["type"] == "error"
        assert "Seed" in message["detail"]


@pytest.mark.parametrize(
    "message",
    [
        {"speed": 0},
        {"speed": MAX_SPEED * 2},
        {"speed": "fast"},
        {"speed": True},
        {"seed": 1.5},
        {"seed": True},
        {"controller": 3},
        ["not", "an", "object"],
    ],
)
def test_apply_settings_rejects_bad_input(message):
    settings = {"controller": "fixed_time", "seed": 0, "speed": 8.0, "restart": False}
    before = dict(settings)
    assert apply_settings(settings, message) is not None
    assert settings == before


def test_apply_settings_speed_change_does_not_restart():
    settings = {"controller": "fixed_time", "seed": 0, "speed": 8.0, "restart": False}
    assert apply_settings(settings, {"speed": 16}) is None
    assert settings["speed"] == 16.0 and settings["restart"] is False
