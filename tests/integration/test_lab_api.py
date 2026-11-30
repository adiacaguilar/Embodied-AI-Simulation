"""Backend API: REST endpoints and the WebSocket protocol, against the real simulation."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from embodied_sim.api.app import create_app
from embodied_sim.api.schemas import (
    COMMAND_ADAPTER,
    ManualDriveCommand,
    ResetCommand,
    SetModeCommand,
    StateMessage,
)
from embodied_sim.api.session import SessionConfig, SimulationSession, Subscriber


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(SessionConfig(environment="open_arena", agent="reactive", speed=8.0))
    with TestClient(app) as c:
        yield c


def receive_until(ws: WebSocketTestSession, kind: str, limit: int = 400) -> dict[str, Any]:
    for _ in range(limit):
        msg: dict[str, Any] = json.loads(ws.receive_text())
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind!r} message received")


def test_rest_endpoints(client: TestClient) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    catalog = client.get("/api/catalog").json()
    assert {a["name"] for a in catalog["agents"]} == {"random", "reactive", "explorer"}
    assert {e["name"] for e in catalog["environments"]} == {"facility", "open_arena"}
    settings = client.get("/api/settings").json()
    assert settings["environment"] == "open_arena"
    assert settings["agent"] == "reactive"
    assert client.get("/api/episodes").json() == {"history": []}


def test_rest_command(client: TestClient) -> None:
    assert client.post("/api/command", json={"type": "pause"}).json()["running"] is False
    assert client.post("/api/command", json={"type": "set_speed", "speed": 2}).json()["speed"] == 2
    assert client.post("/api/command", json={"type": "set_speed", "speed": 0}).status_code == 422
    bad = client.post("/api/command", json={"type": "set_agent", "agent": "skynet"})
    assert bad.status_code == 422
    assert "unknown agent" in bad.json()["detail"]


def test_websocket_handshake_and_state_stream(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        scene = json.loads(ws.receive_text())
        assert hello["type"] == "hello"
        assert hello["protocol"] == 1
        assert scene["type"] == "scene"
        geoms = scene["scene"]["geoms"]
        assert {g["role"] for g in geoms} >= {"floor", "static", "robot", "movable", "target"}
        assert len(scene["scene"]["sensors"]["angles"]) == 12
        first = StateMessage.model_validate(receive_until(ws, "state"))
        later = first
        for _ in range(30):
            later = StateMessage.model_validate(receive_until(ws, "state"))
        assert later.sim_time > first.sim_time  # the physics keeps running
        assert later.seq > first.seq
        assert len(later.bodies) == 7 * (len(scene["scene"]["bodies"]) - 1)
        assert len(later.ranges) == 12
        assert later.agent.name == "reactive"
        assert later.episode.goal.startswith("target_")


def test_robot_pose_in_stream_follows_physics(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, "hello")
        scene = receive_until(ws, "scene")["scene"]
        state = receive_until(ws, "state")
        b = scene["robot_body"] - 1
        assert state["bodies"][7 * b] == pytest.approx(state["robot"]["x"], abs=0.05)
        assert state["bodies"][7 * b + 1] == pytest.approx(state["robot"]["y"], abs=0.05)


def test_websocket_commands(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, "scene")
        ws.send_text(json.dumps({"type": "pause"}))
        assert receive_until(ws, "settings")["settings"]["running"] is False
        ws.send_text(json.dumps({"type": "reset", "seed": 42}))
        settings = receive_until(ws, "settings")["settings"]
        assert settings["seed"] == 42
        ws.send_text(json.dumps({"type": "step"}))
        receive_until(ws, "settings")
        state = receive_until(ws, "state")
        assert state["episode"]["seed"] == 42
        assert state["episode"]["step"] >= 1
        ws.send_text(json.dumps({"type": "set_agent", "agent": "explorer"}))
        assert receive_until(ws, "settings")["settings"]["agent"] == "explorer"
        ws.send_text(json.dumps({"type": "set_auto_reset", "enabled": False}))
        assert receive_until(ws, "settings")["settings"]["auto_reset"] is False
        ws.send_text(json.dumps({"type": "start"}))
        assert receive_until(ws, "settings")["settings"]["running"] is True


def test_environment_switch_sends_new_scene(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, "scene")
        ws.send_text(json.dumps({"type": "set_environment", "environment": "facility"}))
        scene = receive_until(ws, "scene")["scene"]
        assert scene["environment"] == "facility"
        assert any(g["role"] == "door" for g in scene["geoms"])
        state = receive_until(ws, "state")
        assert [d["name"] for d in state["doors"]] == ["door_d1", "door_d2"]


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ("not json", "invalid"),
        (json.dumps({"type": "warp"}), "invalid command"),
        (json.dumps({"type": "set_speed", "speed": 1000}), "speed"),
        (json.dumps({"type": "set_environment", "environment": "mars"}), "unknown environment"),
    ],
)
def test_invalid_commands_return_errors(client: TestClient, payload: str, fragment: str) -> None:
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, "scene")
        ws.send_text(payload)
        assert fragment in receive_until(ws, "error")["message"]


def test_manual_mode_drives_robot_and_reports_teleop() -> None:
    session = SimulationSession(SessionConfig(environment="open_arena", autostart=False))
    session.handle(SetModeCommand(type="set_mode", mode="manual"))
    start = session.env.robot.pose()
    for _ in range(40):
        session.handle(ManualDriveCommand(type="manual", linear=1.0, angular=0.0))
        session.advance(1)
    state = session.snapshot()
    assert state.agent.name == "manual"
    assert state.agent.mode == "teleop"
    assert state.agent.v > 0.3
    end = session.env.robot.pose()
    assert end.distance_to(start.x, start.y) > 0.5


def test_manual_dead_man_stops_robot() -> None:
    session = SimulationSession(SessionConfig(environment="open_arena", autostart=False))
    session.handle(SetModeCommand(type="set_mode", mode="manual"))
    session.handle(ManualDriveCommand(type="manual", linear=1.0, angular=0.0))
    session._manual = (1.0, 0.0, time.monotonic() - 10)  # command went stale
    session.advance(1)
    assert session.env.last_command.left == 0.0


def test_episode_end_is_recorded_and_auto_reset() -> None:
    session = SimulationSession(
        SessionConfig(environment="open_arena", agent="random", max_episode_time=1.0, seed=3)
    )
    session.advance(25)
    assert len(session.history) == 1
    summary = session.history[0]
    assert summary.status == "timeout"
    assert summary.seed == 3
    assert summary.agent == "random"
    assert session.seed == 4
    assert session.episode_id == 2
    events = session.drain_events()
    assert any(e.model_dump()["type"] == "episode_end" for e in events)


def test_without_auto_reset_session_pauses_at_episode_end() -> None:
    session = SimulationSession(
        SessionConfig(environment="open_arena", max_episode_time=1.0, auto_reset=False)
    )
    session.advance(40)
    assert not session.running
    assert not session.env.active
    session.handle(COMMAND_ADAPTER.validate_python({"type": "start"}))
    assert session.running
    assert session.env.active
    session.handle(ResetCommand(type="reset"))
    assert session.env.stats.steps == 0


def test_slow_subscribers_drop_frames_not_events() -> None:
    async def scenario() -> Subscriber:
        sub = Subscriber(maxsize=2)
        assert sub.offer_state("a")
        assert sub.offer_state("b")
        assert not sub.offer_state("c")
        sub.offer_event("event")
        return sub

    sub = asyncio.run(scenario())
    assert sub.dropped == 1
    items = [sub.queue.get_nowait() for _ in range(sub.queue.qsize())]
    assert items[-1] == "event"


def test_path_and_map_sent_only_when_changed() -> None:
    async def scenario() -> list[dict[str, Any]]:
        session = SimulationSession(SessionConfig(environment="open_arena", agent="explorer"))
        session.advance(3)
        sub = Subscriber()
        session.subscribers.add(sub)
        state = session.snapshot()
        session.publish_state(state)
        session.publish_state(state)
        return [json.loads(sub.queue.get_nowait()) for _ in range(2)]

    first, second = asyncio.run(scenario())
    assert first["agent"]["path"]
    assert first["agent"]["map"] is not None
    assert second["agent"]["path"] is None
    assert second["agent"]["map"] is None


def test_session_config_validation() -> None:
    with pytest.raises(ValueError, match="unknown agent"):
        SessionConfig(agent="skynet")
