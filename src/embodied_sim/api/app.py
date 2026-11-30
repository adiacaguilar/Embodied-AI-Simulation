"""FastAPI application: REST endpoints, the ``/ws`` WebSocket and (optionally) the built web UI."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from embodied_sim import __version__
from embodied_sim.api.schemas import COMMAND_ADAPTER, Command, ErrorMessage, Settings
from embodied_sim.api.session import SessionConfig, SessionError, SimulationSession, Subscriber

logger = logging.getLogger(__name__)


def create_app(  # noqa: PLR0915 - route definitions are flat and local by design
    config: SessionConfig | None = None, static_dir: Path | None = None
) -> FastAPI:
    session = SimulationSession(config)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        tasks = [asyncio.create_task(session.run()), asyncio.create_task(session.stream())]
        logger.info("simulation session started", extra=session.settings().model_dump())
        try:
            yield
        finally:
            session.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info("simulation session stopped")

    app = FastAPI(title="Embodied AI Simulation Lab", version=__version__, lifespan=lifespan)
    app.state.session = session

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/catalog")
    def catalog() -> dict[str, object]:
        agents, envs = session.catalog()
        return {"agents": agents, "environments": envs}

    @app.get("/api/settings")
    def settings() -> Settings:
        return session.hello().settings

    @app.get("/api/episodes")
    def episodes() -> dict[str, object]:
        return {"history": list(session.history)}

    @app.post("/api/command")
    def command(cmd: Command) -> Settings:
        try:
            session.handle(cmd)
        except SessionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return session.hello().settings

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        sub = Subscriber()
        client = f"{ws.client.host}:{ws.client.port}" if ws.client else "unknown"
        await ws.send_text(session.hello().model_dump_json())
        await ws.send_text(session.scene_message().model_dump_json())
        session.subscribers.add(sub)
        logger.info("client connected", extra={"client": client})

        async def sender() -> None:
            while True:
                await ws.send_text(await sub.queue.get())

        send_task = asyncio.create_task(sender())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    cmd = COMMAND_ADAPTER.validate_json(raw)
                    session.handle(cmd)
                except (ValidationError, SessionError) as exc:
                    sub.offer_event(ErrorMessage(message=_describe(exc)).model_dump_json())
        except WebSocketDisconnect:
            # Normal end of a session: the browser closed the socket. Cleanup is in `finally`.
            logger.debug("client closed the connection", extra={"client": client})
        finally:
            session.subscribers.discard(sub)
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)
            logger.info("client disconnected", extra={"client": client, "dropped": sub.dropped})

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        return f"invalid command: {where}: {first.get('msg', 'invalid')}".replace(": :", ":")
    return str(exc)
