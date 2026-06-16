from fastapi import FastAPI, HTTPException

from pi05_rl_control_server.config import ServerConfig
from pi05_rl_control_server.models import (
    CompleteTaskRequest,
    SessionRefRequest,
    StartTaskRequest,
)
from pi05_rl_control_server.state_machine import ControlServer, InvalidTransitionError
from pi05_rl_control_server.runtime import make_runtime

config = ServerConfig()
server = ControlServer(
    control_hz=config.default_control_hz,
    runtime=make_runtime(config),
)
app = FastAPI(title="pi05 RL Control Server", version=config.server_version)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": config.server_version}


@app.get("/status")
def get_status() -> dict:
    return server.status().model_dump()


@app.post("/task/start")
def start_task(req: StartTaskRequest) -> dict:
    try:
        session = server.start_task(req)
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "ok": True,
        "state": session.state,
        "task_id": session.task_id,
        "episode_id": session.episode_id,
    }


@app.post("/task/intervention/start")
def intervention_start(req: SessionRefRequest) -> dict:
    try:
        session = server.intervention_start(
            req.task_id,
            req.episode_id,
            req.trigger_source,
            req.notes,
        )
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "state": session.state}


@app.post("/task/intervention/end")
def intervention_end(req: SessionRefRequest) -> dict:
    try:
        session = server.intervention_end(req.task_id, req.episode_id, req.notes)
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "state": session.state}


@app.post("/task/complete")
def complete_task(req: CompleteTaskRequest) -> dict:
    try:
        session = server.complete(req)
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "state": session.state, "status": req.status, "reward": req.reward}


@app.post("/task/abort")
def abort_task(req: SessionRefRequest) -> dict:
    try:
        session = server.abort(req.task_id, req.episode_id, req.notes)
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "state": session.state, "last_error": session.last_error}
