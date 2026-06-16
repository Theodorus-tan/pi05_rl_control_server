from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ServerState(str, Enum):
    IDLE = "IDLE"
    STARTING = "STARTING"
    POLICY_RUNNING = "POLICY_RUNNING"
    MANUAL_BYPASS = "MANUAL_BYPASS"
    RESUMING = "RESUMING"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


class ControlSource(str, Enum):
    MODEL = "model"
    MODEL_RESUME = "model_resume"
    HUMAN_BYPASS = "human_bypass"
    HOLD = "hold"
    NONE = "none"


class StartTaskRequest(BaseModel):
    task_id: str
    episode_id: str
    prompt: str
    prompt_version: str | None = None
    rtc_enabled: bool = False
    record_enabled: bool = True
    policy_path: str | None = None
    force_reload_policy: bool = False
    control_profile: str
    action_type: str
    control_mode: str
    control_scope: str
    robot_type: str
    environment: str
    initial_pose_mode: str = "verify"
    max_duration_s: int = 300
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionRefRequest(BaseModel):
    task_id: str
    episode_id: str
    trigger_source: str | None = None
    notes: str | None = None


class CompleteTaskRequest(SessionRefRequest):
    status: str = "success"
    reward: float | None = None


class StatusResponse(BaseModel):
    state: ServerState
    task_id: str | None = None
    episode_id: str | None = None
    prompt_hash: str | None = None
    prompt_version: str | None = None
    control_profile: str | None = None
    action_type: str | None = None
    control_mode: str | None = None
    control_scope: str | None = None
    robot_type: str | None = None
    environment: str | None = None
    rtc_enabled: bool = False
    queue_size: int = 0
    latest_observation_ts: int | None = None
    latest_action_ts: int | None = None
    manual_bypass_active: bool = False
    policy_inference_active: bool = False
    last_inference_latency_ms: float | None = None
    control_hz: float = 0.0
    last_error: str | None = None
    runtime_backend: str = "stub"
    runtime_available: bool = True
    runtime_ready: bool = False
    runtime_policy_loaded: bool = False
    runtime_robot_connected: bool = False
    runtime_gate_open: bool = False
    runtime_generation: int = 0
    runtime_last_error: str | None = None


class TaskSession(BaseModel):
    task_id: str
    episode_id: str
    prompt: str
    prompt_hash: str
    prompt_version: str | None = None
    control_profile: str
    action_type: str
    control_mode: str
    control_scope: str
    robot_type: str
    environment: str
    rtc_enabled: bool
    record_enabled: bool
    policy_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    state: ServerState = ServerState.IDLE
    queue_size: int = 0
    manual_bypass_active: bool = False
    policy_inference_active: bool = False
    latest_observation_ts: int | None = None
    latest_action_ts: int | None = None
    last_inference_latency_ms: float | None = None
    gate_open: bool = False
    generation: int = 0
    last_error: str | None = None


class ControlSourceTick(BaseModel):
    t_monotonic_ns: int
    episode_step: int
    source: ControlSource
    state: ServerState
    action_sent: bool
    queue_size: int
    rtc_active: bool
    gate_open: bool = False
    generation: int = 0
    intervention_id: str | None = None
    reason: str | None = None


class ControlSourceInterval(BaseModel):
    start_t_monotonic_ns: int
    end_t_monotonic_ns: int | None = None
    source: ControlSource
    state: ServerState
    intervention_id: str | None = None
    reason: str | None = None


class InterventionEvent(BaseModel):
    intervention_id: str
    start_t_monotonic_ns: int
    end_t_monotonic_ns: int | None = None
    trigger_source: str | None = None
    enter_state: ServerState
    exit_state: ServerState | None = None
    queue_cleared: bool = True
    rtc_context_cleared: bool = True
    notes: str | None = None


class ResumeEvent(BaseModel):
    resume_id: str
    intervention_id: str | None = None
    start_t_monotonic_ns: int
    first_obs_t_monotonic_ns: int | None = None
    first_chunk_t_monotonic_ns: int | None = None
    prev_chunk_left_over_used: bool = False
    ramp_enabled: bool = True
    ramp_duration_s: float = 0.5
    max_action_delta: float | None = None
    accepted: bool = False
    reject_reason: str | None = None
