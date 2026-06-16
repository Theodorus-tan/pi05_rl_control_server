from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pi05_rl_control_server.models import ControlSource, TaskSession


class RuntimeLifecycleError(RuntimeError):
    pass


@dataclass
class RuntimeSessionStatus:
    backend: str
    available: bool = True
    ready: bool = False
    policy_loaded: bool = False
    robot_connected: bool = False
    gate_open: bool = False
    generation: int = 0
    queue_size: int = 0
    active_session_id: str | None = None
    last_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeControlTickResult:
    source: ControlSource
    action_sent: bool
    queue_size: int
    gate_open: bool
    generation: int
    latest_observation_ts: int | None = None
    latest_action_ts: int | None = None
    last_inference_latency_ms: float | None = None
    reason: str | None = None
    resume_complete: bool = False
    resume_rejected: bool = False
    reject_reason: str | None = None


class PolicyRuntime(ABC):
    @abstractmethod
    def status(self) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def start_session(self, session: TaskSession) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def pause_for_manual_bypass(self, session: TaskSession) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def resume_from_current_observation(self, session: TaskSession) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def complete_session(self, session: TaskSession) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def abort_session(self, session: TaskSession, reason: str | None = None) -> RuntimeSessionStatus:
        raise NotImplementedError

    @abstractmethod
    def pump(self, session: TaskSession) -> RuntimeControlTickResult | None:
        raise NotImplementedError
