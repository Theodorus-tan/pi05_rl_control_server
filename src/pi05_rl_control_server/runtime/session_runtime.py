from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from pi05_rl_control_server.models import ControlSource
from pi05_rl_control_server.runtime.gate import CommandGate
from pi05_rl_control_server.runtime.generation import GenerationCounter
from pi05_rl_control_server.runtime.resume_policy import ResumePolicy


@dataclass
class SimulatedObservation:
    t_monotonic_ns: int
    state_value: float


@dataclass
class SimulatedChunk:
    generation: int
    actions: list[float]
    source: ControlSource
    latency_ms: float
    produced_at_ns: int


@dataclass
class SessionRuntimeState:
    gate: CommandGate = field(default_factory=CommandGate)
    generation: GenerationCounter = field(default_factory=GenerationCounter)
    resume_policy: ResumePolicy = field(default_factory=ResumePolicy)
    observation_counter: int = 0
    latest_observation: SimulatedObservation | None = None
    inflight_chunk: SimulatedChunk | None = None
    action_queue: Deque[float] = field(default_factory=deque)
    last_action_value: float | None = None
    last_action_ts: int | None = None
    last_inference_latency_ms: float | None = None
    manual_bypass_active: bool = False
    policy_running: bool = False
    resuming: bool = False
    resume_ticks_remaining: int = 0

    def reset_actions(self) -> None:
        self.action_queue.clear()
        self.inflight_chunk = None
        self.last_action_value = None
        self.last_action_ts = None

    @property
    def queue_size(self) -> int:
        return len(self.action_queue)
