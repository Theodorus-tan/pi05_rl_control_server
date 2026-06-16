from __future__ import annotations

import time

from pi05_rl_control_server.models import ControlSource, TaskSession
from pi05_rl_control_server.runtime.base import (
    PolicyRuntime,
    RuntimeControlTickResult,
    RuntimeSessionStatus,
)
from pi05_rl_control_server.runtime.resume_policy import ResumePolicy
from pi05_rl_control_server.runtime.session_runtime import (
    SessionRuntimeState,
    SimulatedChunk,
    SimulatedObservation,
)


class StubPolicyRuntime(PolicyRuntime):
    """In-memory runtime used until the real lerobot backend is wired in."""

    def __init__(self) -> None:
        self._status = RuntimeSessionStatus(backend="stub", available=True, ready=False)
        self._session_state: SessionRuntimeState | None = None

    def status(self) -> RuntimeSessionStatus:
        return self._status

    def start_session(self, session: TaskSession) -> RuntimeSessionStatus:
        self._session_state = SessionRuntimeState(resume_policy=ResumePolicy())
        generation = self._session_state.generation.bump()
        self._session_state.gate.open("task_started")
        self._session_state.policy_running = True
        self._produce_observation()
        self._enqueue_chunk(generation=generation, source=ControlSource.MODEL)
        self._status.available = True
        self._status.ready = True
        self._status.policy_loaded = True
        self._status.robot_connected = True
        self._status.gate_open = True
        self._status.generation = generation
        self._status.queue_size = self._session_state.queue_size
        self._status.active_session_id = self._session_id(session)
        self._status.last_error = None
        return self._status

    def pause_for_manual_bypass(self, session: TaskSession) -> RuntimeSessionStatus:
        state = self._require_state()
        generation = state.generation.bump()
        state.gate.close("manual_bypass")
        state.manual_bypass_active = True
        state.policy_running = False
        state.resuming = False
        state.reset_actions()
        self._status.active_session_id = self._session_id(session)
        self._status.ready = False
        self._status.gate_open = False
        self._status.generation = generation
        self._status.queue_size = 0
        return self._status

    def resume_from_current_observation(self, session: TaskSession) -> RuntimeSessionStatus:
        state = self._require_state()
        generation = state.generation.bump()
        state.manual_bypass_active = False
        state.resuming = True
        state.resume_ticks_remaining = state.resume_policy.warmup_control_ticks
        state.gate.open("resume_ramp")
        state.reset_actions()
        self._produce_observation()
        self._enqueue_chunk(generation=generation, source=ControlSource.MODEL_RESUME)
        self._status.active_session_id = self._session_id(session)
        self._status.ready = True
        self._status.gate_open = True
        self._status.generation = generation
        self._status.queue_size = state.queue_size
        self._status.last_error = None
        return self._status

    def complete_session(self, session: TaskSession) -> RuntimeSessionStatus:
        state = self._require_state()
        state.gate.close("task_complete")
        state.policy_running = False
        state.resuming = False
        state.manual_bypass_active = False
        state.reset_actions()
        self._status.ready = False
        self._status.gate_open = False
        self._status.queue_size = 0
        self._status.active_session_id = self._session_id(session)
        return self._status

    def abort_session(self, session: TaskSession, reason: str | None = None) -> RuntimeSessionStatus:
        state = self._require_state()
        state.gate.close("task_abort")
        state.policy_running = False
        state.resuming = False
        state.manual_bypass_active = False
        state.reset_actions()
        self._status.ready = False
        self._status.gate_open = False
        self._status.queue_size = 0
        self._status.active_session_id = self._session_id(session)
        self._status.last_error = reason or "task aborted"
        return self._status

    def pump(self, session: TaskSession) -> RuntimeControlTickResult | None:
        state = self._require_state()
        self._produce_observation()
        action_sent = False
        latest_action_ts = state.last_action_ts
        source = ControlSource.NONE
        reason = "idle"
        resume_complete = False

        if state.manual_bypass_active:
            source = ControlSource.HUMAN_BYPASS
            reason = "manual_bypass_hold"
        elif state.resuming:
            source = ControlSource.MODEL_RESUME
            reason = "resume_ramp"
            if state.queue_size < 2:
                self._enqueue_chunk(generation=state.generation.value, source=ControlSource.MODEL_RESUME)
            if state.gate.is_open and state.action_queue:
                action_sent = True
                state.last_action_value = state.action_queue.popleft()
                latest_action_ts = time.monotonic_ns()
                state.last_action_ts = latest_action_ts
                state.resume_ticks_remaining = max(0, state.resume_ticks_remaining - 1)
                if state.resume_ticks_remaining == 0:
                    state.resuming = False
                    state.policy_running = True
                    resume_complete = True
                    reason = "resume_complete"
        elif state.policy_running:
            source = ControlSource.MODEL
            reason = "policy_tick"
            if state.queue_size < 2:
                self._enqueue_chunk(generation=state.generation.value, source=ControlSource.MODEL)
            if state.gate.is_open and state.action_queue:
                action_sent = True
                state.last_action_value = state.action_queue.popleft()
                latest_action_ts = time.monotonic_ns()
                state.last_action_ts = latest_action_ts

        self._status.ready = state.policy_running or state.resuming
        self._status.gate_open = state.gate.is_open
        self._status.generation = state.generation.value
        self._status.queue_size = state.queue_size
        return RuntimeControlTickResult(
            source=source,
            action_sent=action_sent,
            queue_size=state.queue_size,
            gate_open=state.gate.is_open,
            generation=state.generation.value,
            latest_observation_ts=state.latest_observation.t_monotonic_ns if state.latest_observation else None,
            latest_action_ts=latest_action_ts,
            last_inference_latency_ms=state.last_inference_latency_ms,
            reason=reason,
            resume_complete=resume_complete,
        )

    @staticmethod
    def _session_id(session: TaskSession) -> str:
        return f"{session.task_id}:{session.episode_id}"

    def _require_state(self) -> SessionRuntimeState:
        if self._session_state is None:
            raise RuntimeError("stub runtime session has not been started")
        return self._session_state

    def _produce_observation(self) -> None:
        state = self._require_state()
        state.observation_counter += 1
        state.latest_observation = SimulatedObservation(
            t_monotonic_ns=time.monotonic_ns(),
            state_value=float(state.observation_counter),
        )

    def _enqueue_chunk(self, generation: int, source: ControlSource) -> None:
        state = self._require_state()
        now_ns = time.monotonic_ns()
        chunk = SimulatedChunk(
            generation=generation,
            actions=[0.1, 0.2, 0.3],
            source=source,
            latency_ms=12.5 if source == ControlSource.MODEL else 18.0,
            produced_at_ns=now_ns,
        )
        state.inflight_chunk = chunk
        if chunk.generation != state.generation.value:
            return
        state.last_inference_latency_ms = chunk.latency_ms
        state.action_queue.extend(chunk.actions)
