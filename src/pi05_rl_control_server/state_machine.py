from __future__ import annotations

import hashlib
import time
import uuid

from pi05_rl_control_server.models import (
    CompleteTaskRequest,
    ControlSource,
    ControlSourceTick,
    InterventionEvent,
    ResumeEvent,
    ServerState,
    StartTaskRequest,
    StatusResponse,
    TaskSession,
)
from pi05_rl_control_server.runtime import (
    PolicyRuntime,
    RuntimeLifecycleError,
    RuntimeSessionStatus,
    StubPolicyRuntime,
)
from pi05_rl_control_server.timeline import BackupRecorder


class InvalidTransitionError(RuntimeError):
    pass


class ControlServer:
    def __init__(
        self,
        control_hz: float = 30.0,
        runtime: PolicyRuntime | None = None,
    ) -> None:
        self.control_hz = control_hz
        self.session: TaskSession | None = None
        self.recorder = BackupRecorder()
        self.runtime = runtime or StubPolicyRuntime()
        self._episode_step = 0
        self._active_intervention_id: str | None = None

    def status(self) -> StatusResponse:
        runtime_status = self.runtime.status()
        if self.session is None:
            return StatusResponse(
                state=ServerState.IDLE,
                control_hz=self.control_hz,
                runtime_backend=runtime_status.backend,
                runtime_available=runtime_status.available,
                runtime_ready=runtime_status.ready,
                runtime_policy_loaded=runtime_status.policy_loaded,
                runtime_robot_connected=runtime_status.robot_connected,
                runtime_gate_open=runtime_status.gate_open,
                runtime_generation=runtime_status.generation,
                runtime_last_error=runtime_status.last_error,
            )
        self._sync_runtime_status(self.session, runtime_status)
        return StatusResponse(
            state=self.session.state,
            task_id=self.session.task_id,
            episode_id=self.session.episode_id,
            prompt_hash=self.session.prompt_hash,
            prompt_version=self.session.prompt_version,
            control_profile=self.session.control_profile,
            action_type=self.session.action_type,
            control_mode=self.session.control_mode,
            control_scope=self.session.control_scope,
            robot_type=self.session.robot_type,
            environment=self.session.environment,
            rtc_enabled=self.session.rtc_enabled,
            queue_size=self.session.queue_size,
            latest_observation_ts=self.session.latest_observation_ts,
            latest_action_ts=self.session.latest_action_ts,
            manual_bypass_active=self.session.manual_bypass_active,
            policy_inference_active=self.session.policy_inference_active,
            last_inference_latency_ms=self.session.last_inference_latency_ms,
            control_hz=self.control_hz,
            last_error=self.session.last_error,
            runtime_backend=runtime_status.backend,
            runtime_available=runtime_status.available,
            runtime_ready=runtime_status.ready,
            runtime_policy_loaded=runtime_status.policy_loaded,
            runtime_robot_connected=runtime_status.robot_connected,
            runtime_gate_open=runtime_status.gate_open,
            runtime_generation=runtime_status.generation,
            runtime_last_error=runtime_status.last_error,
        )

    def start_task(self, req: StartTaskRequest) -> TaskSession:
        if self.session and self.session.state not in {
            ServerState.COMPLETED,
            ServerState.ERROR,
            ServerState.IDLE,
        }:
            raise InvalidTransitionError("another task is still active")

        prompt_hash = hashlib.sha256(req.prompt.encode("utf-8")).hexdigest()
        self.recorder.reset()
        self._episode_step = 0
        self._active_intervention_id = None
        self.session = TaskSession(
            task_id=req.task_id,
            episode_id=req.episode_id,
            prompt=req.prompt,
            prompt_hash=prompt_hash,
            prompt_version=req.prompt_version,
            control_profile=req.control_profile,
            action_type=req.action_type,
            control_mode=req.control_mode,
            control_scope=req.control_scope,
            robot_type=req.robot_type,
            environment=req.environment,
            rtc_enabled=req.rtc_enabled,
            record_enabled=req.record_enabled,
            policy_path=req.policy_path,
            metadata=req.metadata,
            state=ServerState.STARTING,
        )
        try:
            runtime_status = self.runtime.start_session(self.session)
        except RuntimeLifecycleError as exc:
            self.session.state = ServerState.ERROR
            self.session.last_error = str(exc)
            raise InvalidTransitionError(str(exc)) from exc
        self._sync_runtime_status(self.session, runtime_status)
        self._set_policy_running(reason="task_started")
        return self.session

    def intervention_start(
        self,
        task_id: str,
        episode_id: str,
        trigger_source: str | None,
        notes: str | None,
    ) -> TaskSession:
        session = self._require_session(task_id, episode_id)
        if session.state not in {ServerState.POLICY_RUNNING, ServerState.RESUMING}:
            raise InvalidTransitionError(
                "intervention can only start from POLICY_RUNNING or RESUMING"
            )

        session.state = ServerState.MANUAL_BYPASS
        session.manual_bypass_active = True
        session.policy_inference_active = False
        session.queue_size = 0
        try:
            runtime_status = self.runtime.pause_for_manual_bypass(session)
        except RuntimeLifecycleError as exc:
            session.state = ServerState.ERROR
            session.last_error = str(exc)
            raise InvalidTransitionError(str(exc)) from exc
        self._sync_runtime_status(session, runtime_status)
        intervention_id = str(uuid.uuid4())
        self._active_intervention_id = intervention_id
        self.recorder.add_intervention(
            InterventionEvent(
                intervention_id=intervention_id,
                start_t_monotonic_ns=time.monotonic_ns(),
                trigger_source=trigger_source,
                enter_state=ServerState.MANUAL_BYPASS,
                notes=notes,
            )
        )
        self._record_tick(
            source=ControlSource.HUMAN_BYPASS,
            action_sent=False,
            reason="intervention_start",
        )
        return session

    def intervention_end(
        self,
        task_id: str,
        episode_id: str,
        notes: str | None,
    ) -> TaskSession:
        session = self._require_session(task_id, episode_id)
        if session.state != ServerState.MANUAL_BYPASS:
            raise InvalidTransitionError("intervention_end requires MANUAL_BYPASS")

        session.state = ServerState.RESUMING
        session.manual_bypass_active = False
        try:
            runtime_status = self.runtime.resume_from_current_observation(session)
        except RuntimeLifecycleError as exc:
            session.state = ServerState.ERROR
            session.last_error = str(exc)
            raise InvalidTransitionError(str(exc)) from exc
        self._sync_runtime_status(session, runtime_status)
        self.recorder.add_resume(
            ResumeEvent(
                resume_id=str(uuid.uuid4()),
                intervention_id=self._active_intervention_id,
                start_t_monotonic_ns=time.monotonic_ns(),
                accepted=False,
            )
        )
        if self.recorder.interventions:
            self.recorder.interventions[-1].end_t_monotonic_ns = time.monotonic_ns()
            self.recorder.interventions[-1].exit_state = ServerState.RESUMING
            if notes:
                self.recorder.interventions[-1].notes = notes
        self._record_tick(
            source=ControlSource.MODEL_RESUME,
            action_sent=False,
            reason="intervention_end",
        )
        return session

    def complete(self, req: CompleteTaskRequest) -> TaskSession:
        session = self._require_session(req.task_id, req.episode_id)
        if session.state not in {
            ServerState.POLICY_RUNNING,
            ServerState.RESUMING,
            ServerState.MANUAL_BYPASS,
        }:
            raise InvalidTransitionError("complete requires an active task")

        session.state = ServerState.COMPLETED
        session.manual_bypass_active = False
        session.policy_inference_active = False
        session.queue_size = 0
        try:
            runtime_status = self.runtime.complete_session(session)
        except RuntimeLifecycleError as exc:
            session.state = ServerState.ERROR
            session.last_error = str(exc)
            raise InvalidTransitionError(str(exc)) from exc
        self._sync_runtime_status(session, runtime_status)
        self._record_tick(
            source=ControlSource.NONE,
            action_sent=False,
            reason=f"task_complete:{req.status}",
        )
        return session

    def abort(self, task_id: str, episode_id: str, notes: str | None) -> TaskSession:
        session = self._require_session(task_id, episode_id)
        session.state = ServerState.ERROR
        session.manual_bypass_active = False
        session.policy_inference_active = False
        session.queue_size = 0
        session.last_error = notes or "task aborted"
        try:
            runtime_status = self.runtime.abort_session(session, reason=session.last_error)
        except RuntimeLifecycleError:
            runtime_status = self.runtime.status()
        self._sync_runtime_status(session, runtime_status)
        self._record_tick(source=ControlSource.NONE, action_sent=False, reason="task_abort")
        return session

    def pump_control_once(self) -> TaskSession | None:
        if self.session is None:
            return None
        tick = self.runtime.pump(self.session)
        self._sync_runtime_status(self.session, self.runtime.status())
        if tick is None:
            return self.session
        if tick.latest_observation_ts is not None:
            self.session.latest_observation_ts = tick.latest_observation_ts
        if tick.latest_action_ts is not None:
            self.session.latest_action_ts = tick.latest_action_ts
        self.session.last_inference_latency_ms = tick.last_inference_latency_ms
        self.session.queue_size = tick.queue_size
        self.session.gate_open = tick.gate_open
        self.session.generation = tick.generation
        if tick.resume_rejected and self.session.state == ServerState.RESUMING:
            self.session.state = ServerState.ERROR
            self.session.last_error = tick.reject_reason or "resume rejected"
            if self.recorder.resumes:
                self.recorder.resumes[-1].accepted = False
                self.recorder.resumes[-1].reject_reason = self.session.last_error
        elif tick.resume_complete and self.session.state == ServerState.RESUMING:
            self._finish_resume()
        self._record_tick(
            source=tick.source,
            action_sent=tick.action_sent,
            reason=tick.reason or "runtime_tick",
        )
        return self.session

    def _set_policy_running(self, reason: str) -> None:
        if self.session is None:
            raise InvalidTransitionError("no active session")
        self.session.state = ServerState.POLICY_RUNNING
        self.session.policy_inference_active = True
        self._record_tick(source=ControlSource.MODEL, action_sent=False, reason=reason)

    def _finish_resume(self) -> None:
        if self.session is None:
            return
        self.session.state = ServerState.POLICY_RUNNING
        self.session.policy_inference_active = True
        if self.recorder.resumes:
            self.recorder.resumes[-1].accepted = True
            self.recorder.resumes[-1].first_obs_t_monotonic_ns = self.session.latest_observation_ts
            self.recorder.resumes[-1].first_chunk_t_monotonic_ns = self.session.latest_action_ts

    def _sync_runtime_status(self, session: TaskSession, runtime_status: RuntimeSessionStatus) -> None:
        session.queue_size = runtime_status.queue_size
        session.gate_open = runtime_status.gate_open
        session.generation = runtime_status.generation

    def _require_session(self, task_id: str, episode_id: str) -> TaskSession:
        if self.session is None:
            raise InvalidTransitionError("no active task session")
        if self.session.task_id != task_id or self.session.episode_id != episode_id:
            raise InvalidTransitionError("request does not match current task session")
        return self.session

    def _record_tick(self, source: ControlSource, action_sent: bool, reason: str) -> None:
        if self.session is None:
            return
        self._episode_step += 1
        self.recorder.add_tick(
            ControlSourceTick(
                t_monotonic_ns=time.monotonic_ns(),
                episode_step=self._episode_step,
                source=source,
                state=self.session.state,
                action_sent=action_sent,
                queue_size=self.session.queue_size,
                rtc_active=self.session.rtc_enabled,
                gate_open=self.session.gate_open,
                generation=self.session.generation,
                intervention_id=self._active_intervention_id,
                reason=reason,
            )
        )
