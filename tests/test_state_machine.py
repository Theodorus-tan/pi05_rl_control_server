import hashlib
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi05_rl_control_server.models import CompleteTaskRequest, ServerState, StartTaskRequest
from pi05_rl_control_server.models import ControlSource
from pi05_rl_control_server.runtime.base import (
    PolicyRuntime,
    RuntimeControlTickResult,
    RuntimeSessionStatus,
)
from pi05_rl_control_server.runtime.stub_runtime import StubPolicyRuntime
from pi05_rl_control_server.state_machine import ControlServer, InvalidTransitionError


def build_start_request(**overrides) -> StartTaskRequest:
    payload = {
        "task_id": "task-001",
        "episode_id": "episode-001",
        "prompt": "pick up the red block",
        "prompt_version": "v1",
        "rtc_enabled": True,
        "record_enabled": True,
        "policy_path": "/models/pi05.ckpt",
        "control_profile": "relative_joint_dual_arm_g1_real",
        "action_type": "relative",
        "control_mode": "joint_angle",
        "control_scope": "dual_arm",
        "robot_type": "G1",
        "environment": "real",
        "metadata": {"operator_id": "tester"},
    }
    payload.update(overrides)
    return StartTaskRequest(**payload)


class ControlServerStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ControlServer(control_hz=30.0)

    def test_start_task_enters_policy_running_and_freezes_prompt_hash(self) -> None:
        req = build_start_request()

        session = self.server.start_task(req)

        self.assertEqual(session.state, ServerState.POLICY_RUNNING)
        self.assertTrue(session.policy_inference_active)
        self.assertEqual(session.prompt, req.prompt)
        self.assertEqual(
            session.prompt_hash,
            hashlib.sha256(req.prompt.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(len(self.server.recorder.control_ticks), 1)
        self.assertEqual(self.server.recorder.control_ticks[0].source.value, "model")

    def test_intervention_round_trip_records_backup_events(self) -> None:
        self.server.start_task(build_start_request())

        manual_session = self.server.intervention_start(
            task_id="task-001",
            episode_id="episode-001",
            trigger_source="pico_button",
            notes="manual takeover",
        )
        resumed_session = self.server.intervention_end(
            task_id="task-001",
            episode_id="episode-001",
            notes="teleop released",
        )
        self.assertEqual(manual_session.state, ServerState.RESUMING)
        self.assertEqual(resumed_session.state, ServerState.RESUMING)
        self.server.pump_control_once()
        self.server.pump_control_once()
        self.server.pump_control_once()

        self.assertEqual(self.server.session.state, ServerState.POLICY_RUNNING)
        self.assertEqual(len(self.server.recorder.interventions), 1)
        self.assertEqual(len(self.server.recorder.resumes), 1)
        intervention = self.server.recorder.interventions[0]
        self.assertEqual(intervention.trigger_source, "pico_button")
        self.assertEqual(intervention.exit_state, ServerState.RESUMING)
        self.assertIsNotNone(intervention.end_t_monotonic_ns)
        self.assertTrue(self.server.recorder.resumes[0].accepted)
        self.assertEqual(
            [tick.source.value for tick in self.server.recorder.control_ticks],
            ["model", "human_bypass", "model_resume", "model_resume", "model_resume", "model"],
        )

    def test_simulated_runtime_pump_updates_observation_action_and_intervals(self) -> None:
        server = ControlServer(control_hz=30.0, runtime=StubPolicyRuntime())
        session = server.start_task(build_start_request())

        self.assertEqual(session.generation, 1)
        self.assertTrue(session.gate_open)
        self.assertGreater(session.queue_size, 0)

        server.pump_control_once()
        server.pump_control_once()

        self.assertIsNotNone(server.session.latest_observation_ts)
        self.assertIsNotNone(server.session.latest_action_ts)
        self.assertIsNotNone(server.session.last_inference_latency_ms)
        self.assertEqual(server.session.state, ServerState.POLICY_RUNNING)
        self.assertEqual(server.recorder.control_intervals[0].source.value, "model")
        self.assertTrue(any(tick.action_sent for tick in server.recorder.control_ticks[1:]))

    def test_complete_moves_task_to_completed(self) -> None:
        self.server.start_task(build_start_request())

        session = self.server.complete(
            CompleteTaskRequest(
                task_id="task-001",
                episode_id="episode-001",
                status="success",
                reward=1.0,
            )
        )

        self.assertEqual(session.state, ServerState.COMPLETED)
        self.assertFalse(session.policy_inference_active)
        self.assertEqual(self.server.recorder.control_ticks[-1].reason, "task_complete:success")

    def test_rejects_requests_for_wrong_session(self) -> None:
        self.server.start_task(build_start_request())

        with self.assertRaises(InvalidTransitionError):
            self.server.intervention_start(
                task_id="task-999",
                episode_id="episode-999",
                trigger_source="frontend",
                notes=None,
            )

    def test_rejects_starting_new_task_while_current_task_is_active(self) -> None:
        self.server.start_task(build_start_request())

        with self.assertRaises(InvalidTransitionError):
            self.server.start_task(
                build_start_request(task_id="task-002", episode_id="episode-002")
            )

    def test_runtime_lifecycle_hooks_are_called(self) -> None:
        runtime = RecordingRuntime()
        server = ControlServer(control_hz=30.0, runtime=runtime)

        server.start_task(build_start_request())
        server.intervention_start(
            task_id="task-001",
            episode_id="episode-001",
            trigger_source="pico_button",
            notes="manual takeover",
        )
        server.intervention_end(
            task_id="task-001",
            episode_id="episode-001",
            notes="resume",
        )
        server.pump_control_once()
        server.complete(
            CompleteTaskRequest(
                task_id="task-001",
                episode_id="episode-001",
                status="success",
                reward=1.0,
            )
        )

        self.assertEqual(
            runtime.calls,
            [
                "start:task-001:episode-001",
                "pause:task-001:episode-001",
                "resume:task-001:episode-001",
                "pump:task-001:episode-001",
                "complete:task-001:episode-001",
            ],
        )

    def test_status_includes_runtime_fields(self) -> None:
        runtime = RecordingRuntime()
        server = ControlServer(control_hz=20.0, runtime=runtime)

        status = server.status()

        self.assertEqual(status.runtime_backend, "recording")
        self.assertTrue(status.runtime_available)
        self.assertFalse(status.runtime_ready)

    def test_generation_advances_across_start_manual_resume(self) -> None:
        self.server.start_task(build_start_request())
        self.assertEqual(self.server.session.generation, 1)
        self.server.intervention_start(
            task_id="task-001",
            episode_id="episode-001",
            trigger_source="pico_button",
            notes="manual takeover",
        )
        self.assertEqual(self.server.session.generation, 2)
        self.assertFalse(self.server.session.gate_open)
        self.server.intervention_end(
            task_id="task-001",
            episode_id="episode-001",
            notes="resume",
        )
        self.assertEqual(self.server.session.generation, 3)
        self.assertTrue(self.server.session.gate_open)


class RecordingRuntime(PolicyRuntime):
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._status = RuntimeSessionStatus(backend="recording", available=True, ready=False)

    def status(self) -> RuntimeSessionStatus:
        return self._status

    def start_session(self, session) -> RuntimeSessionStatus:
        self.calls.append(f"start:{session.task_id}:{session.episode_id}")
        self._status.ready = True
        self._status.policy_loaded = True
        self._status.robot_connected = True
        return self._status

    def pause_for_manual_bypass(self, session) -> RuntimeSessionStatus:
        self.calls.append(f"pause:{session.task_id}:{session.episode_id}")
        self._status.ready = False
        return self._status

    def resume_from_current_observation(self, session) -> RuntimeSessionStatus:
        self.calls.append(f"resume:{session.task_id}:{session.episode_id}")
        self._status.ready = True
        return self._status

    def complete_session(self, session) -> RuntimeSessionStatus:
        self.calls.append(f"complete:{session.task_id}:{session.episode_id}")
        self._status.ready = False
        return self._status

    def abort_session(self, session, reason=None) -> RuntimeSessionStatus:
        self.calls.append(f"abort:{session.task_id}:{session.episode_id}")
        self._status.ready = False
        self._status.last_error = reason
        return self._status

    def pump(self, session) -> RuntimeControlTickResult | None:
        self.calls.append(f"pump:{session.task_id}:{session.episode_id}")
        self._status.ready = True
        self._status.gate_open = True
        self._status.generation = max(1, self._status.generation)
        return RuntimeControlTickResult(
            source=ControlSource.MODEL_RESUME,
            action_sent=True,
            queue_size=0,
            gate_open=True,
            generation=self._status.generation,
            reason="resume_complete",
            resume_complete=True,
        )


if __name__ == "__main__":
    unittest.main()
