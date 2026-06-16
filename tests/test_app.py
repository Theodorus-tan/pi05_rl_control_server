import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import HTTPException

import pi05_rl_control_server.app as app_module
from pi05_rl_control_server.models import CompleteTaskRequest, SessionRefRequest, StartTaskRequest
from pi05_rl_control_server.state_machine import ControlServer


def build_start_request() -> StartTaskRequest:
    return StartTaskRequest(
        task_id="task-api-001",
        episode_id="episode-api-001",
        prompt="open the drawer",
        prompt_version="v1",
        rtc_enabled=False,
        record_enabled=True,
        policy_path="/models/pi05.ckpt",
        control_profile="relative_joint_dual_arm_g1_real",
        action_type="relative",
        control_mode="joint_angle",
        control_scope="dual_arm",
        robot_type="G1",
        environment="real",
        metadata={"operator_id": "tester"},
    )


class AppRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        app_module.server = ControlServer(control_hz=30.0)

    def test_status_returns_idle_when_no_session_exists(self) -> None:
        result = app_module.get_status()

        self.assertEqual(result["state"], "IDLE")
        self.assertEqual(result["control_hz"], 30.0)
        self.assertEqual(result["runtime_backend"], "stub")
        self.assertTrue(result["runtime_available"])

    def test_start_task_returns_success_payload(self) -> None:
        result = app_module.start_task(build_start_request())

        self.assertTrue(result["ok"])
        self.assertEqual(result["state"].value, "POLICY_RUNNING")
        self.assertEqual(result["task_id"], "task-api-001")
        self.assertEqual(result["episode_id"], "episode-api-001")

    def test_start_task_conflict_is_mapped_to_http_409(self) -> None:
        app_module.start_task(build_start_request())

        with self.assertRaises(HTTPException) as ctx:
            app_module.start_task(build_start_request())

        self.assertEqual(ctx.exception.status_code, 409)

    def test_complete_task_returns_reward_and_terminal_state(self) -> None:
        app_module.start_task(build_start_request())

        result = app_module.complete_task(
            CompleteTaskRequest(
                task_id="task-api-001",
                episode_id="episode-api-001",
                status="success",
                reward=1.0,
            )
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["state"].value, "COMPLETED")
        self.assertEqual(result["reward"], 1.0)

    def test_abort_task_returns_error_state(self) -> None:
        app_module.start_task(build_start_request())

        result = app_module.abort_task(
            SessionRefRequest(
                task_id="task-api-001",
                episode_id="episode-api-001",
                notes="manual stop",
            )
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["state"].value, "ERROR")
        self.assertEqual(result["last_error"], "manual stop")


if __name__ == "__main__":
    unittest.main()
