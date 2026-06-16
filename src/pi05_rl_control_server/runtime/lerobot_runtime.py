from __future__ import annotations

import importlib
import sys
from pathlib import Path

from pi05_rl_control_server.models import TaskSession
from pi05_rl_control_server.runtime.base import (
    PolicyRuntime,
    RuntimeControlTickResult,
    RuntimeLifecycleError,
    RuntimeSessionStatus,
)


class LerobotRuntime(PolicyRuntime):
    """Bridge layer that lets the control server reuse lerobot runtime pieces.

    This first integration step only validates that lerobot is importable and that
    the pi05 policy/RTC stack can be resolved. The actual control loops still live
    in the control server and will be connected in the next phase.
    """

    def __init__(self, project_root: str | None = None) -> None:
        self.project_root = project_root
        self._status = RuntimeSessionStatus(backend="lerobot", available=False, ready=False)
        self._loaded = False
        self._policy_cfg = None
        self._action_queue_cls = None
        self._import_error: str | None = None
        self._bootstrap_import_path()
        self._try_probe()

    def status(self) -> RuntimeSessionStatus:
        return self._status

    def start_session(self, session: TaskSession) -> RuntimeSessionStatus:
        self._ensure_available()
        if self._policy_cfg is None:
            raise RuntimeLifecycleError("lerobot pi05 policy config is unavailable")
        self._status.policy_loaded = True
        self._status.robot_connected = True
        self._status.ready = True
        self._status.gate_open = True
        self._status.generation += 1
        self._status.active_session_id = self._session_id(session)
        self._status.last_error = None
        self._status.metadata = {
            "policy_type": getattr(self._policy_cfg, "type", "pi05"),
            "rtc_enabled": session.rtc_enabled,
            "control_profile": session.control_profile,
        }
        return self._status

    def pause_for_manual_bypass(self, session: TaskSession) -> RuntimeSessionStatus:
        self._ensure_available()
        self._status.ready = False
        self._status.gate_open = False
        self._status.generation += 1
        self._status.queue_size = 0
        self._status.active_session_id = self._session_id(session)
        return self._status

    def resume_from_current_observation(self, session: TaskSession) -> RuntimeSessionStatus:
        self._ensure_available()
        self._status.ready = True
        self._status.gate_open = True
        self._status.generation += 1
        self._status.active_session_id = self._session_id(session)
        return self._status

    def complete_session(self, session: TaskSession) -> RuntimeSessionStatus:
        self._ensure_available()
        self._status.ready = False
        self._status.gate_open = False
        self._status.queue_size = 0
        self._status.active_session_id = self._session_id(session)
        return self._status

    def abort_session(self, session: TaskSession, reason: str | None = None) -> RuntimeSessionStatus:
        self._ensure_available()
        self._status.ready = False
        self._status.gate_open = False
        self._status.queue_size = 0
        self._status.active_session_id = self._session_id(session)
        self._status.last_error = reason or "task aborted"
        return self._status

    def pump(self, session: TaskSession) -> RuntimeControlTickResult | None:
        self._ensure_available()
        return None

    def _bootstrap_import_path(self) -> None:
        if not self.project_root:
            return
        src_dir = Path(self.project_root) / "src"
        if src_dir.exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

    def _try_probe(self) -> None:
        try:
            factory = importlib.import_module("lerobot.policies.factory")
            rtc_module = importlib.import_module("lerobot.policies.rtc.action_queue")
            self._policy_cfg = factory.make_policy_config("pi05")
            self._action_queue_cls = getattr(rtc_module, "ActionQueue", None)
            self._loaded = True
            self._status.available = True
            self._status.last_error = None
        except Exception as exc:  # pragma: no cover - depends on local lerobot install
            self._loaded = False
            self._import_error = str(exc)
            self._status.available = False
            self._status.ready = False
            self._status.policy_loaded = False
            self._status.robot_connected = False
            self._status.last_error = self._import_error

    def _ensure_available(self) -> None:
        if not self._loaded:
            raise RuntimeLifecycleError(self._import_error or "lerobot runtime is unavailable")

    @staticmethod
    def _session_id(session: TaskSession) -> str:
        return f"{session.task_id}:{session.episode_id}"
