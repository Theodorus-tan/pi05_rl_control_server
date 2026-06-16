from __future__ import annotations

from pi05_rl_control_server.config import ServerConfig
from pi05_rl_control_server.runtime.base import PolicyRuntime
from pi05_rl_control_server.runtime.lerobot_runtime import LerobotRuntime
from pi05_rl_control_server.runtime.stub_runtime import StubPolicyRuntime


def make_runtime(config: ServerConfig) -> PolicyRuntime:
    if config.runtime_backend == "lerobot":
        return LerobotRuntime(project_root=config.lerobot_project_root)
    return StubPolicyRuntime()
