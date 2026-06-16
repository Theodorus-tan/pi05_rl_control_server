from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ResumePolicy:
    ramp_duration_s: float = 0.5
    max_action_delta: float = 0.2
    warmup_control_ticks: int = 2
