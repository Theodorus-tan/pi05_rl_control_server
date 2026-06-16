from __future__ import annotations

from dataclasses import dataclass, field

from pi05_rl_control_server.models import (
    ControlSourceInterval,
    ControlSourceTick,
    InterventionEvent,
    ResumeEvent,
)


@dataclass
class BackupRecorder:
    control_ticks: list[ControlSourceTick] = field(default_factory=list)
    control_intervals: list[ControlSourceInterval] = field(default_factory=list)
    interventions: list[InterventionEvent] = field(default_factory=list)
    resumes: list[ResumeEvent] = field(default_factory=list)

    def reset(self) -> None:
        self.control_ticks.clear()
        self.control_intervals.clear()
        self.interventions.clear()
        self.resumes.clear()

    def add_tick(self, tick: ControlSourceTick) -> None:
        self.control_ticks.append(tick)
        self._update_interval(tick)

    def add_intervention(self, event: InterventionEvent) -> None:
        self.interventions.append(event)

    def add_resume(self, event: ResumeEvent) -> None:
        self.resumes.append(event)

    def _update_interval(self, tick: ControlSourceTick) -> None:
        if not self.control_intervals:
            self.control_intervals.append(
                ControlSourceInterval(
                    start_t_monotonic_ns=tick.t_monotonic_ns,
                    source=tick.source,
                    state=tick.state,
                    intervention_id=tick.intervention_id,
                    reason=tick.reason,
                )
            )
            return
        current = self.control_intervals[-1]
        if (
            current.source == tick.source
            and current.state == tick.state
            and current.intervention_id == tick.intervention_id
        ):
            current.end_t_monotonic_ns = tick.t_monotonic_ns
            return
        current.end_t_monotonic_ns = tick.t_monotonic_ns
        self.control_intervals.append(
            ControlSourceInterval(
                start_t_monotonic_ns=tick.t_monotonic_ns,
                source=tick.source,
                state=tick.state,
                intervention_id=tick.intervention_id,
                reason=tick.reason,
            )
        )
