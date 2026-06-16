from __future__ import annotations


class CommandGate:
    def __init__(self) -> None:
        self._open = False
        self.reason: str | None = None

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self, reason: str | None = None) -> None:
        self._open = True
        self.reason = reason

    def close(self, reason: str | None = None) -> None:
        self._open = False
        self.reason = reason
