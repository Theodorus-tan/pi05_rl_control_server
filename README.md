# pi05 RL Control Server

This directory contains only the scope we own for the real-robot RL / HIL-RL / DAgger-like collection loop.

## Scope

This service is responsible for:
- hosting low-frequency Web APIs for task lifecycle and intervention events
- maintaining the control state machine
- freezing the task prompt inside a task session
- recording a backup control-source timeline and episode metadata

This service is not responsible for:
- raw data recording
- authoritative source-timeline generation
- cloud-side export and fusion
- direct VR teleoperation implementation

## Current Status

This is an MVP skeleton with:
- FastAPI endpoints
- in-memory session manager
- state machine transition rules
- backup timeline recorder interface

Robot backend, policy inference loop, RTC execution, and persistent storage are intentionally stubbed for the next step.

## Run

```bash
cd /Users/tansong/PyCharmMiscProject/pi05-rl-control-server
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn pi05_rl_control_server.app:app --reload
```
