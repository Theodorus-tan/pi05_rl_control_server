from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    server_version: str = Field(default="0.1.0")
    default_control_hz: float = Field(default=30.0)
    default_resume_ramp_s: float = Field(default=0.5)
    default_max_duration_s: int = Field(default=300)
    runtime_backend: str = Field(default="stub")
    lerobot_project_root: str | None = Field(default=None)
