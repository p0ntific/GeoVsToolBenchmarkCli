"""Схема отчёта по pipeline."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class PipelineReport(BaseModel):
    """Полный отчёт о состоянии pipeline."""

    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    models: dict[str, Any] = Field(default_factory=dict)
    datasets: dict[str, Any] = Field(default_factory=dict)
    experiments: dict[str, Any] = Field(default_factory=dict)
    comparison: dict[str, Any] = Field(default_factory=dict)
