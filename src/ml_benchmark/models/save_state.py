"""Схема сохранения прерванных операций."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class SaveState(BaseModel):
    """Состояние сохранения для возможности продолжения."""

    id: str
    stage: str  # "generate" | "inference"
    model: str
    dataset_name: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat() + "Z")
    last_updated: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat() + "Z")
    progress: float = 0.0
    total_count: int = 0
    processed_ids: list[str] = Field(default_factory=list)
    pending_ids: list[str] = Field(default_factory=list)
    partial_data: dict[str, Any] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return len(self.pending_ids) == 0 and len(self.processed_ids) == self.total_count

    def update_progress(self) -> None:
        if self.total_count > 0:
            self.progress = len(self.processed_ids) / self.total_count * 100
        self.last_updated = datetime.now(timezone.utc).isoformat() + "Z"
