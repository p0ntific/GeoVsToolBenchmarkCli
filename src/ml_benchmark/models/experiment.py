"""Схемы данных для экспериментов и inference."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class InferenceResult(BaseModel):
    """Результат inference для одного вопроса."""

    question_id: str
    question: str
    response: str = ""
    model: str = ""
    duration_ms: int = 0
    usage: dict[str, int] | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat() + "Z")


class InferenceConfig(BaseModel):
    """Конфигурация запуска inference."""

    experiment_id: str
    system_prompt: str
    temperature: float = 0.1
    max_tokens: int = 4096
    delay_between_requests: float = 0.5


class ModelInfo(BaseModel):
    """Информация о модели (config или custom)."""

    name: str
    model: str = ""
    uri: str = ""
    provider: str = "yandex_cloud"
    description: str = ""
    delay_between_requests: float = 0.5
    added_at: str = ""
    tags: list[str] = Field(default_factory=list)
    source: str = "config"  # "config" или "custom"
