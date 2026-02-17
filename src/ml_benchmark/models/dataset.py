"""Схемы данных для датасетов."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class DatasetItem(BaseModel):
    """Один элемент датасета (вопрос + label)."""

    question: str
    label: Literal["GEO", "TAG"]


class DatasetMeta(BaseModel):
    """Метаданные датасета."""

    name: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat() + "Z")
    source: Literal["generated", "custom"] = "generated"
    total_items: int = 0
    train_count: int = 0
    test_count: int = 0
    geo_count: int = 0
    tag_count: int = 0
    humanized: bool = False
    split_ratio: float = 0.67


class ValidationReport(BaseModel):
    """Результат валидации файла датасета."""

    is_valid: bool = False
    total_items: int = 0
    geo_count: int = 0
    tag_count: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
