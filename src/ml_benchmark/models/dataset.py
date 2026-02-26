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
    item_count: int = 0
    geo_count: int = 0
    tag_count: int = 0
    dataset_type: Literal["benchmark", "train"] = "benchmark"
    data_source: Literal["synthetic", "real", "mixed"] = "synthetic"
    humanized: bool = False


class ValidationReport(BaseModel):
    """Результат валидации файла датасета."""

    is_valid: bool = False
    total_items: int = 0
    geo_count: int = 0
    tag_count: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
