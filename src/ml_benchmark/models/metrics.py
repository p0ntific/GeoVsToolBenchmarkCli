"""Схемы данных для метрик оценки."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class ClassMetrics(BaseModel):
    """Метрики для одного класса."""

    label: str
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    support: int = 0


class ConfusionMatrix(BaseModel):
    """Матрица ошибок."""

    labels: list[str] = Field(default_factory=list)
    matrix: list[list[int]] = Field(default_factory=list)


class EvaluationMetrics(BaseModel):
    """Полные метрики оценки эксперимента."""

    total_samples: int = 0
    correct: int = 0
    incorrect: int = 0
    no_prediction: int = 0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    class_metrics: dict[str, ClassMetrics] = Field(default_factory=dict)
    confusion_matrix: Optional[ConfusionMatrix] = None
    error_by_type: dict[str, int] = Field(default_factory=dict)

    def to_summary(self) -> str:
        lines = [
            f"Accuracy:    {self.accuracy:.2%} ({self.correct}/{self.total_samples})",
            f"Macro F1:    {self.macro_f1:.4f}",
            f"Weighted F1: {self.weighted_f1:.4f}",
            f"Нет ответа:  {self.no_prediction}",
        ]
        for label, cm in self.class_metrics.items():
            lines.append(f"  {label}: P={cm.precision:.3f} R={cm.recall:.3f} F1={cm.f1_score:.3f} ({cm.support})")
        return "\n".join(lines)
