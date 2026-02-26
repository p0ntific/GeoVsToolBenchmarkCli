"""Схемы данных для групповой оценки моделей."""

from pydantic import BaseModel, Field


class BootstrapCI(BaseModel):
    """Точечная метрика с бутстрап-доверительным интервалом."""

    value: float
    lower: float
    upper: float


class ModelMetricsWithCI(BaseModel):
    """Метрики одной модели с доверительными интервалами."""

    accuracy: BootstrapCI
    precision: BootstrapCI
    recall: BootstrapCI
    f1: BootstrapCI


class CochranQResult(BaseModel):
    """Результат теста Кохрена Q."""

    statistic: float | None = None
    pvalue: float | None = None
    significant: bool = False


class McnemarPair(BaseModel):
    """Результат попарного теста Макнемара."""

    model_a: str
    model_b: str
    statistic: float | None = None
    pvalue: float | None = None
    significant: bool = False


class McnemarResult(BaseModel):
    """Сводка попарных тестов Макнемара."""

    alpha: float = 0.05
    alpha_bonferroni: float = 0.05
    n_pairs: int = 0
    pairs: list[McnemarPair] = Field(default_factory=list)
    pvalue_matrix: dict[str, dict[str, float | None]] = Field(default_factory=dict)


class ErrorAnalysisItem(BaseModel):
    """Один пример из анализа ошибок."""

    question_id: str
    question: str
    model_results: dict[str, int] = Field(default_factory=dict)


class ErrorAnalysisSection(BaseModel):
    """Секция анализа ошибок (disagree / best_only / all_fail)."""

    count: int = 0
    examples: list[ErrorAnalysisItem] = Field(default_factory=list)


class ErrorAnalysis(BaseModel):
    """Полный анализ ошибок между моделями."""

    disagree: ErrorAnalysisSection = Field(default_factory=ErrorAnalysisSection)
    best_only: ErrorAnalysisSection = Field(default_factory=ErrorAnalysisSection)
    all_fail: ErrorAnalysisSection = Field(default_factory=ErrorAnalysisSection)


class GroupEvalReport(BaseModel):
    """Полный отчёт групповой оценки моделей."""

    question_ids: list[str] = Field(default_factory=list)
    model_names: list[str] = Field(default_factory=list)
    binary_matrix: list[list[int]] = Field(default_factory=list)
    metrics_with_ci: dict[str, ModelMetricsWithCI] = Field(default_factory=dict)
    cochran_q: CochranQResult = Field(default_factory=CochranQResult)
    mcnemar_pairwise: McnemarResult = Field(default_factory=McnemarResult)
    error_analysis: ErrorAnalysis = Field(default_factory=ErrorAnalysis)
