---
name: add-metric
description: Добавление новой метрики оценки в Evaluator. Используй когда нужно расширить систему оценки новой метрикой (Cohen's Kappa, MCC, ROC-AUC и др.) — обновляет модель, вычисление, отображение и визуализацию.
---

# Добавить новую метрику оценки

Добавь новую метрику в систему оценки ML Benchmark.

## Контекст

Оценка реализована в `src/ml_benchmark/core/evaluator.py`:

- `MetricsCollector` — собирает пары (predicted, actual) и вычисляет метрики
- `Evaluator` — оркестрирует оценку: парсит ответы, сравнивает с ground truth
- Метрики хранятся в Pydantic-модели `EvaluationMetrics` (`src/ml_benchmark/models/metrics.py`)

### Текущие метрики

```python
class EvaluationMetrics(BaseModel):
    total_samples: int = 0
    correct: int = 0
    incorrect: int = 0
    no_prediction: int = 0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    class_metrics: dict[str, ClassMetrics] = Field(default_factory=dict)
    confusion_matrix: ConfusionMatrix | None = None
    error_by_type: dict[str, int] = Field(default_factory=dict)
```

```python
class ClassMetrics(BaseModel):
    label: str
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    support: int = 0
```

### Вычисление метрик

Метрики вычисляются в `MetricsCollector.compute()` на основе собранных samples:
```python
self.samples: list[dict] = []
# Каждый sample: {"predicted": str, "actual": str, "question_id": str, ...}
```

## Инструкции

1. **Добавь поле** в `src/ml_benchmark/models/metrics.py`:
   - В `EvaluationMetrics` или `ClassMetrics`

2. **Реализуй вычисление** в `MetricsCollector.compute()` (`src/ml_benchmark/core/evaluator.py`):
   - Используй собранные `self.samples` для вычисления
   - Добавь результат в возвращаемый `EvaluationMetrics`

3. **Добавь в отображение** `EvaluationMetrics.to_summary()`:
   - Чтобы метрика отображалась в CLI

4. **Обнови визуализацию** (если нужны графики):
   - `src/ml_benchmark/core/plotter.py` — добавь метод для построения графика

5. **Напиши тесты** в `tests/test_evaluator.py` или `tests/test_models_metrics.py`

6. **Проверь**:
   ```bash
   pytest tests/test_evaluator.py tests/test_models_metrics.py -v
   ruff check src/ml_benchmark/core/evaluator.py src/ml_benchmark/models/metrics.py
   ```

## Примеры метрик для добавления

- **Cohen's Kappa** — согласованность с учётом случайности
- **Matthews Correlation Coefficient (MCC)** — для несбалансированных классов
- **ROC-AUC** — если есть вероятности (нужен refactor для confidence scores)
- **Среднее время ответа** — из `InferenceResult.duration_ms`
- **No-prediction rate** — доля запросов без tool_call в ответе
