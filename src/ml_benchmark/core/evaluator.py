"""Evaluator для классификации GEO vs TAG.

Объединяет логику parser.py, metrics.py и evaluator.py.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from ml_benchmark.config.constants import LABEL_TO_TOOL
from ml_benchmark.models.experiment import InferenceResult
from ml_benchmark.models.metrics import ClassMetrics, ConfusionMatrix, EvaluationMetrics

# ==================== Parser ====================


@dataclass
class ParsedToolCall:
    """Распарсенный tool call."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    position: int = 0
    parse_error: str | None = None

    @property
    def is_valid(self) -> bool:
        """Проверить валидность."""
        return bool(self.name) and self.parse_error is None


@dataclass
class ParseResult:
    """Результат парсинга ответа."""

    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    thinking_content: str = ""
    observing_content: str = ""
    other_content: str = ""
    has_tool_calls: bool = False
    parse_errors: list[str] = field(default_factory=list)

    @property
    def first_tool(self) -> str | None:
        """Получить имя первого инструмента."""
        if self.tool_calls:
            return self.tool_calls[0].name
        return None

    @property
    def tool_names(self) -> list[str]:
        """Получить список всех имён инструментов."""
        return [tc.name for tc in self.tool_calls]

    @property
    def valid_tool_calls(self) -> list[ParsedToolCall]:
        """Получить только валидные tool calls."""
        return [tc for tc in self.tool_calls if tc.is_valid]


class ToolCallParser:
    """Парсер для извлечения tool_calls из ответов модели.

    Обрабатывает XML-подобный формат:

    <tool_call>
        <name>ToolName</name>
        <arguments>{"key": "value"}</arguments>
    </tool_call>

    Также извлекает блоки <thinking> и <observing>.

    Пример:
        parser = ToolCallParser()
        result = parser.parse(response_text)
        print(result.first_tool)  # "ResolveEntities"
    """

    # Регулярные выражения
    TOOL_CALL_PATTERN = re.compile(
        r"<tool_call>\s*"
        r"<name>\s*([^<]+?)\s*</name>\s*"
        r"<arguments>\s*(.*?)\s*</arguments>\s*"
        r"</tool_call>",
        re.DOTALL | re.IGNORECASE,
    )

    TOOL_CALL_ALT_PATTERN = re.compile(
        r"<tool_call>.*?<name>\s*([^<]+?)\s*</name>.*?<arguments>\s*([\s\S]*?)\s*</arguments>.*?</tool_call>",
        re.DOTALL | re.IGNORECASE,
    )

    THINKING_PATTERN = re.compile(r"<thinking>\s*(.*?)\s*</thinking>", re.DOTALL | re.IGNORECASE)

    OBSERVING_PATTERN = re.compile(r"<observing>\s*(.*?)\s*</observing>", re.DOTALL | re.IGNORECASE)

    KNOWN_TOOLS: ClassVar[set[str]] = {
        "GetSearchQuerySummary",
        "GetOffersData",
        "GetNewbuildingsData",
        "ResolveEntities",
        "SearchTags",
        "WebSearch",
    }

    def __init__(self, strict: bool = False):
        """Инициализация парсера.

        Args:
            strict: Если True, принимать только известные инструменты
        """
        self.strict = strict

    def _parse_arguments(self, raw_args: str) -> tuple[dict[str, Any], str | None]:
        """Распарсить JSON аргументы."""
        if not raw_args.strip():
            return {}, None

        # Прямой парсинг JSON
        try:
            return json.loads(raw_args), None
        except json.JSONDecodeError:
            pass

        # Попытка исправить типичные проблемы
        fixed = raw_args.strip()
        fixed = re.sub(r",\s*}", "}", fixed)
        fixed = re.sub(r",\s*]", "]", fixed)

        try:
            return json.loads(fixed), None
        except json.JSONDecodeError:
            pass

        # Попытка извлечь только JSON объект
        json_match = re.search(r"\{[^}]+\}", fixed)
        if json_match:
            try:
                return json.loads(json_match.group()), None
            except json.JSONDecodeError:
                pass

        return {}, f"Ошибка парсинга JSON: {raw_args[:100]}"

    def _normalize_tool_name(self, name: str) -> str:
        """Нормализовать имя инструмента."""
        name = name.strip()

        name_lower = name.lower()
        name_map = {
            "getsearchquerysummary": "GetSearchQuerySummary",
            "getoffersdata": "GetOffersData",
            "getnewbuildingsdata": "GetNewbuildingsData",
            "resolveentities": "ResolveEntities",
            "searchtags": "SearchTags",
            "websearch": "WebSearch",
        }

        return name_map.get(name_lower, name)

    def parse(self, response: str) -> ParseResult:
        """Распарсить ответ модели.

        Args:
            response: Полный текст ответа модели

        Returns:
            ParseResult с tool calls и контентом
        """
        result = ParseResult()

        if not response:
            return result

        # Извлечь thinking блоки
        thinking_matches = self.THINKING_PATTERN.findall(response)
        result.thinking_content = "\n".join(thinking_matches)

        # Извлечь observing блоки
        observing_matches = self.OBSERVING_PATTERN.findall(response)
        result.observing_content = "\n".join(observing_matches)

        # Извлечь tool calls
        matches = list(self.TOOL_CALL_PATTERN.finditer(response))

        if not matches:
            matches = list(self.TOOL_CALL_ALT_PATTERN.finditer(response))

        for i, match in enumerate(matches):
            name = self._normalize_tool_name(match.group(1))
            raw_args = match.group(2)

            arguments, parse_error = self._parse_arguments(raw_args)

            if self.strict and name not in self.KNOWN_TOOLS:
                parse_error = f"Неизвестный инструмент: {name}"

            tool_call = ParsedToolCall(
                name=name,
                arguments=arguments,
                raw_arguments=raw_args,
                position=i,
                parse_error=parse_error,
            )

            result.tool_calls.append(tool_call)

            if parse_error:
                result.parse_errors.append(parse_error)

        result.has_tool_calls = len(result.tool_calls) > 0

        # Извлечь остальной контент
        other = response
        for pattern in [
            self.TOOL_CALL_PATTERN,
            self.TOOL_CALL_ALT_PATTERN,
            self.THINKING_PATTERN,
            self.OBSERVING_PATTERN,
        ]:
            other = pattern.sub("", other)
        result.other_content = other.strip()

        return result

    def extract_first_tool(self, response: str) -> str | None:
        """Извлечь только первый инструмент."""
        result = self.parse(response)
        return result.first_tool

    def parse_batch(self, responses: dict[str, str]) -> dict[str, ParseResult]:
        """Распарсить несколько ответов."""
        results: dict[str, ParseResult] = {}

        for resp_id, response in responses.items():
            results[resp_id] = self.parse(response)

        total = len(results)
        with_tools = sum(1 for r in results.values() if r.has_tool_calls)
        with_errors = sum(1 for r in results.values() if r.parse_errors)

        print(f"Распарсено {total} ответов: {with_tools} с tool_calls, {with_errors} с ошибками")

        return results


# ==================== Metrics Collector ====================


class MetricsCollector:
    """Коллектор для сбора метрик оценки."""

    def __init__(self, known_labels: list[str] | None = None):
        """Инициализация коллектора."""
        self.samples: list[dict[str, Any]] = []
        self.known_labels = set(known_labels) if known_labels else set()

    def add_sample(
        self,
        predicted: str | None,
        actual: str,
        question_id: str = "",
        question: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Добавить пример для оценки."""
        self.samples.append(
            {
                "predicted": predicted,
                "actual": actual,
                "question_id": question_id,
                "question": question,
                "metadata": metadata or {},
            }
        )

        if actual:
            self.known_labels.add(actual)
        if predicted:
            self.known_labels.add(predicted)

    def compute(self, max_error_examples: int = 50) -> EvaluationMetrics:
        """Вычислить все метрики."""
        total_samples = len(self.samples)
        correct = 0
        incorrect = 0
        no_prediction = 0

        labels = sorted(self.known_labels)
        label_to_idx = {label: i for i, label in enumerate(labels)}
        n_labels = len(labels)

        confusion = [[0] * n_labels for _ in range(n_labels)]

        # Track per-class stats
        tp: dict[str, int] = dict.fromkeys(labels, 0)
        fp: dict[str, int] = dict.fromkeys(labels, 0)
        fn: dict[str, int] = dict.fromkeys(labels, 0)
        support: dict[str, int] = dict.fromkeys(labels, 0)

        error_examples: list[dict[str, Any]] = []
        error_by_type: dict[str, int] = {}

        for sample in self.samples:
            predicted = sample["predicted"]
            actual = sample["actual"]

            if predicted is None or predicted == "":
                no_prediction += 1
                error_by_type["no_prediction"] = error_by_type.get("no_prediction", 0) + 1

                if actual in support:
                    fn[actual] = fn.get(actual, 0) + 1
                    support[actual] = support.get(actual, 0) + 1
                continue

            if actual in label_to_idx and predicted in label_to_idx:
                confusion[label_to_idx[actual]][label_to_idx[predicted]] += 1

            if actual in support:
                support[actual] = support.get(actual, 0) + 1

            if predicted == actual:
                correct += 1
                if predicted in tp:
                    tp[predicted] += 1
            else:
                incorrect += 1

                if len(error_examples) < max_error_examples:
                    error_examples.append(
                        {
                            "question_id": sample["question_id"],
                            "question": sample["question"][:200],
                            "predicted": predicted,
                            "actual": actual,
                        }
                    )

                error_type = f"{actual} -> {predicted}"
                error_by_type[error_type] = error_by_type.get(error_type, 0) + 1

                if predicted in fp:
                    fp[predicted] += 1
                if actual in fn:
                    fn[actual] += 1

        # Build class metrics
        class_metrics: dict[str, ClassMetrics] = {}
        for label in labels:
            p_val = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
            r_val = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
            f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0

            class_metrics[label] = ClassMetrics(
                label=label,
                precision=round(p_val, 4),
                recall=round(r_val, 4),
                f1_score=round(f1_val, 4),
                support=support[label],
            )

        # Compute macro / weighted F1
        f1_scores = [cm.f1_score for cm in class_metrics.values()]
        macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

        total_support = sum(cm.support for cm in class_metrics.values())
        weighted_f1 = (
            sum(cm.f1_score * cm.support for cm in class_metrics.values()) / total_support if total_support > 0 else 0.0
        )

        accuracy = correct / total_samples if total_samples > 0 else 0.0

        return EvaluationMetrics(
            total_samples=total_samples,
            correct=correct,
            incorrect=incorrect,
            no_prediction=no_prediction,
            accuracy=round(accuracy, 4),
            macro_f1=round(macro_f1, 4),
            weighted_f1=round(weighted_f1, 4),
            class_metrics=class_metrics,
            confusion_matrix=ConfusionMatrix(labels=labels, matrix=confusion),
            error_by_type=error_by_type,
        )

    def reset(self) -> None:
        """Сбросить состояние коллектора."""
        self.samples.clear()


# ==================== BenchmarkItem ====================


@dataclass
class BenchmarkItem:
    """Элемент бенчмарка."""

    id: str
    question: str
    label: str  # "GEO" или "TAG"

    @property
    def expected_first_tool(self) -> str:
        """Ожидаемый первый tool на основе label."""
        return LABEL_TO_TOOL.get(self.label, "ResolveEntities")


# ==================== Evaluator ====================


class Evaluator:
    """Evaluator для классификации GEO vs TAG.

    Работает напрямую с benchmark -- не требует отдельного ground truth.

    Вычисляет метрики:
    - First tool accuracy (ResolveEntities vs SearchTags)
    - Per-tool precision/recall/F1
    - Confusion matrix
    - Примеры ошибок

    Пример:
        evaluator = Evaluator()
        metrics = evaluator.evaluate(predictions, benchmark_items)
        print(metrics.to_summary())
    """

    def __init__(self, parser: ToolCallParser | None = None):
        """Инициализация evaluator.

        Args:
            parser: Парсер tool calls (по умолчанию создаётся новый)
        """
        self.parser = parser or ToolCallParser()
        self.last_metrics: EvaluationMetrics | None = None
        self.last_details: list[dict[str, Any]] = []

    def evaluate(
        self,
        predictions: list[InferenceResult],
        benchmark: list[BenchmarkItem],
        save_details: bool = True,
    ) -> EvaluationMetrics:
        """Оценить предсказания против бенчмарка."""
        benchmark_by_id = {item.id: item for item in benchmark}

        # Фокус на ResolveEntities vs SearchTags
        collector = MetricsCollector(
            known_labels=[
                "ResolveEntities",
                "SearchTags",
            ]
        )

        details: list[dict[str, Any]] = []

        for pred in predictions:
            item = benchmark_by_id.get(pred.question_id)

            if item is None:
                print(f"Нет benchmark item для {pred.question_id}")
                continue

            parse_result = self.parser.parse(pred.response)
            predicted_tool = parse_result.first_tool
            expected_tool = item.expected_first_tool

            collector.add_sample(
                predicted=predicted_tool,
                actual=expected_tool,
                question_id=pred.question_id,
                question=pred.question,
                metadata={
                    "label": item.label,
                    "all_predicted_tools": parse_result.tool_names,
                    "parse_errors": parse_result.parse_errors,
                },
            )

            if save_details:
                details.append(
                    {
                        "question_id": pred.question_id,
                        "question": pred.question[:200],
                        "label": item.label,
                        "predicted_tool": predicted_tool,
                        "expected_tool": expected_tool,
                        "is_correct": predicted_tool == expected_tool,
                        "all_predicted": parse_result.tool_names,
                        "response_preview": pred.response[:300] if pred.response else "",
                    }
                )

        metrics = collector.compute()
        self.last_metrics = metrics
        self.last_details = details

        print(f"Оценка завершена: {metrics.accuracy:.2%} accuracy ({metrics.correct}/{metrics.total_samples})")

        return metrics

    def evaluate_from_files(
        self,
        predictions_path: str,
        benchmark_path: str,
    ) -> EvaluationMetrics:
        """Оценить из файлов.

        Args:
            predictions_path: Путь к JSONL с результатами inference
            benchmark_path: Путь к JSON с бенчмарком (test split)
        """
        # Загрузка предсказаний
        predictions: list[InferenceResult] = []
        with open(predictions_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    predictions.append(InferenceResult(**data))

        # Загрузка бенчмарка
        with open(benchmark_path, encoding="utf-8") as f:
            benchmark_data = json.load(f)

        # Конвертируем в BenchmarkItem
        benchmark: list[BenchmarkItem] = []
        for i, item in enumerate(benchmark_data):
            if isinstance(item, dict):
                benchmark.append(
                    BenchmarkItem(
                        id=f"q_{i:05d}",
                        question=item.get("question", ""),
                        label=item.get("label", "GEO"),
                    )
                )
            else:
                # Старый формат -- просто строка
                benchmark.append(
                    BenchmarkItem(
                        id=f"q_{i:05d}",
                        question=str(item),
                        label="GEO",
                    )
                )

        print(f"Загружено {len(predictions)} предсказаний, {len(benchmark)} benchmark items")

        # Статистика по labels
        geo_count = sum(1 for b in benchmark if b.label == "GEO")
        tag_count = sum(1 for b in benchmark if b.label == "TAG")
        print(f"Benchmark: GEO={geo_count}, TAG={tag_count}")

        return self.evaluate(predictions, benchmark)

    def save_results(
        self,
        output_path: str,
        include_details: bool = True,
        experiment_id: str | None = None,
    ) -> None:
        """Сохранить результаты оценки."""
        if self.last_metrics is None:
            raise ValueError("Нет результатов для сохранения. Сначала запустите evaluate().")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        result: dict[str, Any] = {
            "experiment_id": experiment_id or "неизвестно",
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
            "metrics": self.last_metrics.model_dump(),
        }

        if include_details:
            result["details"] = self.last_details

        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Результаты сохранены в {output_path}")

    def compare_experiments(
        self,
        experiment_results: dict[str, EvaluationMetrics],
    ) -> dict[str, Any]:
        """Сравнить результаты нескольких экспериментов."""
        comparison: dict[str, Any] = {
            "experiments": list(experiment_results.keys()),
            "accuracy": {},
            "macro_f1": {},
            "weighted_f1": {},
            "per_class": {},
        }

        all_classes: set[str] = set()
        for metrics in experiment_results.values():
            all_classes.update(metrics.class_metrics.keys())

        for exp_id, metrics in experiment_results.items():
            comparison["accuracy"][exp_id] = metrics.accuracy
            comparison["macro_f1"][exp_id] = metrics.macro_f1
            comparison["weighted_f1"][exp_id] = metrics.weighted_f1

            for cls in all_classes:
                if cls not in comparison["per_class"]:
                    comparison["per_class"][cls] = {}

                cls_metrics = metrics.class_metrics.get(cls)
                if cls_metrics:
                    comparison["per_class"][cls][exp_id] = {
                        "precision": cls_metrics.precision,
                        "recall": cls_metrics.recall,
                        "f1": cls_metrics.f1_score,
                    }

        # Вычисляем improvement если есть baseline и tuned
        if "baseline" in experiment_results and "tuned" in experiment_results:
            baseline = experiment_results["baseline"]
            tuned = experiment_results["tuned"]

            comparison["improvement"] = {
                "accuracy_delta": tuned.accuracy - baseline.accuracy,
                "accuracy_relative": (tuned.accuracy / baseline.accuracy - 1) * 100 if baseline.accuracy > 0 else 0,
                "f1_delta": tuned.macro_f1 - baseline.macro_f1,
            }

        return comparison

    def get_error_analysis(self) -> dict[str, Any]:
        """Получить детальный анализ ошибок."""
        if self.last_metrics is None:
            return {"error": "Нет результатов оценки"}

        analysis: dict[str, Any] = {
            "total_errors": self.last_metrics.incorrect + self.last_metrics.no_prediction,
            "error_rate": 1 - self.last_metrics.accuracy,
            "no_prediction_rate": (
                self.last_metrics.no_prediction / self.last_metrics.total_samples
                if self.last_metrics.total_samples > 0
                else 0
            ),
            "most_common_errors": sorted(self.last_metrics.error_by_type.items(), key=lambda x: -x[1])[:10],
        }

        if self.last_details:
            error_details = [d for d in self.last_details if not d["is_correct"]]

            # Группируем ошибки по типу
            error_patterns: dict[str, list[str]] = {}
            for detail in error_details:
                pattern = f"{detail['label']} ({detail['expected_tool']}) -> {detail['predicted_tool']}"
                if pattern not in error_patterns:
                    error_patterns[pattern] = []
                if len(error_patterns[pattern]) < 5:
                    error_patterns[pattern].append(detail["question"][:100])

            analysis["error_patterns"] = error_patterns

            # Подсчитываем
            pattern_counts: dict[str, int] = {}
            for d in error_details:
                pattern = f"{d['label']} ({d['expected_tool']}) -> {d['predicted_tool']}"
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
            analysis["error_count_by_pattern"] = pattern_counts

        return analysis
