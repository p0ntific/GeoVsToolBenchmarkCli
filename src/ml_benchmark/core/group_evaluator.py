"""Групповая оценка моделей — статистическое сравнение нескольких моделей на одном бенчмарке."""

from __future__ import annotations

import json
import math
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar

from ml_benchmark.config.constants import LABEL_TO_TOOL
from ml_benchmark.core.evaluator import BenchmarkItem, ToolCallParser
from ml_benchmark.models.experiment import InferenceResult
from ml_benchmark.models.group_eval import (
    BootstrapCI,
    CochranQResult,
    ErrorAnalysis,
    ErrorAnalysisItem,
    ErrorAnalysisSection,
    GroupEvalReport,
    McnemarPair,
    McnemarResult,
    ModelMetricsWithCI,
)

DEFAULT_N_BOOTSTRAP = 1000
DEFAULT_ALPHA = 0.05
MAX_ERROR_EXAMPLES = 20


class GroupEvaluator:
    """Статистическое сравнение группы моделей на одном бенчмарке.

    Реализует pipeline:
        1. Построение бинарной матрицы (correct/incorrect)
        2. Bootstrap доверительные интервалы для метрик
        3. Глобальный тест Кохрена Q
        4. Попарные тесты Макнемара с поправкой Бонферрони
        5. Анализ ошибок (disagree, best_only, all_fail)
    """

    def __init__(
        self,
        n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
        alpha: float = DEFAULT_ALPHA,
        seed: int = 42,
    ):
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.parser = ToolCallParser()

    def run_full_analysis(
        self,
        results_paths: list[Path],
        model_labels: list[str],
        benchmark_path: Path,
    ) -> GroupEvalReport:
        """Запустить полный анализ группы моделей.

        Args:
            results_paths: Пути к JSONL-файлам результатов inference
            model_labels: Человекочитаемые метки моделей (в том же порядке)
            benchmark_path: Путь к JSON-файлу бенчмарка (dataset.json)
        """
        benchmark = self._load_benchmark(benchmark_path)
        all_predictions = [self._load_predictions(p) for p in results_paths]

        question_ids, binary_matrix = self._build_binary_matrix(all_predictions, model_labels, benchmark)

        matrix_np = np.array(binary_matrix)

        metrics_with_ci = self._compute_bootstrap_ci(matrix_np, model_labels, question_ids, benchmark)
        cochran_result = self._cochran_q_test(matrix_np)
        mcnemar_result = self._mcnemar_pairwise(matrix_np, model_labels)
        error_result = self._error_analysis(question_ids, binary_matrix, model_labels, benchmark)

        return GroupEvalReport(
            question_ids=question_ids,
            model_names=model_labels,
            binary_matrix=binary_matrix,
            metrics_with_ci=metrics_with_ci,
            cochran_q=cochran_result,
            mcnemar_pairwise=mcnemar_result,
            error_analysis=error_result,
        )

    # ==================== Шаг 1: Бинарная матрица ====================

    def _build_binary_matrix(
        self,
        all_predictions: list[list[InferenceResult]],
        model_labels: list[str],
        benchmark: list[BenchmarkItem],
    ) -> tuple[list[str], list[list[int]]]:
        """Построить бинарную матрицу [n_samples x n_models]."""
        benchmark_by_id = {item.id: item for item in benchmark}
        question_ids = [item.id for item in benchmark]

        preds_by_model: list[dict[str, InferenceResult]] = []
        for predictions in all_predictions:
            by_id = {p.question_id: p for p in predictions}
            preds_by_model.append(by_id)

        matrix: list[list[int]] = []
        for q_id in question_ids:
            row: list[int] = []
            item = benchmark_by_id[q_id]
            expected_tool = item.expected_first_tool

            for model_preds in preds_by_model:
                pred = model_preds.get(q_id)
                if pred is None or not pred.response:
                    row.append(0)
                    continue

                parse_result = self.parser.parse(pred.response)
                predicted_tool = parse_result.first_tool
                row.append(1 if predicted_tool == expected_tool else 0)

            matrix.append(row)

        return question_ids, matrix

    # ==================== Шаг 2: Bootstrap CI ====================

    def _compute_bootstrap_ci(
        self,
        matrix: np.ndarray,
        model_labels: list[str],
        question_ids: list[str],
        benchmark: list[BenchmarkItem],
    ) -> dict[str, ModelMetricsWithCI]:
        """Бутстрап доверительные интервалы для accuracy, precision, recall, F1."""
        benchmark_by_id = {item.id: item for item in benchmark}
        n_samples = matrix.shape[0]
        n_models = matrix.shape[1]

        expected_tools = []
        for q_id in question_ids:
            expected_tools.append(benchmark_by_id[q_id].expected_first_tool)
        expected_arr = np.array(expected_tools)

        geo_tool = LABEL_TO_TOOL["GEO"]
        tag_tool = LABEL_TO_TOOL["TAG"]
        is_geo = expected_arr == geo_tool
        is_tag = expected_arr == tag_tool

        results: dict[str, ModelMetricsWithCI] = {}

        for m_idx in range(n_models):
            correct_vec = matrix[:, m_idx]

            acc_point = float(np.mean(correct_vec))
            prec_point, rec_point, f1_point = self._precision_recall_f1(correct_vec, is_geo, is_tag)

            acc_boots: list[float] = []
            prec_boots: list[float] = []
            rec_boots: list[float] = []
            f1_boots: list[float] = []

            for _ in range(self.n_bootstrap):
                idx = self.rng.integers(0, n_samples, size=n_samples)
                sample_correct = correct_vec[idx]
                sample_geo = is_geo[idx]
                sample_tag = is_tag[idx]

                acc_boots.append(float(np.mean(sample_correct)))
                p, r, f = self._precision_recall_f1(sample_correct, sample_geo, sample_tag)
                prec_boots.append(p)
                rec_boots.append(r)
                f1_boots.append(f)

            results[model_labels[m_idx]] = ModelMetricsWithCI(
                accuracy=self._make_ci(acc_point, acc_boots),
                precision=self._make_ci(prec_point, prec_boots),
                recall=self._make_ci(rec_point, rec_boots),
                f1=self._make_ci(f1_point, f1_boots),
            )

        return results

    @staticmethod
    def _precision_recall_f1(
        correct: np.ndarray,
        is_geo: np.ndarray,
        is_tag: np.ndarray,
    ) -> tuple[float, float, float]:
        """Macro precision, recall, F1 по двум классам (GEO / TAG)."""
        precisions: list[float] = []
        recalls: list[float] = []

        for mask in [is_geo, is_tag]:
            class_total = int(np.sum(mask))
            if class_total == 0:
                continue
            class_correct = int(np.sum(correct[mask]))
            tp = class_correct
            fn = class_total - class_correct

            other_mask = ~mask
            other_incorrect_as_this = int(np.sum(~correct.astype(bool) & other_mask))
            fp = other_incorrect_as_this

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precisions.append(precision)
            recalls.append(recall)

        if not precisions:
            return 0.0, 0.0, 0.0

        macro_p = sum(precisions) / len(precisions)
        macro_r = sum(recalls) / len(recalls)
        macro_f1 = 2 * macro_p * macro_r / (macro_p + macro_r) if (macro_p + macro_r) > 0 else 0.0
        return macro_p, macro_r, macro_f1

    def _make_ci(self, point: float, boots: list[float]) -> BootstrapCI:
        arr = np.array(boots)
        lower = float(np.percentile(arr, 2.5))
        upper = float(np.percentile(arr, 97.5))
        return BootstrapCI(
            value=round(point, 4),
            lower=round(lower, 4),
            upper=round(upper, 4),
        )

    # ==================== Шаг 3: Cochran's Q ====================

    def _cochran_q_test(self, matrix: np.ndarray) -> CochranQResult:
        """Глобальный тест Кохрена Q — есть ли различия между моделями."""
        n_models = matrix.shape[1]
        if n_models < 2:
            return CochranQResult(statistic=None, pvalue=None, significant=False)

        try:
            result = cochrans_q(matrix)
            stat = float(result.statistic)
            pval = float(result.pvalue)

            if math.isnan(stat) or math.isnan(pval):
                return CochranQResult(statistic=None, pvalue=None, significant=False)

            return CochranQResult(
                statistic=round(stat, 4),
                pvalue=round(pval, 6),
                significant=pval < self.alpha,
            )
        except Exception:
            return CochranQResult(statistic=None, pvalue=None, significant=False)

    # ==================== Шаг 4: McNemar pairwise ====================

    def _mcnemar_pairwise(
        self,
        matrix: np.ndarray,
        model_labels: list[str],
    ) -> McnemarResult:
        """Попарные тесты Макнемара с поправкой Бонферрони."""
        n_models = matrix.shape[1]
        n_pairs = max(1, n_models * (n_models - 1) // 2)
        alpha_bonf = self.alpha / n_pairs

        pairs: list[McnemarPair] = []
        pvalue_matrix: dict[str, dict[str, float | None]] = {m: {} for m in model_labels}

        for i, j in combinations(range(n_models), 2):
            col_i = matrix[:, i]
            col_j = matrix[:, j]

            n_10 = int(np.sum((col_i == 1) & (col_j == 0)))
            n_01 = int(np.sum((col_i == 0) & (col_j == 1)))

            contingency = np.array([[0, n_01], [n_10, 0]])

            try:
                result = mcnemar(contingency, exact=True)
                pval = float(result.pvalue)
                stat = float(result.statistic)

                pair = McnemarPair(
                    model_a=model_labels[i],
                    model_b=model_labels[j],
                    statistic=round(stat, 4),
                    pvalue=round(pval, 6),
                    significant=pval < alpha_bonf,
                )
            except Exception:
                pair = McnemarPair(
                    model_a=model_labels[i],
                    model_b=model_labels[j],
                    statistic=None,
                    pvalue=None,
                    significant=False,
                )

            pairs.append(pair)
            pvalue_matrix[model_labels[i]][model_labels[j]] = pair.pvalue
            pvalue_matrix[model_labels[j]][model_labels[i]] = pair.pvalue

        return McnemarResult(
            alpha=self.alpha,
            alpha_bonferroni=round(alpha_bonf, 6),
            n_pairs=n_pairs,
            pairs=pairs,
            pvalue_matrix=pvalue_matrix,
        )

    # ==================== Шаг 5: Error analysis ====================

    def _error_analysis(
        self,
        question_ids: list[str],
        binary_matrix: list[list[int]],
        model_labels: list[str],
        benchmark: list[BenchmarkItem],
    ) -> ErrorAnalysis:
        """Анализ ошибок: disagree, best_only, all_fail."""
        benchmark_by_id = {item.id: item for item in benchmark}
        n_models = len(model_labels)

        accuracies = []
        matrix_np = np.array(binary_matrix)
        for m_idx in range(n_models):
            accuracies.append(float(np.mean(matrix_np[:, m_idx])))
        best_idx = int(np.argmax(accuracies))

        disagree_items: list[ErrorAnalysisItem] = []
        best_only_items: list[ErrorAnalysisItem] = []
        all_fail_items: list[ErrorAnalysisItem] = []

        disagree_count = 0
        best_only_count = 0
        all_fail_count = 0

        for row_idx, q_id in enumerate(question_ids):
            row = binary_matrix[row_idx]
            total_correct = sum(row)

            model_results = {model_labels[m]: row[m] for m in range(n_models)}
            item = benchmark_by_id.get(q_id)
            question_text = item.question[:200] if item else q_id

            if 0 < total_correct < n_models:
                disagree_count += 1
                if len(disagree_items) < MAX_ERROR_EXAMPLES:
                    disagree_items.append(
                        ErrorAnalysisItem(
                            question_id=q_id,
                            question=question_text,
                            model_results=model_results,
                        )
                    )

            if total_correct == 0:
                all_fail_count += 1
                if len(all_fail_items) < MAX_ERROR_EXAMPLES:
                    all_fail_items.append(
                        ErrorAnalysisItem(
                            question_id=q_id,
                            question=question_text,
                            model_results=model_results,
                        )
                    )

            is_best_only = (n_models > 1 and row[best_idx] == 1 and total_correct == 1) or (
                n_models == 1 and row[0] == 1
            )
            if is_best_only:
                best_only_count += 1
                if len(best_only_items) < MAX_ERROR_EXAMPLES:
                    best_only_items.append(
                        ErrorAnalysisItem(
                            question_id=q_id,
                            question=question_text,
                            model_results=model_results,
                        )
                    )

        return ErrorAnalysis(
            disagree=ErrorAnalysisSection(count=disagree_count, examples=disagree_items),
            best_only=ErrorAnalysisSection(count=best_only_count, examples=best_only_items),
            all_fail=ErrorAnalysisSection(count=all_fail_count, examples=all_fail_items),
        )

    # ==================== Утилиты ====================

    @staticmethod
    def _load_predictions(path: Path) -> list[InferenceResult]:
        predictions: list[InferenceResult] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    predictions.append(InferenceResult(**data))
        return predictions

    @staticmethod
    def _load_benchmark(path: Path) -> list[BenchmarkItem]:
        with open(path, encoding="utf-8") as f:
            raw_data: list[dict[str, Any]] = json.load(f)

        items: list[BenchmarkItem] = []
        for i, entry in enumerate(raw_data):
            if isinstance(entry, dict):
                items.append(
                    BenchmarkItem(
                        id=f"q_{i:05d}",
                        question=entry.get("question", ""),
                        label=entry.get("label", "GEO"),
                    )
                )
            else:
                items.append(BenchmarkItem(id=f"q_{i:05d}", question=str(entry), label="GEO"))
        return items
