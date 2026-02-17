"""Визуализация результатов и графики для всех этапов pipeline.

Объединяет логику из visualizer.py и pipeline_plots.py.
"""

import json
from pathlib import Path
from typing import Any

# Опциональный импорт matplotlib
try:
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")  # Для работы без GUI
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib не установлен, визуализация недоступна")

try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


class ResultsVisualizer:
    """Визуализатор результатов экспериментов.

    Генерирует графики для диплома:
    - Сравнение accuracy между экспериментами
    - Confusion matrix (heatmap)
    - Per-class metrics
    - Accuracy по городам
    - Распределение ошибок

    Пример:
        visualizer = ResultsVisualizer("reports/figures/")
        visualizer.plot_comparison({"baseline": metrics1, "tuned": metrics2})
    """

    def __init__(self, output_dir: str = "reports/figures"):
        """Инициализация визуализатора.

        Args:
            output_dir: Директория для сохранения графиков
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if HAS_SEABORN:
            sns.set_style("whitegrid")
            sns.set_palette("husl")

    def _check_matplotlib(self) -> None:
        """Проверить доступность matplotlib."""
        if not HAS_MATPLOTLIB:
            raise RuntimeError("matplotlib не установлен. Установите: pip install matplotlib")

    def plot_accuracy_comparison(
        self,
        experiment_metrics: dict[str, dict[str, Any]],
        filename: str = "accuracy_comparison.png",
    ) -> str:
        """Построить график сравнения accuracy.

        Args:
            experiment_metrics: Словарь {experiment_id: metrics_dict}
            filename: Имя файла для сохранения

        Returns:
            Путь к сохранённому файлу
        """
        self._check_matplotlib()

        experiments = list(experiment_metrics.keys())
        accuracies = [m.get("accuracy", 0) for m in experiment_metrics.values()]

        _fig, ax = plt.subplots(figsize=(10, 6))

        colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"][: len(experiments)]
        bars = ax.bar(experiments, accuracies, color=colors, edgecolor="black", linewidth=1.2)

        # Добавить значения над барами
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.annotate(
                f"{acc:.2%}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )

        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title("Сравнение Accuracy экспериментов", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.1)

        plt.tight_layout()

        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def plot_confusion_matrix(
        self,
        confusion_matrix: dict[str, Any],
        experiment_id: str,
        filename: str | None = None,
    ) -> str:
        """Построить heatmap матрицы ошибок.

        Args:
            confusion_matrix: Словарь с labels и matrix
            experiment_id: ID эксперимента для заголовка
            filename: Имя файла (по умолчанию confusion_matrix_{exp_id}.png)

        Returns:
            Путь к файлу
        """
        self._check_matplotlib()

        labels = confusion_matrix.get("labels", [])
        matrix = confusion_matrix.get("matrix", [])

        if not labels or not matrix:
            raise ValueError("Пустая матрица ошибок")

        _fig, ax = plt.subplots(figsize=(10, 8))

        if HAS_SEABORN:
            sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        else:
            im = ax.imshow(matrix, cmap="Blues")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)

            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, matrix[i][j], ha="center", va="center")

            plt.colorbar(im, ax=ax)

        ax.set_xlabel("Предсказано", fontsize=12)
        ax.set_ylabel("Фактически", fontsize=12)
        ax.set_title(f"Матрица ошибок: {experiment_id}", fontsize=14, fontweight="bold")

        plt.tight_layout()

        filename = filename or f"confusion_matrix_{experiment_id}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def plot_per_class_metrics(
        self,
        class_metrics: dict[str, dict[str, Any]],
        experiment_id: str,
        filename: str | None = None,
    ) -> str:
        """Построить график precision/recall/F1 по классам.

        Args:
            class_metrics: Метрики по классам
            experiment_id: ID эксперимента
            filename: Имя файла

        Returns:
            Путь к файлу
        """
        self._check_matplotlib()

        classes = list(class_metrics.keys())
        precision = [m.get("precision", 0) for m in class_metrics.values()]
        recall = [m.get("recall", 0) for m in class_metrics.values()]
        f1 = [m.get("f1_score", 0) for m in class_metrics.values()]

        x = range(len(classes))
        width = 0.25

        _fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar([i - width for i in x], precision, width, label="Precision", color="#3498db")
        ax.bar(x, recall, width, label="Recall", color="#2ecc71")
        ax.bar([i + width for i in x], f1, width, label="F1", color="#e74c3c")

        ax.set_ylabel("Значение", fontsize=12)
        ax.set_title(f"Метрики по классам: {experiment_id}", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.legend()
        ax.set_ylim(0, 1.1)

        plt.tight_layout()

        filename = filename or f"per_class_metrics_{experiment_id}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def plot_accuracy_by_city(
        self,
        accuracy_by_city: dict[str, float],
        experiment_id: str,
        filename: str | None = None,
    ) -> str:
        """Построить график accuracy по городам.

        Args:
            accuracy_by_city: Accuracy по городам
            experiment_id: ID эксперимента
            filename: Имя файла

        Returns:
            Путь к файлу
        """
        self._check_matplotlib()

        cities = list(accuracy_by_city.keys())
        accuracies = list(accuracy_by_city.values())

        # Сортировка по accuracy
        sorted_pairs = sorted(zip(cities, accuracies), key=lambda x: x[1], reverse=True)
        cities = [p[0] for p in sorted_pairs]
        accuracies = [p[1] for p in sorted_pairs]

        _fig, ax = plt.subplots(figsize=(12, 6))

        colors = ["#2ecc71" if a >= 0.8 else "#f39c12" if a >= 0.6 else "#e74c3c" for a in accuracies]
        bars = ax.barh(cities, accuracies, color=colors, edgecolor="black", linewidth=0.5)

        ax.set_xlabel("Accuracy", fontsize=12)
        ax.set_title(f"Accuracy по городам: {experiment_id}", fontsize=14, fontweight="bold")
        ax.set_xlim(0, 1.1)

        for bar, acc in zip(bars, accuracies):
            width = bar.get_width()
            ax.annotate(
                f"{acc:.2%}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=10,
            )

        plt.tight_layout()

        filename = filename or f"accuracy_by_city_{experiment_id}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def plot_error_distribution(
        self,
        error_by_type: dict[str, int],
        experiment_id: str,
        filename: str | None = None,
        top_n: int = 10,
    ) -> str:
        """Построить график распределения ошибок.

        Args:
            error_by_type: Количество ошибок по типам
            experiment_id: ID эксперимента
            filename: Имя файла
            top_n: Топ-N типов ошибок

        Returns:
            Путь к файлу
        """
        self._check_matplotlib()

        # Сортировка и выбор топ-N
        sorted_errors = sorted(error_by_type.items(), key=lambda x: x[1], reverse=True)[:top_n]

        types = [e[0] for e in sorted_errors]
        counts = [e[1] for e in sorted_errors]

        _fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.barh(types, counts, color="#e74c3c", edgecolor="black", linewidth=0.5)

        ax.set_xlabel("Количество ошибок", fontsize=12)
        ax.set_title(f"Распределение ошибок: {experiment_id}", fontsize=14, fontweight="bold")

        for bar, count in zip(bars, counts):
            width = bar.get_width()
            ax.annotate(
                f"{count}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=10,
            )

        plt.tight_layout()

        filename = filename or f"error_distribution_{experiment_id}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def plot_improvement(
        self,
        baseline_metrics: dict[str, Any],
        tuned_metrics: dict[str, Any],
        filename: str = "improvement_comparison.png",
    ) -> str:
        """Построить график улучшения от дообучения.

        Args:
            baseline_metrics: Метрики baseline
            tuned_metrics: Метрики дообученной модели
            filename: Имя файла

        Returns:
            Путь к файлу
        """
        self._check_matplotlib()

        metrics = ["accuracy", "macro_f1", "weighted_f1"]
        labels = ["Accuracy", "Macro F1", "Weighted F1"]

        baseline_values = [baseline_metrics.get(m, 0) for m in metrics]
        tuned_values = [tuned_metrics.get(m, 0) for m in metrics]

        x = range(len(metrics))
        width = 0.35

        _fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar([i - width / 2 for i in x], baseline_values, width, label="Baseline", color="#3498db")
        ax.bar([i + width / 2 for i in x], tuned_values, width, label="Дообученная", color="#2ecc71")

        ax.set_ylabel("Значение", fontsize=12)
        ax.set_title("Сравнение Baseline и дообученной модели", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim(0, 1.1)

        # Добавить значения и дельту
        for i, (b, t) in enumerate(zip(baseline_values, tuned_values)):
            delta = t - b
            color = "#2ecc71" if delta > 0 else "#e74c3c"
            ax.annotate(
                f"{delta:+.2%}", xy=(i, max(b, t) + 0.05), ha="center", fontsize=10, fontweight="bold", color=color
            )

        plt.tight_layout()

        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён график: {filepath}")
        return str(filepath)

    def generate_all_plots(
        self,
        experiment_id: str,
        metrics: dict[str, Any],
    ) -> list[str]:
        """Сгенерировать все графики для эксперимента.

        Args:
            experiment_id: ID эксперимента
            metrics: Полный словарь метрик

        Returns:
            Список путей к созданным файлам
        """
        artifacts: list[str] = []

        try:
            # Confusion matrix
            if metrics.get("confusion_matrix"):
                path = self.plot_confusion_matrix(metrics["confusion_matrix"], experiment_id)
                artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания confusion matrix: {e}")

        try:
            # Per-class metrics
            if metrics.get("class_metrics"):
                path = self.plot_per_class_metrics(metrics["class_metrics"], experiment_id)
                artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания per-class metrics: {e}")

        try:
            # Accuracy by city
            if metrics.get("accuracy_by_city"):
                path = self.plot_accuracy_by_city(metrics["accuracy_by_city"], experiment_id)
                artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания accuracy by city: {e}")

        try:
            # Error distribution
            if metrics.get("error_by_type"):
                path = self.plot_error_distribution(metrics["error_by_type"], experiment_id)
                artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания error distribution: {e}")

        print(f"Создано {len(artifacts)} графиков для {experiment_id}")
        return artifacts


class PipelinePlots:
    """Генератор графиков для всех этапов pipeline.

    Графики для дипломной работы:
    - Распределение GEO/TAG в датасете
    - Производительность генерации
    - Качество очеловечивания
    - Результаты split
    - Скорость inference
    - Метрики классификации
    - Сравнение экспериментов
    """

    def __init__(self, output_dir: str = "reports/figures"):
        """Инициализация.

        Args:
            output_dir: Директория для сохранения графиков
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if HAS_SEABORN:
            sns.set_style("whitegrid")
            sns.set_palette("husl")

        if HAS_MATPLOTLIB:
            plt.rcParams["font.size"] = 11
            plt.rcParams["axes.titlesize"] = 14
            plt.rcParams["axes.labelsize"] = 12
            plt.rcParams["figure.titlesize"] = 16

    def _check_matplotlib(self) -> None:
        if not HAS_MATPLOTLIB:
            raise RuntimeError("matplotlib не установлен")

    # ==================== BENCHMARK STAGE ====================

    def plot_benchmark_distribution(
        self,
        geo_count: int,
        tag_count: int,
        filename: str = "benchmark_distribution.png",
    ) -> str:
        """Круговая диаграмма распределения GEO/TAG."""
        self._check_matplotlib()

        _fig, ax = plt.subplots(figsize=(8, 8))

        sizes = [geo_count, tag_count]
        labels = [f"GEO\n{geo_count}", f"TAG\n{tag_count}"]
        colors = ["#3498db", "#e74c3c"]
        explode = (0.02, 0.02)

        ax.pie(
            sizes,
            explode=explode,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            shadow=True,
            startangle=90,
            textprops={"fontsize": 14, "fontweight": "bold"},
        )

        ax.set_title("Распределение классов в бенчмарке", fontweight="bold", fontsize=16)

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    def plot_generation_speed(
        self,
        stats_file: str,
        filename: str = "generation_speed.png",
    ) -> str:
        """График скорости генерации по времени."""
        self._check_matplotlib()

        stats = self._load_stats(stats_file)
        if not stats:
            raise ValueError(f"Нет данных в {stats_file}")

        totals = [s.get("total", 0) for s in stats]
        durations = [s.get("duration_sec", 1) for s in stats]
        speeds = [t / d if d > 0 else 0 for t, d in zip(totals, durations)]

        _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # График количества примеров
        ax1.bar(range(len(totals)), totals, color="#3498db", edgecolor="black")
        ax1.set_xlabel("Запуск генерации")
        ax1.set_ylabel("Количество примеров")
        ax1.set_title("Количество сгенерированных примеров")

        # График скорости
        ax2.bar(range(len(speeds)), speeds, color="#2ecc71", edgecolor="black")
        ax2.set_xlabel("Запуск генерации")
        ax2.set_ylabel("Примеров в секунду")
        ax2.set_title("Скорость генерации")

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== HUMANIZE STAGE ====================

    def plot_humanize_quality(
        self,
        total: int,
        changed: int,
        filename: str = "humanize_quality.png",
    ) -> str:
        """График качества очеловечивания."""
        self._check_matplotlib()

        _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Pie chart
        unchanged = total - changed
        sizes = [changed, unchanged]
        labels = [f"Изменено\n{changed}", f"Без изменений\n{unchanged}"]
        colors = ["#2ecc71", "#bdc3c7"]

        ax1.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            shadow=True,
            startangle=90,
            textprops={"fontsize": 12},
        )
        ax1.set_title("Результаты очеловечивания", fontweight="bold")

        # Bar chart
        ax2.bar(
            ["Всего", "Изменено", "Без изменений"],
            [total, changed, unchanged],
            color=["#3498db", "#2ecc71", "#bdc3c7"],
            edgecolor="black",
        )
        ax2.set_ylabel("Количество примеров")
        ax2.set_title("Статистика очеловечивания", fontweight="bold")

        for i, v in enumerate([total, changed, unchanged]):
            ax2.text(i, v + total * 0.02, str(v), ha="center", fontweight="bold")

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== PREPARE STAGE ====================

    def plot_data_split(
        self,
        train_count: int,
        test_count: int,
        train_geo: int = 0,
        train_tag: int = 0,
        test_geo: int = 0,
        test_tag: int = 0,
        filename: str = "data_split.png",
    ) -> str:
        """График разбиения данных train/test."""
        self._check_matplotlib()

        _fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. Общее разбиение
        ax1 = axes[0]
        sizes = [train_count, test_count]
        labels = [f"Train\n{train_count}", f"Test\n{test_count}"]
        colors = ["#3498db", "#e74c3c"]
        ax1.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            shadow=True,
            startangle=90,
            textprops={"fontsize": 12},
        )
        ax1.set_title("Разбиение Train/Test", fontweight="bold")

        # 2. Train distribution
        ax2 = axes[1]
        if train_geo > 0 or train_tag > 0:
            ax2.bar(["GEO", "TAG"], [train_geo, train_tag], color=["#3498db", "#e74c3c"], edgecolor="black")
            ax2.set_title(f"Train ({train_count})", fontweight="bold")
            ax2.set_ylabel("Количество")
            for i, v in enumerate([train_geo, train_tag]):
                ax2.text(i, v + train_count * 0.02, str(v), ha="center", fontweight="bold")
        else:
            ax2.text(0.5, 0.5, "Нет данных о labels", ha="center", va="center")
            ax2.set_title("Train", fontweight="bold")

        # 3. Test distribution
        ax3 = axes[2]
        if test_geo > 0 or test_tag > 0:
            ax3.bar(["GEO", "TAG"], [test_geo, test_tag], color=["#3498db", "#e74c3c"], edgecolor="black")
            ax3.set_title(f"Test ({test_count})", fontweight="bold")
            ax3.set_ylabel("Количество")
            for i, v in enumerate([test_geo, test_tag]):
                ax3.text(i, v + test_count * 0.02, str(v), ha="center", fontweight="bold")
        else:
            ax3.text(0.5, 0.5, "Нет данных о labels", ha="center", va="center")
            ax3.set_title("Test", fontweight="bold")

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== INFERENCE STAGE ====================

    def plot_inference_results(
        self,
        experiments: dict[str, dict[str, Any]],
        filename: str = "inference_results.png",
    ) -> str:
        """График результатов inference по экспериментам."""
        self._check_matplotlib()

        exp_names = list(experiments.keys())
        success_rates: list[float] = []
        durations: list[float] = []
        speeds: list[float] = []

        for exp in experiments.values():
            total = exp.get("total", 1)
            success = exp.get("success", 0)
            duration = exp.get("duration_sec", 1)

            success_rates.append(success / total if total > 0 else 0)
            durations.append(duration)
            speeds.append(total / duration if duration > 0 else 0)

        _fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Success rate
        ax1 = axes[0]
        bars = ax1.bar(exp_names, success_rates, color="#2ecc71", edgecolor="black")
        ax1.set_ylabel("Success Rate")
        ax1.set_title("Успешность Inference", fontweight="bold")
        ax1.set_ylim(0, 1.1)
        for bar, rate in zip(bars, success_rates):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{rate:.1%}",
                ha="center",
                fontweight="bold",
            )

        # Duration
        ax2 = axes[1]
        bars = ax2.bar(exp_names, durations, color="#3498db", edgecolor="black")
        ax2.set_ylabel("Время (сек)")
        ax2.set_title("Длительность Inference", fontweight="bold")
        for bar, dur in zip(bars, durations):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(durations) * 0.02,
                f"{dur:.0f}s",
                ha="center",
                fontweight="bold",
            )

        # Speed
        ax3 = axes[2]
        bars = ax3.bar(exp_names, speeds, color="#f39c12", edgecolor="black")
        ax3.set_ylabel("Вопросов/сек")
        ax3.set_title("Скорость Inference", fontweight="bold")
        for bar, spd in zip(bars, speeds):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(speeds) * 0.02,
                f"{spd:.2f}",
                ha="center",
                fontweight="bold",
            )

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== EVALUATE STAGE ====================

    def plot_classification_metrics(
        self,
        metrics: dict[str, Any],
        experiment: str,
        filename: str | None = None,
    ) -> str:
        """Детальные метрики классификации."""
        self._check_matplotlib()

        _fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Accuracy gauge
        ax1 = axes[0, 0]
        accuracy = metrics.get("accuracy", 0)
        ax1.pie([accuracy, 1 - accuracy], colors=["#2ecc71", "#e0e0e0"], startangle=90, counterclock=False)
        circle = plt.Circle((0, 0), 0.7, fc="white")
        ax1.add_patch(circle)
        ax1.text(0, 0, f"{accuracy:.1%}", ha="center", va="center", fontsize=28, fontweight="bold")
        ax1.set_title("Accuracy", fontweight="bold", fontsize=14)

        # 2. Precision/Recall/F1 by class
        ax2 = axes[0, 1]
        class_metrics = metrics.get("class_metrics", {})
        if class_metrics:
            classes = list(class_metrics.keys())
            precision = [class_metrics[c].get("precision", 0) for c in classes]
            recall = [class_metrics[c].get("recall", 0) for c in classes]
            f1 = [class_metrics[c].get("f1_score", 0) for c in classes]

            x = range(len(classes))
            width = 0.25
            ax2.bar([i - width for i in x], precision, width, label="Precision", color="#3498db")
            ax2.bar(x, recall, width, label="Recall", color="#2ecc71")
            ax2.bar([i + width for i in x], f1, width, label="F1", color="#e74c3c")
            ax2.set_xticks(x)
            ax2.set_xticklabels(classes)
            ax2.set_ylabel("Значение")
            ax2.set_ylim(0, 1.1)
            ax2.legend()
        ax2.set_title("Метрики по классам", fontweight="bold", fontsize=14)

        # 3. Confusion matrix
        ax3 = axes[1, 0]
        confusion = metrics.get("confusion_matrix", {})
        if confusion.get("matrix") and confusion.get("labels"):
            matrix = confusion["matrix"]
            cm_labels = confusion["labels"]

            if HAS_SEABORN:
                sns.heatmap(
                    matrix, annot=True, fmt="d", cmap="Blues", xticklabels=cm_labels, yticklabels=cm_labels, ax=ax3
                )
            else:
                ax3.imshow(matrix, cmap="Blues")
                ax3.set_xticks(range(len(cm_labels)))
                ax3.set_yticks(range(len(cm_labels)))
                ax3.set_xticklabels(cm_labels)
                ax3.set_yticklabels(cm_labels)
                for i in range(len(cm_labels)):
                    for j in range(len(cm_labels)):
                        ax3.text(j, i, matrix[i][j], ha="center", va="center")
            ax3.set_xlabel("Предсказано")
            ax3.set_ylabel("Фактически")
        ax3.set_title("Матрица ошибок", fontweight="bold", fontsize=14)

        # 4. Summary metrics
        ax4 = axes[1, 1]
        summary_data = [
            ("Accuracy", metrics.get("accuracy", 0)),
            ("Macro F1", metrics.get("macro_f1", 0)),
            ("Weighted F1", metrics.get("weighted_f1", 0)),
            ("Correct", metrics.get("correct", 0)),
            ("Incorrect", metrics.get("incorrect", 0)),
        ]
        y_pos = range(len(summary_data))
        values = [d[1] for d in summary_data]
        s_labels = [d[0] for d in summary_data]

        colors = ["#2ecc71" if v >= 0.8 else "#f39c12" if v >= 0.5 else "#e74c3c" for v in values[:3]] + [
            "#3498db",
            "#e74c3c",
        ]

        bars = ax4.barh(y_pos, values, color=colors, edgecolor="black")
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(s_labels)
        ax4.set_title("Сводные метрики", fontweight="bold", fontsize=14)

        for bar, val in zip(bars, values):
            w = bar.get_width()
            if isinstance(val, float) and val <= 1:
                ax4.text(w + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2%}", va="center", fontweight="bold")
            else:
                ax4.text(w + 0.02, bar.get_y() + bar.get_height() / 2, f"{val}", va="center", fontweight="bold")

        plt.suptitle(f"Результаты оценки: {experiment}", fontsize=16, fontweight="bold")
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        filename = filename or f"classification_metrics_{experiment}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== COMPARISON ====================

    def plot_experiments_comparison(
        self,
        experiments: dict[str, dict[str, Any]],
        filename: str = "experiments_comparison.png",
    ) -> str:
        """Сравнение нескольких экспериментов."""
        self._check_matplotlib()

        exp_names = list(experiments.keys())

        _fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. Accuracy comparison
        ax1 = axes[0]
        accuracies = [exp.get("accuracy", 0) for exp in experiments.values()]
        colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"][: len(exp_names)]
        bars = ax1.bar(exp_names, accuracies, color=colors, edgecolor="black")
        ax1.set_ylabel("Accuracy")
        ax1.set_title("Сравнение Accuracy", fontweight="bold")
        ax1.set_ylim(0, 1.1)
        for bar, acc in zip(bars, accuracies):
            ax1.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{acc:.2%}", ha="center", fontweight="bold"
            )

        # 2. F1 comparison
        ax2 = axes[1]
        f1_scores = [exp.get("macro_f1", 0) for exp in experiments.values()]
        bars = ax2.bar(exp_names, f1_scores, color=colors, edgecolor="black")
        ax2.set_ylabel("Macro F1")
        ax2.set_title("Сравнение Macro F1", fontweight="bold")
        ax2.set_ylim(0, 1.1)
        for bar, f1 in zip(bars, f1_scores):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{f1:.2%}", ha="center", fontweight="bold"
            )

        # 3. Improvement if baseline exists
        ax3 = axes[2]
        if "baseline" in experiments and len(experiments) > 1:
            baseline_acc = experiments["baseline"].get("accuracy", 0)
            improvements: list[float] = []
            imp_labels: list[str] = []
            for name, exp in experiments.items():
                if name != "baseline":
                    acc = exp.get("accuracy", 0)
                    improvement = acc - baseline_acc
                    improvements.append(improvement)
                    imp_labels.append(name)

            colors_imp = ["#2ecc71" if i >= 0 else "#e74c3c" for i in improvements]
            bars = ax3.bar(imp_labels, improvements, color=colors_imp, edgecolor="black")
            ax3.set_ylabel("Изменение Accuracy")
            ax3.set_title("Улучшение относительно Baseline", fontweight="bold")
            ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
            for bar, imp in zip(bars, improvements):
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01 if imp >= 0 else bar.get_height() - 0.03,
                    f"{imp:+.2%}",
                    ha="center",
                    fontweight="bold",
                )
        else:
            ax3.text(0.5, 0.5, "Нужен baseline для сравнения", ha="center", va="center", fontsize=12)
            ax3.set_title("Улучшение", fontweight="bold")

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    # ==================== PIPELINE OVERVIEW ====================

    def plot_pipeline_summary(
        self,
        stats_dir: str,
        filename: str = "pipeline_summary.png",
    ) -> str:
        """Сводный график всего pipeline."""
        self._check_matplotlib()

        stats_path = Path(stats_dir)

        # Собираем данные из всех stats файлов
        stages_data: dict[str, dict[str, Any]] = {}
        for stage in ["benchmark", "humanize", "prepare", "inference", "evaluate"]:
            stats_file = stats_path / f"{stage}_stats.jsonl"
            if stats_file.exists():
                stats = self._load_stats(str(stats_file))
                if stats:
                    stages_data[stage] = stats[-1]  # Последний запуск

        if not stages_data:
            raise ValueError(f"Нет данных в {stats_dir}")

        _fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Duration by stage
        ax1 = axes[0, 0]
        stages = list(stages_data.keys())
        durations = [stages_data[s].get("duration_sec", 0) for s in stages]
        colors = ["#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#e74c3c"][: len(stages)]
        bars = ax1.bar(stages, durations, color=colors, edgecolor="black")
        ax1.set_ylabel("Время (сек)")
        ax1.set_title("Длительность этапов", fontweight="bold")
        for bar, dur in zip(bars, durations):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(durations) * 0.02,
                f"{dur:.1f}s",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )

        # 2. Data flow
        ax2 = axes[0, 1]
        flow_data: list[int] = []
        flow_labels: list[str] = []
        if "benchmark" in stages_data:
            flow_data.append(stages_data["benchmark"].get("total", 0))
            flow_labels.append("Benchmark")
        if "humanize" in stages_data:
            flow_data.append(stages_data["humanize"].get("total", 0))
            flow_labels.append("Humanized")
        if "prepare" in stages_data:
            flow_data.append(stages_data["prepare"].get("train_count", 0))
            flow_labels.append("Train")
            flow_data.append(stages_data["prepare"].get("test_count", 0))
            flow_labels.append("Test")

        if flow_data:
            ax2.bar(flow_labels, flow_data, color="#3498db", edgecolor="black")
            ax2.set_ylabel("Количество примеров")
            ax2.set_title("Поток данных", fontweight="bold")
            for i, v in enumerate(flow_data):
                ax2.text(i, v + max(flow_data) * 0.02, str(v), ha="center", fontweight="bold")

        # 3. GEO/TAG distribution
        ax3 = axes[1, 0]
        if "benchmark" in stages_data:
            geo = stages_data["benchmark"].get("geo", 0)
            tag = stages_data["benchmark"].get("tag", 0)
            if geo + tag > 0:
                ax3.pie(
                    [geo, tag],
                    labels=[f"GEO ({geo})", f"TAG ({tag})"],
                    colors=["#3498db", "#e74c3c"],
                    autopct="%1.1f%%",
                    shadow=True,
                    startangle=90,
                )
        ax3.set_title("Распределение классов", fontweight="bold")

        # 4. Final metrics
        ax4 = axes[1, 1]
        if "evaluate" in stages_data:
            eval_data = stages_data["evaluate"]
            eval_metrics = [
                ("Accuracy", eval_data.get("accuracy", 0)),
                ("Macro F1", eval_data.get("macro_f1", 0)),
                ("Correct", eval_data.get("correct", 0)),
                ("Total", eval_data.get("total", 0)),
            ]
            y_pos = range(len(eval_metrics))
            values = [m[1] for m in eval_metrics]
            m_labels = [m[0] for m in eval_metrics]

            bars = ax4.barh(y_pos, values, color="#2ecc71", edgecolor="black")
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(m_labels)
            ax4.set_title("Итоговые метрики", fontweight="bold")

        plt.suptitle("Pipeline Summary", fontsize=16, fontweight="bold")
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Сохранён: {filepath}")
        return str(filepath)

    def _load_stats(self, stats_file: str) -> list[dict[str, Any]]:
        """Загрузить статистику из JSONL файла."""
        stats: list[dict[str, Any]] = []
        path = Path(stats_file)
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        stats.append(json.loads(line))
        return stats

    def generate_all_from_stats(self, stats_dir: str) -> list[str]:
        """Сгенерировать все графики из директории статистики."""
        stats_path = Path(stats_dir)
        artifacts: list[str] = []

        try:
            # Benchmark
            benchmark_stats = stats_path / "benchmark_stats.jsonl"
            if benchmark_stats.exists():
                stats = self._load_stats(str(benchmark_stats))
                if stats:
                    latest = stats[-1]
                    path = self.plot_benchmark_distribution(latest.get("geo", 0), latest.get("tag", 0))
                    artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания benchmark plot: {e}")

        try:
            # Humanize
            humanize_stats = stats_path / "humanize_stats.jsonl"
            if humanize_stats.exists():
                stats = self._load_stats(str(humanize_stats))
                if stats:
                    latest = stats[-1]
                    path = self.plot_humanize_quality(latest.get("total", 0), latest.get("changed", 0))
                    artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания humanize plot: {e}")

        try:
            # Prepare
            prepare_stats = stats_path / "prepare_stats.jsonl"
            if prepare_stats.exists():
                stats = self._load_stats(str(prepare_stats))
                if stats:
                    latest = stats[-1]
                    path = self.plot_data_split(
                        latest.get("train_count", 0),
                        latest.get("test_count", 0),
                        latest.get("train_geo", 0),
                        latest.get("train_tag", 0),
                        latest.get("test_geo", 0),
                        latest.get("test_tag", 0),
                    )
                    artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания prepare plot: {e}")

        try:
            # Pipeline summary
            path = self.plot_pipeline_summary(stats_dir)
            artifacts.append(path)
        except Exception as e:
            print(f"Ошибка создания pipeline summary: {e}")

        print(f"Создано {len(artifacts)} графиков из {stats_dir}")
        return artifacts
