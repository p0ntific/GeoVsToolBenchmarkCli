"""Команда: Построить графики из отчёта групповой оценки."""

import json

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
from ml_benchmark.models.group_eval import GroupEvalReport
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import print_error, print_header, print_success, print_warning


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    print_header("Графики из отчёта групповой оценки")

    reports = artifacts.list_group_eval_reports()
    if not reports:
        print_warning("Нет отчётов групповой оценки. Сначала запустите 'Оценка группы моделей'.")
        return

    choices = [{"name": r["name"], "value": i} for i, r in enumerate(reports)]
    choices.append({"name": "Назад", "value": None})

    choice = inquirer.select(
        message="Выберите отчёт:",
        choices=choices,
    ).execute()

    if choice is None:
        return

    selected = reports[choice]
    report_path = selected["path"]
    report_name = selected["name"]

    with open(report_path, encoding="utf-8") as f:
        report_dict = json.load(f)

    report = GroupEvalReport.model_validate(report_dict)

    dataset_name = _extract_dataset_name(report_name)

    from ml_benchmark.core.plotter import ResultsVisualizer

    charts_dir = artifacts.get_charts_dir() / f"group_eval_{dataset_name}"
    charts_dir.mkdir(parents=True, exist_ok=True)

    visualizer = ResultsVisualizer(str(charts_dir))

    try:
        paths = visualizer.plot_group_comparison(report)
        print_success(f"Создано {len(paths)} графиков → {charts_dir}")
    except Exception as e:
        print_error(f"Ошибка при создании графиков: {e}")


def _extract_dataset_name(report_name: str) -> str:
    """Извлечь имя датасета из имени отчёта.

    Примеры:
        group_eval_benchmark-combined_2026-02-27_14-22 → benchmark-combined
        group_eval_2026-02-27_14-22 → unknown
    """
    prefix = "group_eval_"
    if not report_name.startswith(prefix):
        return "unknown"

    rest = report_name[len(prefix) :]

    parts = rest.split("_")
    if len(parts) >= 3 and len(parts[-2]) == 10 and "-" in parts[-2]:
        return "_".join(parts[:-2])

    return rest
