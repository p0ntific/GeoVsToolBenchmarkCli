"""Команда 6: Построить графики."""

import json

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, print_header, print_success, print_warning


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    print_header("Построение графиков")

    # Собираем доступные эксперименты с оценками
    available = artifacts.list_all_evaluations()

    if not available:
        print_warning("Нет результатов оценки. Сначала запустите тест (пункт 5).")
        return

    # Выбор экспериментов
    choices = [{"name": a["label"], "value": i} for i, a in enumerate(available)]
    if len(available) > 1:
        choices.insert(0, {"name": "Все", "value": "__all__"})
    choices.append({"name": "Назад", "value": None})

    choice = inquirer.select(
        message="Построить графики для:",
        choices=choices,
    ).execute()

    if choice is None:
        return

    if choice == "__all__":
        selected = available
    else:
        selected = [available[choice]]

    from ml_benchmark.core.plotter import ResultsVisualizer

    base_charts_dir = artifacts.get_charts_dir()
    all_generated = []

    for sel in selected:
        # Подпапка: charts/{model}--{dataset}--{timestamp}/
        folder_name = f"{sel['model']}--{sel['dataset']}--{sel['timestamp']}"
        exp_charts_dir = base_charts_dir / folder_name
        exp_charts_dir.mkdir(parents=True, exist_ok=True)

        visualizer = ResultsVisualizer(str(exp_charts_dir))

        with open(sel["eval_path"], "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        metrics = eval_data.get("metrics", eval_data)
        experiment_id = f"{sel['model']}__{sel['dataset']}"
        generated = visualizer.generate_all_plots(experiment_id, metrics)
        all_generated.extend(generated)
        print_success(f"{sel['label']}: создано {len(generated)} графиков → {exp_charts_dir}")

    # Сравнительный график если выбрано несколько
    if len(selected) > 1:
        comparison_dir = base_charts_dir / "comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        visualizer = ResultsVisualizer(str(comparison_dir))

        all_metrics = {}
        for sel in selected:
            with open(sel["eval_path"], "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            all_metrics[sel["label"]] = eval_data.get("metrics", eval_data)

        path = visualizer.plot_accuracy_comparison(all_metrics)
        all_generated.append(path)
        print_success(f"Сравнительный график → {comparison_dir}")

    console.print(f"\n[info]Всего создано {len(all_generated)} графиков[/]")
