"""Команда 7: Сформировать отчёт."""

import json

from rich.panel import Panel
from rich.syntax import Syntax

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
    print_header("Формирование отчёта")

    from ml_benchmark.core.reporter import Reporter

    reporter = Reporter(artifacts=artifacts, registry=registry)
    report = reporter.generate()

    if not report["models"] and not report["experiments"]:
        print_warning("Нет данных для отчёта. Сначала добавьте модели и запустите тесты.")
        return

    # Сохранение
    report_path = artifacts.save_report(report)

    # Вывод в консоль
    json_str = json.dumps(report, ensure_ascii=False, indent=2)

    # Показываем сокращённую версию если слишком большой
    if len(json_str) > 3000:
        summary = {
            "generated_at": report["generated_at"],
            "models_count": len(report["models"]),
            "datasets_count": len(report["datasets"]),
            "experiments_count": len(report["experiments"]),
            "comparison": report.get("comparison", {}),
        }
        json_str = json.dumps(summary, ensure_ascii=False, indent=2)
        console.print(
            Panel(
                Syntax(json_str, "json", theme="monokai"),
                title="Сводка отчёта",
                border_style="cyan",
            )
        )
    else:
        console.print(
            Panel(
                Syntax(json_str, "json", theme="monokai"),
                title="Отчёт",
                border_style="cyan",
            )
        )

    print_success(f"Отчёт сохранён: {report_path}")
