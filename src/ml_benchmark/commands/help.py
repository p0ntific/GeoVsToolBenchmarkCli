"""Команда 9: Помощь — описание всех команд и информация о проекте."""

from rich.panel import Panel
from rich.table import Table

from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    table = Table(
        title="Доступные команды",
        show_lines=True,
        border_style="cyan",
    )
    table.add_column("#", style="bold cyan", width=3)
    table.add_column("Команда", style="bold")
    table.add_column("Описание")

    commands = [
        ("1", "Сгенерировать данные", "Генерация benchmark, очеловечивание, разбиение на train/test"),
        ("2", "Загрузить свой train", "Указать путь к собственным train данным, валидация формата"),
        ("3", "Загрузить свой test", "Указать путь к собственным test данным, валидация формата"),
        ("4", "Управление моделями", "Список моделей, добавление/удаление fine-tuned моделей"),
        ("5", "Запустить тест", "Выбрать модель + версию, прогнать inference, оценить метрики"),
        ("6", "Построить графики", "Визуализация: confusion matrix, accuracy, сравнение экспериментов"),
        ("7", "Сформировать отчёт", "JSON-отчёт по всем завершённым этапам pipeline"),
        ("8", "Загрузить сохранение", "Продолжить прерванную генерацию или inference"),
    ]

    for num, name, desc in commands:
        table.add_row(num, name, desc)

    console.print(table)

    console.print(
        Panel.fit(
            f"[bold]ML Benchmark[/] — GEO vs TAG Classification Pipeline\n\n"
            f"Провайдер: [accent]{settings.api_provider}[/]\n"
            f"Модель:    [accent]{settings.model}[/]\n"
            f"Артефакты: [dim]{settings.artifacts_dir}[/]\n"
            f"Версия:    1.0.0",
            title="О проекте",
            border_style="magenta",
        )
    )
