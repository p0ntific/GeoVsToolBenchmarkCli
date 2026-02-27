"""Главный цикл интерактивного меню ML Benchmark."""

import sys
from pathlib import Path

from InquirerPy import inquirer

from ml_benchmark.commands import (
    convert,
    generate,
    group_eval,
    group_plots,
    help,
    models,
    plots,
    report,
    run,
    saves,
    upload,
)
from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, make_status_table, print_error

MENU_CHOICES = [
    {"name": "1. Сгенерировать датасет", "value": "generate"},
    {"name": "2. Загрузить датасет", "value": "upload"},
    {"name": "3. Конвертировать датасет → JSONL", "value": "convert"},
    {"name": "4. Управление моделями", "value": "models"},
    {"name": "5. Запустить тест", "value": "run"},
    {"name": "6. Оценка группы моделей", "value": "group_eval"},
    {"name": "7. Построить графики", "value": "plots"},
    {"name": "8. Графики из отчёта группы", "value": "group_plots"},
    {"name": "9. Сформировать отчёт", "value": "report"},
    {"name": "10. Загрузить сохранение", "value": "saves"},
    {"name": "11. Помощь", "value": "help"},
    {"name": "Выход", "value": "exit"},
]

COMMAND_MAP = {
    "generate": generate.execute,
    "upload": upload.execute,
    "convert": convert.execute,
    "models": models.execute,
    "run": run.execute,
    "group_eval": group_eval.execute,
    "plots": plots.execute,
    "group_plots": group_plots.execute,
    "report": report.execute,
    "saves": saves.execute,
    "help": help.execute,
}


def _find_project_root() -> Path:
    """Найти корень проекта (где лежит pyproject.toml).

    Ищет в следующем порядке:
    1. От расположения пакета (src/ml_benchmark/ → ../.. → ml_benchmark/)
    2. От текущей директории вверх
    """
    # От расположения пакета
    pkg_dir = Path(__file__).resolve().parent  # src/ml_benchmark/
    for ancestor in [pkg_dir.parent.parent, pkg_dir.parent]:
        if (ancestor / "pyproject.toml").exists():
            return ancestor

    # От CWD вверх
    cwd = Path.cwd().resolve()
    for d in [cwd, *cwd.parents]:
        if (d / "pyproject.toml").exists() and (d / "configs").exists():
            return d
        if d == d.parent:
            break

    # Fallback: CWD
    return cwd


class App:
    """Главное приложение ML Benchmark."""

    def __init__(self, config_path: str = "configs/default.yaml"):
        base_dir = _find_project_root()
        full_config = base_dir / config_path

        self.settings = Settings(str(full_config) if full_config.exists() else config_path)
        self.settings._base_dir = base_dir

        self.artifacts = ArtifactsManager(self.settings.artifacts_dir)
        self.saves_mgr = SavesManager(self.settings.saves_dir)
        self.registry = ModelsRegistry(self.settings.configs_dir / "models.yaml")

        self._validate_startup()

    def _validate_startup(self) -> None:
        """Проверить наличие обязательных файлов при старте."""
        from ml_benchmark.utils.console import print_error

        errors = []
        configs_dir = self.settings.configs_dir

        if not (configs_dir / "models.yaml").exists():
            errors.append("Не найден configs/models.yaml (см. models.yaml.example)")

        if not (configs_dir / "prompts.json").exists():
            errors.append("Не найден configs/prompts.json — создайте файл с промптами")
        else:
            try:
                prompts = self.settings.list_prompts()
                if not prompts:
                    errors.append("configs/prompts.json пуст — добавьте хотя бы один промпт")
            except Exception:
                errors.append("configs/prompts.json — ошибка чтения файла")

        if errors:
            console.print()
            for err in errors:
                print_error(err)
            console.print()
            sys.exit(1)

    def run(self) -> None:
        """Главный цикл меню."""
        while True:
            try:
                self._show_status()

                choice = inquirer.select(
                    message="Выберите действие:",
                    choices=MENU_CHOICES,
                    pointer=">",
                ).execute()

                if choice == "exit":
                    console.print("[success]До свидания![/]")
                    break

                handler = COMMAND_MAP[choice]
                handler(
                    settings=self.settings,
                    artifacts=self.artifacts,
                    registry=self.registry,
                    saves=self.saves_mgr,
                )

                # Пауза перед возвратом в меню
                console.print()
                inquirer.text(message="Enter для продолжения...").execute()

            except KeyboardInterrupt:
                console.print("\n[warning]Прервано[/]")
                continue
            except EOFError:
                break
            except Exception as e:
                print_error(str(e))

    def _show_status(self) -> None:
        """Показать компактный статус перед меню."""
        datasets_info = []
        for ds in self.artifacts.list_datasets():
            summary = self.artifacts.get_dataset_summary(ds)
            datasets_info.append(summary)

        models_info = []
        for m in self.registry.list_all():
            models_info.append({"name": m.name, "provider": m.provider})

        saves_count = self.saves_mgr.count_incomplete()
        panel = make_status_table(datasets_info, models_info, saves_count)
        console.print(panel)


def main():
    """Entry point."""
    app = App()
    app.run()
