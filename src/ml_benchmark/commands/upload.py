"""Команды 2-3: Загрузка кастомных train / test данных."""

import json
from pathlib import Path

from InquirerPy import inquirer
from rich.panel import Panel

from ml_benchmark.config.settings import Settings
from ml_benchmark.models.dataset import DatasetMeta
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, print_error, print_header, print_success, print_warning
from ml_benchmark.utils.validation import validate_dataset_file


def execute_train(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    _execute(settings, artifacts, "train")


def execute_test(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    _execute(settings, artifacts, "test")


def _execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    dataset_type: str,
) -> None:
    label = "train" if dataset_type == "train" else "test"
    print_header(f"Загрузка custom {label}")

    # Выбор или создание датасета
    dataset_name = _select_or_create_dataset(artifacts)
    if not dataset_name:
        return

    target_dir = artifacts.get_dataset_dir(dataset_name)
    target_file = target_dir / f"{dataset_type}.json"

    # Информация о формате и пути
    console.print(
        Panel.fit(
            f"[bold]Формат файла:[/]\n"
            f'JSON массив: [{{"question": "...", "label": "GEO"|"TAG"}}, ...]\n\n'
            f"[bold]Путь для размещения:[/]\n"
            f"{target_file}",
            title=f"Загрузка {label}",
            border_style="cyan",
        )
    )

    # Ждём пока пользователь положит файл
    action = inquirer.select(
        message="Действие:",
        choices=[
            {"name": "Валидировать файл по указанному пути", "value": "validate"},
            {"name": "Назад", "value": "back"},
        ],
    ).execute()

    if action == "back":
        return

    # Валидация
    if not target_file.exists():
        print_warning(f"Файл не найден: {target_file}")
        return

    report = validate_dataset_file(target_file)
    _show_validation(report)

    if report.is_valid:
        _update_meta(target_dir, dataset_name, dataset_type, report)


def _select_or_create_dataset(artifacts: ArtifactsManager) -> str | None:
    datasets = artifacts.list_datasets()

    if not datasets:
        name = inquirer.text(
            message="Имя нового датасета:",
            validate=lambda x: bool(x.strip()) and "--" not in x,
        ).execute()
        if not name.strip():
            return None
        _init_empty_dataset(artifacts, name.strip())
        return name.strip()

    choices = []
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        total = summary.get("total_items", "?")
        choices.append({"name": f"Дописать в '{ds}' ({total} примеров)", "value": ds})
    choices.append({"name": "Создать новый датасет", "value": "__new__"})
    choices.append({"name": "Назад", "value": None})

    choice = inquirer.select(message="Датасет:", choices=choices).execute()
    if choice is None:
        return None
    if choice == "__new__":
        name = inquirer.text(
            message="Имя датасета:",
            validate=lambda x: bool(x.strip()) and "--" not in x,
        ).execute()
        if not name.strip():
            return None
        _init_empty_dataset(artifacts, name.strip())
        return name.strip()
    return choice


def _init_empty_dataset(artifacts: ArtifactsManager, dataset_name: str) -> None:
    """Создать пустые train.json, test.json и meta.json для нового датасета."""
    target_dir = artifacts.get_dataset_dir(dataset_name)
    target_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("train.json", "test.json"):
        path = target_dir / filename
        if not path.exists():
            with open(path, "w", encoding="utf-8") as f:
                json.dump([], f)

    meta_path = target_dir / "meta.json"
    if not meta_path.exists():
        meta = DatasetMeta(name=dataset_name, source="custom")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta.model_dump(), f, ensure_ascii=False, indent=2)


def _update_meta(target_dir: Path, dataset_name: str, dataset_type: str, report) -> None:
    """Обновить meta.json после успешной валидации загруженного файла."""
    meta_path = target_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta_dict = json.load(f)
    else:
        meta_dict = DatasetMeta(name=dataset_name, source="custom").model_dump()

    if dataset_type == "train":
        meta_dict["train_count"] = report.total_items
    else:
        meta_dict["test_count"] = report.total_items

    meta_dict["total_items"] = meta_dict.get("train_count", 0) + meta_dict.get("test_count", 0)
    meta_dict["geo_count"] = report.geo_count
    meta_dict["tag_count"] = report.tag_count

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_dict, f, ensure_ascii=False, indent=2)


def _show_validation(report) -> None:
    if report.is_valid:
        print_success(
            f"Валидация пройдена: {report.total_items} элементов (GEO: {report.geo_count}, TAG: {report.tag_count})"
        )
    else:
        print_error("Валидация не пройдена:")
        for err in report.errors[:5]:
            console.print(f"  [error]•[/] {err}")

    if report.warnings:
        for w in report.warnings[:3]:
            print_warning(w)
