"""Команда: Конвертация train.json → train.jsonl (формат TextToTextGeneration для Yandex Cloud)."""

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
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
    print_header("Конвертация train.json → train.jsonl")

    # Выбор датасета
    datasets = artifacts.list_datasets()
    if not datasets:
        print_warning("Нет датасетов. Сначала сгенерируйте или загрузите данные.")
        return

    choices = []
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        train_count = summary.get("train_count", 0)
        choices.append({"name": f"{ds} (train: {train_count})", "value": ds})
    choices.append({"name": "Назад", "value": None})

    dataset_name = inquirer.select(message="Датасет:", choices=choices).execute()
    if not dataset_name:
        return

    # Проверяем наличие train.json
    dataset_dir = artifacts.get_dataset_dir(dataset_name)
    train_path = dataset_dir / "train.json"

    if not train_path.exists():
        print_error(f"Файл не найден: {train_path}")
        return

    # Выбор системного промпта
    prompt_names = settings.list_prompts()
    if not prompt_names:
        print_error("Нет промптов в configs/prompts.json")
        return

    prompt_choices = [{"name": name, "value": name} for name in prompt_names]
    prompt_choices.append({"name": "Назад", "value": None})

    prompt_name = inquirer.select(message="Системный промпт:", choices=prompt_choices).execute()
    if not prompt_name:
        return

    system_prompt = settings.get_prompt(prompt_name)

    # Конвертация через DatasetConverter
    from ml_benchmark.core.converter import DatasetConverter

    output_path = dataset_dir / "train.jsonl"
    converter = DatasetConverter(system_prompt=system_prompt)
    count = converter.convert_from_benchmark(
        benchmark_path=str(train_path),
        output_path=str(output_path),
    )

    if count == 0:
        print_warning("Нет данных для конвертации.")
        return

    print_success(f"Файл: {output_path}")
