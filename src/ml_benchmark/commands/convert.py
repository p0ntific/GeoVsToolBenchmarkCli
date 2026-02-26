"""Команда: Конвертация dataset.json → dataset.jsonl (формат TextToTextGeneration для Yandex Cloud)."""

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, print_error, print_header, print_success, print_warning


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    print_header("Конвертация dataset.json → dataset.jsonl")

    datasets = artifacts.list_datasets()
    if not datasets:
        print_warning("Нет датасетов. Сначала сгенерируйте или загрузите данные.")
        return

    choices = []
    if len(datasets) > 1:
        choices.append({"name": "Все датасеты", "value": "__all__"})
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        count = summary.get("item_count", 0)
        choices.append({"name": f"{ds} ({count} примеров)", "value": ds})
    choices.append({"name": "Назад", "value": None})

    selected = inquirer.select(message="Датасет:", choices=choices).execute()
    if not selected:
        return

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

    targets = datasets if selected == "__all__" else [selected]

    from ml_benchmark.core.converter import DatasetConverter

    converter = DatasetConverter(system_prompt=system_prompt)
    total_converted = 0

    for dataset_name in targets:
        dataset_dir = artifacts.get_dataset_dir(dataset_name)
        dataset_path = dataset_dir / "dataset.json"

        if not dataset_path.exists():
            print_warning(f"Пропущен '{dataset_name}': dataset.json не найден")
            continue

        output_path = dataset_dir / "dataset.jsonl"
        count = converter.convert_from_benchmark(
            benchmark_path=str(dataset_path),
            output_path=str(output_path),
        )

        if count > 0:
            print_success(f"{dataset_name}: {count} примеров → {output_path}")
            total_converted += count
        else:
            print_warning(f"{dataset_name}: нет данных для конвертации")

    if len(targets) > 1:
        console.print(f"\n[info]Итого конвертировано: {total_converted} примеров из {len(targets)} датасетов[/]")
