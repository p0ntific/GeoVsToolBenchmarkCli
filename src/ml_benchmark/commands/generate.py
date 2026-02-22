"""Команда 1: Генерация train + test датасета."""

import time

from InquirerPy import inquirer
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from ml_benchmark.config.settings import Settings
from ml_benchmark.models.dataset import DatasetMeta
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
    print_header("Генерация train + test датасета")

    # 1. Выбор или создание датасета
    dataset_name = _select_or_create_dataset(artifacts)
    if not dataset_name:
        return

    # 2. Выбор LLM для генерации
    model_name = _select_llm(registry)
    if not model_name:
        return

    # 3. Параметры
    count = int(inquirer.number(message="Количество примеров:", default=1500, min_allowed=50).execute())
    do_humanize = inquirer.confirm(message="Очеловечить через LLM?", default=True).execute()
    split_ratio = float(inquirer.text(message="Доля train:", default="0.67").execute())

    # 4. Создание клиента
    provider = registry.get_provider(model_name)
    model_or_uri = registry.get_model_or_uri(model_name)

    try:
        client = settings.create_llm_client(provider=provider, model_or_uri=model_or_uri)
    except ValueError as e:
        print_error(str(e))
        return

    console.print(f"\n[info]Датасет:[/] {dataset_name}")
    console.print(f"[info]LLM:[/] {model_or_uri} ({provider})")
    console.print(f"[info]Генерация:[/] {count} примеров\n")

    # 5. Генерация benchmark
    from ml_benchmark.core.generator import BenchmarkGenerator

    generator = BenchmarkGenerator(client)

    start = time.time()
    # generator.generate() перехватывает KeyboardInterrupt внутри
    # и возвращает то, что успел сгенерировать
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Генерация", total=count)

        def on_batch(generated: int, _total: int):
            progress.update(task, completed=generated)

        questions = generator.generate(count=count, progress_callback=on_batch)

    if not questions:
        print_warning("Генерация прервана, нет данных для сохранения.")
        return

    gen_time = time.time() - start
    geo = sum(1 for q in questions if q.get("label") == "GEO")
    tag = sum(1 for q in questions if q.get("label") == "TAG")
    partial = len(questions) < count

    # Показать ошибки генерации, если были
    if generator.errors:
        for err in generator.errors:
            print_error(err)

    if partial:
        print_warning(
            f"Сгенерировано меньше запрошенного: {len(questions)}/{count} примеров (GEO: {geo}, TAG: {tag})"
        )
    else:
        print_success(f"Сгенерировано {len(questions)} примеров (GEO: {geo}, TAG: {tag}) за {gen_time:.1f}с")

    # 6. Очеловечивание
    if do_humanize and not partial:
        from ml_benchmark.core.humanizer import BenchmarkHumanizer

        humanizer = BenchmarkHumanizer(client)
        console.print()

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Очеловечивание", total=len(questions))

                def on_humanize(current: int, _total: int):
                    progress.update(task, completed=current)

                questions = humanizer.humanize_batch(questions, progress_callback=on_humanize)

            print_success(f"Очеловечено {len(questions)} запросов")
        except KeyboardInterrupt:
            print_warning("Очеловечивание прервано. Сохраняем без очеловечивания.")
            do_humanize = False

    # 7. Разбиение
    from ml_benchmark.core.splitter import DataSplitter

    splitter = DataSplitter()
    train, test, stats = splitter.split(questions, train_ratio=split_ratio, seed=settings.seed)

    # 8. Сохранение (всегда сохраняем, даже частичные данные)
    meta = DatasetMeta(
        name=dataset_name,
        source="generated",
        total_items=len(questions),
        train_count=len(train),
        test_count=len(test),
        geo_count=geo,
        tag_count=tag,
        humanized=do_humanize,
        split_ratio=split_ratio,
    )

    artifacts.save_dataset(dataset_name, train, test, meta)

    console.print()
    print_success(f"Датасет '{dataset_name}' сохранён")
    console.print(f"  Train: {len(train)} (GEO: {stats.get('train_geo', '?')}, TAG: {stats.get('train_tag', '?')})")
    console.print(f"  Test:  {len(test)} (GEO: {stats.get('test_geo', '?')}, TAG: {stats.get('test_tag', '?')})")
    console.print(f"  Путь:  {artifacts.get_dataset_dir(dataset_name)}")


def _select_or_create_dataset(artifacts: ArtifactsManager) -> str | None:
    datasets = artifacts.list_datasets()

    choices = []
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        total = summary.get("total_items", "?")
        choices.append({"name": f"Заменить '{ds}' ({total} примеров)", "value": ds})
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
        return name.strip()

    # Перезапись существующего
    artifacts.delete_dataset(choice)
    return choice


def _select_llm(registry: ModelsRegistry) -> str | None:
    names = registry.list_names()
    if not names:
        print_warning("Нет моделей. Добавьте через 'Управление моделями'.")
        return None
    choices = [{"name": n, "value": n} for n in names]
    choices.append({"name": "Назад", "value": None})
    return inquirer.select(message="LLM для генерации:", choices=choices).execute()
