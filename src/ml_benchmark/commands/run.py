"""Команда 5: Запустить тест модели (inference + evaluation)."""

import os
import time

from InquirerPy import inquirer
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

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
    print_header("Запуск теста модели")

    # 1. Выбор датасета
    dataset_name = _select_dataset(artifacts)
    if not dataset_name:
        return

    # 2. Выбор модели
    model_name = _select_model(registry)
    if not model_name:
        return

    # 3. Проверка test данных
    _, test_data, meta = artifacts.load_dataset(dataset_name)
    if not test_data:
        print_warning(
            f"Test данные не найдены для датасета '{dataset_name}'. "
            "Сгенерируйте (пункт 1) или загрузите (пункт 3)."
        )
        return

    console.print(f"[info]Датасет:[/] {dataset_name}")
    console.print(f"[info]Модель:[/] {model_name}")
    console.print(f"[info]Тест:[/] {len(test_data)} вопросов\n")

    # 4. Создание клиента
    model_info = registry.get(model_name)
    try:
        provider = model_info.provider if model_info else settings.api_provider
        model_or_uri = registry.get_model_or_uri(model_name)
        client = settings.create_llm_client(provider=provider, model_or_uri=model_or_uri)
    except ValueError as e:
        print_error(str(e))
        return

    # 5. Выбор промпта
    prompt_names = settings.list_prompts()
    if not prompt_names:
        print_warning("Нет промптов в configs/prompts.json")
        return

    if len(prompt_names) == 1:
        prompt_name = prompt_names[0]
    else:
        choices = [{"name": n, "value": n} for n in prompt_names]
        choices.append({"name": "Назад", "value": None})
        prompt_name = inquirer.select(message="Промпт:", choices=choices).execute()
        if not prompt_name:
            return

    system_prompt = settings.get_prompt(prompt_name)
    console.print(f"[info]Промпт:[/] {prompt_name}")

    # 6. Подготовка вопросов
    questions = {}
    for i, item in enumerate(test_data):
        q_id = f"q_{i:05d}"
        questions[q_id] = item.get("question", str(item)) if isinstance(item, dict) else str(item)

    # 7. Запуск inference
    from ml_benchmark.core.runner import InferenceRunner
    from ml_benchmark.models.experiment import InferenceConfig

    delay = registry.get_delay(model_name)
    config = InferenceConfig(
        experiment_id=f"{model_name}__{dataset_name}",
        system_prompt=system_prompt,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        delay_between_requests=delay,
    )

    # Подавляем tqdm
    os.environ["TQDM_DISABLE"] = "1"

    runner = InferenceRunner(client=client)

    # Проверяем сохранение
    save_state = saves.find_save("inference", model_name, dataset_name)
    if save_state:
        resume = inquirer.confirm(
            message=f"Найдено сохранение ({save_state.progress:.1f}%). Продолжить?",
            default=True,
        ).execute()
        if not resume:
            saves.delete_save(save_state.id)
            save_state = None

    if not save_state:
        save_state = saves.create_save(
            stage="inference",
            model=model_name,
            dataset_name=dataset_name,
            total_ids=list(questions.keys()),
            config=config.model_dump(),
        )

    # Live display
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        console=console,
    )
    task_id = progress.add_task(
        "Inference",
        total=len(questions),
        completed=len(save_state.processed_ids),
    )

    current_q = ""
    current_a = "Ожидание..."
    error_count = len(save_state.errors)
    results = []

    def make_display():
        panel = Panel(
            f"[dim]Q:[/] {current_q[:100]}\n[bold]A:[/] {current_a}",
            title=f"Текущий ответ | Ошибок: {error_count}",
            border_style="cyan",
        )
        return Group(progress, panel)

    def on_result(result):
        nonlocal current_q, current_a, error_count
        current_q = result.question
        current_a = result.response[:120].replace("\n", " ") if result.response else "[ошибка]"
        if result.error:
            error_count += 1
        results.append(result)
        saves.mark_processed(save_state, result.question_id, error=result.error)
        saves.update_save(save_state)
        progress.advance(task_id)

    start = time.time()
    try:
        with Live(make_display(), console=console, refresh_per_second=4) as live:
            def live_callback(result):
                on_result(result)
                live.update(make_display())

            all_results = runner.run(
                config=config,
                questions=questions,
                saves_manager=saves,
                save_state=save_state,
                on_result=live_callback,
            )
    except KeyboardInterrupt:
        saves.update_save(save_state)
        print_warning(f"\nПрервано. Сохранение: {save_state.progress:.1f}%. Можно продолжить через пункт 8.")
        return

    duration = time.time() - start
    successful = [r for r in all_results if not r.error]

    console.print()
    print_success(f"Inference завершён за {duration:.1f}с")
    console.print(f"  Всего: {len(all_results)}, Успешно: {len(successful)}, Ошибок: {error_count}")

    # Сохранение результатов
    results_dicts = [r.model_dump() for r in all_results]
    results_path = artifacts.save_results(model_name, dataset_name, results_dicts)
    console.print(f"  Результаты: {results_path}")

    # Удаление сохранения (завершено)
    saves.delete_save(save_state.id)

    # Evaluation
    console.print()
    do_eval = inquirer.confirm(message="Оценить результаты?", default=True).execute()
    if do_eval:
        _run_evaluation(settings, artifacts, model_name, dataset_name, results_path, test_data)


def _run_evaluation(settings, artifacts, model_name, dataset_name, results_path, test_data):
    from ml_benchmark.core.evaluator import Evaluator

    evaluator = Evaluator()
    test_file = artifacts.get_dataset_dir(dataset_name) / "test.json"
    metrics = evaluator.evaluate_from_files(str(results_path), str(test_file))

    console.print(f"\n[bold]Метрики:[/]")
    console.print(metrics.to_summary())

    # Сохранение
    eval_dict = {
        "experiment_id": f"{model_name}__{dataset_name}",
        "metrics": metrics.model_dump(),
    }
    eval_path = artifacts.save_evaluation(model_name, dataset_name, eval_dict)
    print_success(f"Оценка сохранена: {eval_path}")


def _select_dataset(artifacts):
    datasets = artifacts.list_datasets()
    if not datasets:
        print_warning("Нет датасетов. Сгенерируйте (1) или загрузите (2-3).")
        return None

    if len(datasets) == 1:
        return datasets[0]

    choices = []
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        total = summary.get("total_items", "?")
        test_count = summary.get("test_count", "?")
        choices.append({"name": f"{ds} ({total} примеров, test: {test_count})", "value": ds})
    choices.append({"name": "Назад", "value": None})
    return inquirer.select(message="Датасет:", choices=choices).execute()


def _select_model(registry):
    names = registry.list_names()
    if not names:
        print_warning("Нет моделей.")
        return None

    choices = [{"name": n, "value": n} for n in names]
    choices.append({"name": "Назад", "value": None})
    return inquirer.select(message="Модель:", choices=choices).execute()
