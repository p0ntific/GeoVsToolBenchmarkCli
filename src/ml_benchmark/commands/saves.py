"""Команда 8: Загрузка сохранений — продолжить прерванную операцию."""

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, print_header, print_info, print_success, print_warning


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    print_header("Загрузка сохранений")

    incomplete = saves.list_incomplete()
    if not incomplete:
        print_info("Нет незавершённых сохранений.")
        return

    choices = []
    for s in incomplete:
        label = (
            f"[{s.stage}] {s.model} / {s.dataset_name} — "
            f"{s.progress:.1f}% ({len(s.processed_ids)}/{s.total_count}) "
            f"({s.created_at[:16]})"
        )
        choices.append({"name": label, "value": s.id})
    choices.append({"name": "Удалить сохранение", "value": "__delete__"})
    choices.append({"name": "Назад", "value": None})

    selected = inquirer.select(message="Выберите сохранение:", choices=choices).execute()

    if selected is None:
        return

    if selected == "__delete__":
        _delete_save(saves, incomplete)
        return

    save_state = saves.load_save(selected)
    if not save_state:
        print_warning("Сохранение не найдено")
        return

    console.print(f"\n[info]Этап:[/] {save_state.stage}")
    console.print(f"[info]Модель:[/] {save_state.model}")
    console.print(f"[info]Датасет:[/] {save_state.dataset_name}")
    console.print(f"[info]Прогресс:[/] {save_state.progress:.1f}%")
    console.print(f"[info]Осталось:[/] {len(save_state.pending_ids)} элементов\n")

    confirm = inquirer.confirm(message="Продолжить?", default=True).execute()
    if not confirm:
        return

    if save_state.stage == "generate":
        _resume_generate(settings, artifacts, registry, saves, save_state)
    elif save_state.stage == "inference":
        _resume_inference(settings, artifacts, registry, saves, save_state)
    else:
        print_warning(f"Неизвестный этап: {save_state.stage}")


def _resume_generate(settings, artifacts, registry, saves, save_state):
    """Продолжить генерацию датасета."""
    print_info("Генерация будет перезапущена с начала (используйте пункт 1).")
    saves.delete_save(save_state.id)


def _resume_inference(settings, artifacts, registry, saves, save_state):
    """Продолжить inference с точки остановки."""
    from ml_benchmark.commands.run import execute as run_execute
    run_execute(settings, artifacts, registry, saves)


def _delete_save(saves, incomplete):
    choices = [
        {"name": f"[{s.stage}] {s.model} / {s.dataset_name} ({s.progress:.1f}%)", "value": s.id}
        for s in incomplete
    ]
    choices.append({"name": "Отмена", "value": None})

    selected = inquirer.select(message="Удалить:", choices=choices).execute()
    if selected:
        confirm = inquirer.confirm(message="Удалить сохранение?", default=False).execute()
        if confirm:
            saves.delete_save(selected)
            print_success("Сохранение удалено")
