"""Команда 4: Управление моделями — список, добавление, удаление."""

from InquirerPy import inquirer
from rich.table import Table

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
    print_header("Управление моделями")

    while True:
        _show_models_table(registry)

        action = inquirer.select(
            message="Действие:",
            choices=[
                {"name": "Добавить fine-tuned модель", "value": "add"},
                {"name": "Удалить кастомную модель", "value": "remove"},
                {"name": "Назад", "value": "back"},
            ],
        ).execute()

        if action == "back":
            break
        elif action == "add":
            _add_model(registry)
        elif action == "remove":
            _remove_model(registry)


def _show_models_table(registry: ModelsRegistry) -> None:
    models = registry.list_all()
    if not models:
        print_warning("Нет зарегистрированных моделей")
        return

    table = Table(title="Модели", show_lines=True, border_style="cyan")
    table.add_column("Имя", style="bold")
    table.add_column("Провайдер")
    table.add_column("Модель / URI", max_width=50)
    table.add_column("Источник", style="dim")

    for m in models:
        table.add_row(
            m.name,
            m.provider,
            m.uri or m.model,
            m.source,
        )

    console.print(table)


def _add_model(registry: ModelsRegistry) -> None:
    name = inquirer.text(message="Имя модели (например, tuned_v2):").execute()
    if not name.strip():
        return

    uri = inquirer.text(
        message="Model URI (gpt://folder_id/model/version@suffix):",
    ).execute()
    if not uri.strip():
        return

    from ml_benchmark.clients import CUSTOM_CLIENTS
    providers = ["yandex_cloud"] + list(CUSTOM_CLIENTS.keys())
    provider = inquirer.select(
        message="Провайдер:",
        choices=providers,
    ).execute()

    description = inquirer.text(message="Описание:", default="").execute()

    registry.add_custom(
        name=name.strip(),
        uri=uri.strip(),
        provider=provider,
        description=description,
    )
    print_success(f"Модель '{name}' добавлена")


def _remove_model(registry: ModelsRegistry) -> None:
    custom = [m for m in registry.list_all() if m.source == "custom"]
    if not custom:
        print_warning("Нет кастомных моделей для удаления")
        return

    choices = [{"name": f"{m.name}: {m.uri}", "value": m.name} for m in custom]
    choices.append({"name": "Отмена", "value": None})

    name = inquirer.select(message="Удалить модель:", choices=choices).execute()
    if name:
        confirm = inquirer.confirm(message=f"Удалить '{name}'?", default=False).execute()
        if confirm:
            registry.remove_custom(name)
            print_success(f"Модель '{name}' удалена")
