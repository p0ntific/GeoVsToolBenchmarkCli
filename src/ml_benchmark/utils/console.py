"""Rich console — единый стиль вывода для всего CLI."""

from rich.console import Console
from rich.panel import Panel
from rich.theme import Theme

THEME = Theme(
    {
        "info": "cyan",
        "success": "bold green",
        "warning": "bold yellow",
        "error": "bold red",
        "header": "bold magenta",
        "dim": "dim white",
        "accent": "bold cyan",
    }
)

console = Console(theme=THEME)


def print_header(title: str) -> None:
    console.print()
    console.print(Panel.fit(f"[header]{title}[/]", border_style="magenta"))
    console.print()


def print_success(msg: str) -> None:
    console.print(f"[success]✓[/] {msg}")


def print_warning(msg: str) -> None:
    console.print(f"[warning]⚠[/] {msg}")


def print_error(msg: str) -> None:
    console.print(f"[error]✗[/] {msg}")


def print_info(msg: str) -> None:
    console.print(f"[info]ℹ[/] {msg}")


def make_status_table(
    datasets_info: list[dict],
    models_info: list[dict],
    saves_count: int = 0,
) -> Panel:
    """Компактная панель статуса для главного меню."""
    lines: list[str] = []

    # Датасеты
    if datasets_info:
        for d in datasets_info:
            name = d["name"]
            count = d.get("item_count", 0)
            ds_type = d.get("dataset_type", "?")
            data_src = d.get("data_source", "?")
            lines.append(f"  [accent]{name}[/]: {count} примеров ({ds_type}, {data_src})")
    else:
        lines.append("  [dim]Нет датасетов[/]")

    lines.append("")

    # Модели
    lines.append("[bold]Модели:[/]")
    if models_info:
        for m in models_info:
            lines.append(f"  [accent]{m['name']}[/]: {m.get('provider', '?')}")
    else:
        lines.append("  [dim]Нет моделей[/]")

    if saves_count > 0:
        lines.append(f"\n  [warning]Незавершённых сохранений: {saves_count}[/]")

    content = "\n".join(lines)
    return Panel(
        content,
        title="[header]ML Benchmark — GEO vs TAG Pipeline[/]",
        border_style="cyan",
        padding=(1, 2),
    )
