"""Команда: Оценка группы моделей (статистическое сравнение)."""

from pathlib import Path

from InquirerPy import inquirer
from rich.table import Table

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
    print_header("Оценка группы моделей")

    dataset_name = _select_dataset(artifacts)
    if not dataset_name:
        return

    available = artifacts.list_results_for_dataset(dataset_name)
    if len(available) < 2:
        print_warning(
            f"Для датасета '{dataset_name}' найдено {len(available)} файл(ов) результатов. "
            "Нужно минимум 2 для группового сравнения."
        )
        return

    choices = [{"name": r["label"], "value": i} for i, r in enumerate(available)]
    selected_indices = inquirer.checkbox(
        message="Выберите результаты для сравнения (минимум 2):",
        choices=choices,
        validate=lambda result: len(result) >= 2,
        invalid_message="Выберите минимум 2 результата",
    ).execute()

    if not selected_indices or len(selected_indices) < 2:
        print_warning("Отменено — выбрано менее 2 результатов.")
        return

    selected = [available[i] for i in selected_indices]
    results_paths = [Path(s["path"]) for s in selected]
    model_labels = [s["label"] for s in selected]

    console.print(f"\n[info]Датасет:[/] {dataset_name}")
    console.print(f"[info]Моделей:[/] {len(selected)}")
    for label in model_labels:
        console.print(f"  [accent]{label}[/]")
    console.print()

    benchmark_path = artifacts.get_dataset_dir(dataset_name) / "dataset.json"
    if not benchmark_path.exists():
        print_error(f"Не найден файл бенчмарка: {benchmark_path}")
        return

    from ml_benchmark.core.group_evaluator import GroupEvaluator

    console.print("[dim]Запуск анализа...[/]")
    evaluator = GroupEvaluator()
    report = evaluator.run_full_analysis(results_paths, model_labels, benchmark_path)

    _display_metrics_table(report)
    _display_cochran_q(report)
    _display_mcnemar_table(report)
    _display_error_summary(report)

    report_dict = report.model_dump()
    report_path = artifacts.save_group_eval(report_dict, dataset_name=dataset_name)
    print_success(f"Отчёт сохранён: {report_path}")

    do_plots = inquirer.confirm(message="Построить графики?", default=True).execute()
    if do_plots:
        _generate_plots(artifacts, report, dataset_name)


def _display_metrics_table(report) -> None:
    table = Table(title="Метрики с доверительными интервалами (95%)")
    table.add_column("Модель", style="cyan", no_wrap=True)
    table.add_column("Accuracy", justify="center")
    table.add_column("Precision", justify="center")
    table.add_column("Recall", justify="center")
    table.add_column("F1", justify="center")

    for name, m in report.metrics_with_ci.items():
        table.add_row(
            name,
            _fmt_ci(m.accuracy),
            _fmt_ci(m.precision),
            _fmt_ci(m.recall),
            _fmt_ci(m.f1),
        )

    console.print()
    console.print(table)


def _display_cochran_q(report) -> None:
    cq = report.cochran_q
    console.print()

    if cq.statistic is None:
        console.print("[dim]Тест Кохрена Q: недостаточно моделей для проведения теста[/]")
        return

    sig = "[bold green]Да[/]" if cq.significant else "[bold red]Нет[/]"
    console.print(
        f"[bold]Тест Кохрена Q:[/] статистика = {cq.statistic:.4f}, p-value = {cq.pvalue:.6f}, значим = {sig}"
    )
    if cq.significant:
        console.print("  [dim]Есть значимые различия между моделями — переходим к попарным тестам[/]")
    else:
        console.print("  [dim]Различий между моделями не обнаружено[/]")


def _display_mcnemar_table(report) -> None:
    mn = report.mcnemar_pairwise
    if not mn.pairs:
        return

    table = Table(title=f"Попарные тесты Макнемара (alpha Бонферрони = {mn.alpha_bonferroni:.4f})")
    table.add_column("Модель A", style="cyan")
    table.add_column("Модель B", style="cyan")
    table.add_column("Статистика", justify="center")
    table.add_column("p-value", justify="center")
    table.add_column("Значимо", justify="center")

    for pair in mn.pairs:
        sig_style = "[bold green]Да[/]" if pair.significant else "[dim]Нет[/]"
        stat_str = f"{pair.statistic:.4f}" if pair.statistic is not None else "N/A"
        pval_str = f"{pair.pvalue:.6f}" if pair.pvalue is not None else "N/A"
        table.add_row(pair.model_a, pair.model_b, stat_str, pval_str, sig_style)

    console.print()
    console.print(table)


def _display_error_summary(report) -> None:
    ea = report.error_analysis
    console.print()
    console.print("[bold]Анализ ошибок:[/]")
    console.print(f"  Модели расходятся (disagree): [accent]{ea.disagree.count}[/] примеров")
    console.print(f"  Только лучшая модель (best_only): [accent]{ea.best_only.count}[/] примеров")
    console.print(f"  Все провалили (all_fail): [accent]{ea.all_fail.count}[/] примеров")


def _generate_plots(artifacts, report, dataset_name: str = "group_eval") -> None:
    from ml_benchmark.core.plotter import ResultsVisualizer

    charts_dir = artifacts.get_charts_dir() / f"group_eval_{dataset_name}"
    charts_dir.mkdir(parents=True, exist_ok=True)

    visualizer = ResultsVisualizer(str(charts_dir))

    try:
        visualizer.plot_group_comparison(report)
        print_success(f"Графики сохранены: {charts_dir}")
    except Exception as e:
        print_error(f"Ошибка при создании графиков: {e}")


def _fmt_ci(ci) -> str:
    return f"{ci.value:.2%} [{ci.lower:.2%}, {ci.upper:.2%}]"


def _select_dataset(artifacts):
    datasets = artifacts.list_datasets()
    if not datasets:
        print_warning("Нет датасетов.")
        return None

    choices = []
    for ds in datasets:
        summary = artifacts.get_dataset_summary(ds)
        count = summary.get("item_count", "?")
        ds_type = summary.get("dataset_type", "?")
        choices.append({"name": f"{ds} ({count} примеров, {ds_type})", "value": ds})
    choices.append({"name": "Назад", "value": None})
    return inquirer.select(message="Датасет:", choices=choices).execute()
