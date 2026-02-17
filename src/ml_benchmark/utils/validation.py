"""Валидация файлов датасетов."""

import json
from pathlib import Path

from ml_benchmark.config.constants import VALID_LABELS
from ml_benchmark.models.dataset import ValidationReport


def validate_dataset_file(path: Path) -> ValidationReport:
    """Валидировать JSON-файл датасета.

    Ожидаемый формат: [{"question": str, "label": "GEO"|"TAG"}, ...]
    """
    report = ValidationReport()

    if not path.exists():
        report.errors.append(f"Файл не найден: {path}")
        return report

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        report.errors.append(f"Невалидный JSON: {e}")
        return report

    if not isinstance(data, list):
        report.errors.append("Корневой элемент должен быть массивом")
        return report

    report.total_items = len(data)

    if len(data) == 0:
        report.errors.append("Пустой массив")
        return report

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            report.errors.append(f"Элемент [{i}] не является объектом")
            if len(report.errors) > 10:
                report.errors.append(f"... слишком много ошибок (всего {len(data)} элементов)")
                break
            continue

        if "question" not in item:
            report.errors.append(f"Элемент [{i}]: отсутствует поле 'question'")
            if len(report.errors) > 10:
                break
            continue

        if not isinstance(item["question"], str) or not item["question"].strip():
            report.errors.append(f"Элемент [{i}]: пустой вопрос")
            if len(report.errors) > 10:
                break
            continue

        if "label" not in item:
            report.errors.append(f"Элемент [{i}]: отсутствует поле 'label'")
            if len(report.errors) > 10:
                break
            continue
        elif item["label"] not in VALID_LABELS:
            report.errors.append(f"Элемент [{i}]: label='{item['label']}', ожидается GEO|TAG")
            if len(report.errors) > 10:
                break
            continue

        if item.get("label") == "GEO":
            report.geo_count += 1
        elif item.get("label") == "TAG":
            report.tag_count += 1

    report.is_valid = len(report.errors) == 0
    return report
