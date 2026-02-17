"""Разбиение данных на train/test."""

import random
from typing import Any, Union


class DataSplitter:
    """Разбиение данных на train и test.

    Поддерживает:
    - Список строк (вопросы)
    - Список словарей (вопросы с labels для GEO vs TAG)

    Работает с данными в памяти (list[dict]), не с файлами.

    Пример:
        splitter = DataSplitter()
        train, test, stats = splitter.split(data, train_ratio=0.67, seed=42)
    """

    def split(
        self,
        data: list[dict[str, Any]],
        train_ratio: float = 0.67,
        seed: int = 42,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Разбить данные на train и test.

        Args:
            data: Список словарей с данными
            train_ratio: Доля train данных
            seed: Seed для воспроизводимости

        Returns:
            Кортеж (train_list, test_list, stats_dict)
        """
        random.seed(seed)
        shuffled = data.copy()
        random.shuffle(shuffled)

        split_idx = int(len(shuffled) * train_ratio)
        train = shuffled[:split_idx]
        test = shuffled[split_idx:]

        stats: dict[str, Any] = {
            "total": len(data),
            "train_count": len(train),
            "test_count": len(test),
            "train_ratio": train_ratio,
            "seed": seed,
        }

        # Статистика по labels если есть
        has_labels = train and isinstance(train[0], dict) and "label" in train[0]
        if has_labels:
            train_geo = sum(1 for x in train if x.get("label") == "GEO")
            train_tag = sum(1 for x in train if x.get("label") == "TAG")
            test_geo = sum(1 for x in test if x.get("label") == "GEO")
            test_tag = sum(1 for x in test if x.get("label") == "TAG")

            stats["train_geo"] = train_geo
            stats["train_tag"] = train_tag
            stats["test_geo"] = test_geo
            stats["test_tag"] = test_tag

            print(f"Train: {len(train)} (GEO: {train_geo}, TAG: {train_tag})")
            print(f"Test: {len(test)} (GEO: {test_geo}, TAG: {test_tag})")
        else:
            print(f"Разбиение: {len(train)} train, {len(test)} test (ratio={train_ratio})")

        return train, test, stats
