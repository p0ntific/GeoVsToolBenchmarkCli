"""Конвертер датасетов для дообучения YandexGPT на классификацию GEO vs TAG."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TuningExample:
    """Один пример для датасета дообучения YandexGPT."""
    request: list[dict[str, str]]
    response: str

    def to_dict(self) -> dict[str, Any]:
        """Конвертировать в словарь."""
        return {
            "request": self.request,
            "response": self.response,
        }

    def to_jsonl_line(self) -> str:
        """Конвертировать в JSONL строку."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


class DatasetConverter:
    """Конвертер для создания датасетов дообучения YandexGPT.

    Простой подход: используем label напрямую для определения tool.
    Модель учится РАСПОЗНАВАТЬ паттерн (GEO vs TAG), а не извлекать сущности.

    - GEO (конкретное название) -> ResolveEntities
    - TAG (характеристика) -> SearchTags

    Пример:
        converter = DatasetConverter(system_prompt=prompt)
        converter.convert_from_benchmark(
            benchmark_path="data/train/questions.json",
            output_path="data/tuning_dataset/dataset.jsonl"
        )
    """

    def __init__(
        self,
        system_prompt: str,
        include_thinking: bool = True,
    ):
        """Инициализация конвертера.

        Args:
            system_prompt: Системный промпт для всех примеров
            include_thinking: Включить теги <thinking> в ответ
        """
        self.system_prompt = system_prompt
        self.include_thinking = include_thinking

    def convert_from_benchmark(
        self,
        benchmark_path: str,
        output_path: str,
    ) -> int:
        """Конвертировать benchmark с labels в датасет для обучения.

        Формат benchmark:
        [{"question": str, "label": "GEO"|"TAG"}, ...]

        Args:
            benchmark_path: Путь к JSON файлу с benchmark
            output_path: Путь для JSONL датасета

        Returns:
            Количество конвертированных примеров
        """
        with open(benchmark_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        geo_count = 0
        tag_count = 0

        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                if isinstance(item, dict):
                    question = item.get("question", "")
                    label = item.get("label", "GEO")
                else:
                    question = str(item)
                    label = "GEO"

                # Генерируем пример для обучения
                example = self._convert_item(question, label)
                f.write(example.to_jsonl_line() + "\n")
                count += 1

                if label == "GEO":
                    geo_count += 1
                else:
                    tag_count += 1

        print(f"Конвертировано {count} примеров (GEO: {geo_count}, TAG: {tag_count})")
        return count

    def _convert_item(self, question: str, label: str) -> TuningExample:
        """Конвертировать один элемент в пример для обучения."""
        request = [
            {"role": "system", "text": self.system_prompt},
            {"role": "user", "text": question},
        ]

        response = self._generate_response(question, label)

        return TuningExample(request=request, response=response)

    def _generate_response(self, question: str, label: str) -> str:
        """Сгенерировать ответ на основе label.

        Простой подход: модель учится распознавать паттерн,
        а не извлекать конкретные сущности.
        """
        parts: list[str] = []

        if self.include_thinking:
            thinking = self._generate_thinking(label)
            parts.append(f"<thinking>\n{thinking}\n</thinking>")

        tool_call = self._generate_tool_call(question, label)
        parts.append(tool_call)

        return "\n\n".join(parts)

    def _generate_thinking(self, label: str) -> str:
        """Сгенерировать thinking на основе label."""
        if label == "GEO":
            return (
                "Вижу конкретное географическое название (имя собственное). "
                "Это может быть метро, улица, парк, ЖК или район. "
                "Нужно нормализовать через ResolveEntities."
            )
        else:  # TAG
            return (
                "Вижу характеристику без конкретного названия. "
                "Это общее описание свойства (рядом с парком, с камином и т.п.). "
                "Нужно найти подходящий тег через SearchTags."
            )

    def _generate_tool_call(self, question: str, label: str) -> str:
        """Сгенерировать tool call.

        Передаём весь вопрос -- пусть tool сам извлекает нужное.
        """
        if label == "GEO":
            tool = "ResolveEntities"
            args = {"text": question}
        else:  # TAG
            tool = "SearchTags"
            args = {"text": question}

        args_json = json.dumps(args, ensure_ascii=False)

        return f"""<tool_call>
    <name>{tool}</name>
    <arguments>{args_json}</arguments>
</tool_call>"""

    def validate_dataset(self, path: str) -> dict[str, Any]:
        """Валидировать файл датасета."""
        report: dict[str, Any] = {
            "total_lines": 0,
            "valid_examples": 0,
            "invalid_examples": 0,
            "errors": [],
            "avg_request_length": 0,
            "avg_response_length": 0,
            "geo_examples": 0,
            "tag_examples": 0,
        }

        request_lengths: list[int] = []
        response_lengths: list[int] = []

        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                report["total_lines"] += 1

                if not line.strip():
                    continue

                try:
                    data = json.loads(line)

                    if "request" not in data:
                        raise ValueError("Отсутствует поле 'request'")
                    if "response" not in data:
                        raise ValueError("Отсутствует поле 'response'")
                    if not isinstance(data["request"], list):
                        raise ValueError("'request' должен быть списком")

                    roles = [msg.get("role") for msg in data["request"]]
                    if "user" not in roles:
                        raise ValueError("Отсутствует сообщение 'user' в request")

                    # Проверяем tool call
                    response = data["response"]
                    if "ResolveEntities" in response:
                        report["geo_examples"] += 1
                    elif "SearchTags" in response:
                        report["tag_examples"] += 1

                    request_text = " ".join(msg.get("text", "") for msg in data["request"])
                    request_lengths.append(len(request_text))
                    response_lengths.append(len(response))

                    report["valid_examples"] += 1

                except Exception as e:
                    report["invalid_examples"] += 1
                    if len(report["errors"]) < 10:
                        report["errors"].append(f"Строка {i}: {e}")

        if request_lengths:
            report["avg_request_length"] = sum(request_lengths) / len(request_lengths)
        if response_lengths:
            report["avg_response_length"] = sum(response_lengths) / len(response_lengths)

        return report
