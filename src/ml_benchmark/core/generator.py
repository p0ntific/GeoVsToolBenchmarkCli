"""Генератор бенчмарка для классификации GEO vs TAG."""

import random
from collections.abc import Callable

from ml_benchmark.clients.base import BaseClient, Message

# ==================== Промпты ====================

# Примеры TAG-характеристик (без конкретных названий)
TAG_FEATURES = [
    "рядом с парком",
    "с видом на парк",
    "возле парка",
    "рядом со школой",
    "возле школы",
    "недалеко от школы",
    "рядом с детским садом",
    "возле детского сада",
    "с видом на воду",
    "рядом с водоёмом",
    "у воды",
    "с видом на реку",
    "рядом с лесом",
    "возле леса",
    "у леса",
    "с камином",
    "с панорамными окнами",
    "с террасой",
    "с консьержем",
    "с подземным паркингом",
    "с охраной",
    "с высокими потолками",
    "с дизайнерским ремонтом",
    "рядом с метро",
    "в пешей доступности от метро",
    "с балконом",
    "с лоджией",
    "с эркером",
    "тихий двор",
    "закрытая территория",
]

# Примеры GEO-объектов (конкретные названия)
GEO_EXAMPLES = {
    "Москва": {
        "metro": ["Сокол", "Киевская", "Тверская", "Арбатская", "Парк Культуры", "Чистые пруды"],
        "parks": ["парк Горького", "Нескучный сад", "Воробьёвы горы", "Патриаршие пруды", "Сокольники"],
        "streets": ["Тверская", "Арбат", "Кутузовский проспект", "Ленинградский проспект"],
        "districts": ["Хамовники", "Замоскворечье", "Пресненский район"],
        "jk": ["ЖК Символ", "ЖК Headliner", "ЖК Садовые кварталы"],
    },
    "Санкт-Петербург": {
        "metro": ["Невский проспект", "Петроградская", "Василеостровская", "Горьковская"],
        "parks": ["Летний сад", "Александровский парк", "ЦПКиО", "Елагин остров"],
        "streets": ["Невский проспект", "Каменноостровский проспект", "Большой проспект"],
        "districts": ["Петроградская сторона", "Василеостровский район", "Центральный район"],
        "jk": ["ЖК Граф Орлов", "ЖК Лахта Парк"],
    },
    "Казань": {
        "metro": ["Кремлёвская", "Площадь Тукая", "Яшьлек"],
        "parks": ["парк Горького", "парк Победы", "Чёрное озеро"],
        "streets": ["улица Баумана", "проспект Ямашева"],
        "districts": ["Вахитовский район", "Советский район"],
    },
}


def geo_vs_tag_instruction(count: int, label: str) -> str:
    """Инструкция для генерации GEO или TAG примеров.

    Args:
        count: Количество примеров
        label: "GEO" или "TAG"
    """
    if label == "TAG":
        return f"""Сгенерируй {count} запросов на поиск недвижимости с ХАРАКТЕРИСТИКАМИ (без конкретных названий).

ПРАВИЛА:
- Запросы должны содержать общие характеристики БЕЗ имён собственных
- НЕ называть конкретные парки, метро, улицы, ЖК — только общие описания
- Разнообразие: аренда/покупка, разные города, разные характеристики

ПРИМЕРЫ ХАРАКТЕРИСТИК: {", ".join(TAG_FEATURES[:15])}

ХОРОШИЕ ПРИМЕРЫ (TAG):
- "ищу квартиру рядом с парком"
- "хочу снять квартиру с видом на воду"
- "купить квартиру с камином и высокими потолками"
- "квартира рядом со школой и детским садом"
- "снять жильё в пешей доступности от метро"

ПЛОХИЕ ПРИМЕРЫ (это GEO, не TAG!):
- "квартира у парка Горького" — названо имя парка
- "квартира у метро Сокол" — названа станция

Выводи по одному запросу на строку, {count} строк, БЕЗ нумерации и пояснений:"""

    # GEO
    return f"""Сгенерируй {count} запросов на поиск недвижимости с КОНКРЕТНЫМИ ГЕО-ОБЪЕКТАМИ.

ПРАВИЛА:
- Запросы должны содержать ИМЕНА СОБСТВЕННЫЕ: названия метро, парков, улиц, ЖК, районов
- Разнообразие: разные города (Москва, СПб, Казань, регионы), разные типы объектов
- Можно комбинировать несколько гео-объектов в одном запросе

ПРИМЕРЫ ГЕО-ОБЪЕКТОВ:
- Метро: Сокол, Киевская, Невский проспект, Кремлёвская
- Парки: парк Горького, Нескучный сад, Летний сад
- Улицы: Тверская, Арбат, Невский проспект
- ЖК: ЖК Символ, ЖК Headliner
- Районы: Хамовники, Петроградская сторона

ХОРОШИЕ ПРИМЕРЫ (GEO):
- "квартира у метро Сокол на Ленинградском проспекте"
- "купить квартиру рядом с парком Горького"
- "снять жильё в ЖК Символ"
- "квартира в Хамовниках недалеко от Нескучного сада"

ПЛОХИЕ ПРИМЕРЫ (это TAG, не GEO!):
- "квартира рядом с парком" — парк не назван
- "квартира у метро" — станция не названа

Выводи по одному запросу на строку, {count} строк, БЕЗ нумерации и пояснений:"""


# ==================== Генератор ====================


class BenchmarkGenerator:
    """Генератор сбалансированного датасета GEO vs TAG.

    Создаёт датасет с примерами:
    - GEO: запросы с конкретными названиями (метро, парки, улицы, ЖК)
    - TAG: запросы с характеристиками без названий

    Пример:
        generator = BenchmarkGenerator(client)
        dataset = generator.generate(count=1500)
    """

    def __init__(self, client: BaseClient):
        """Инициализация генератора.

        Args:
            client: LLM клиент (наследник BaseClient)
        """
        self.client = client
        self.errors: list[str] = []

    def generate(
        self,
        count: int = 1500,
        batch_size: int = 100,
        temperature: float = 0.8,
        seed: int | None = 42,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, str]]:
        """Сгенерировать датасет для классификации GEO vs TAG.

        Args:
            count: Целевое количество примеров (по 50% на класс)
            batch_size: Размер батча для LLM
            temperature: Температура генерации
            seed: Seed для воспроизводимости перемешивания
            progress_callback: Callable(generated, total) для обновления прогресса

        Returns:
            Список словарей {"question": str, "label": "GEO"|"TAG"}
        """
        self.errors = []

        if seed is not None:
            random.seed(seed)

        half = count // 2
        generated_total = 0
        geo_examples: list[dict[str, str]] = []
        tag_examples: list[dict[str, str]] = []

        try:
            # Генерация GEO примеров
            geo_examples = self._generate_batch(
                "GEO",
                half,
                batch_size,
                temperature,
                progress_callback=progress_callback,
                generated_offset=generated_total,
                total_overall=count,
            )
            generated_total += len(geo_examples)

            # Генерация TAG примеров
            tag_examples = self._generate_batch(
                "TAG",
                half,
                batch_size,
                temperature,
                progress_callback=progress_callback,
                generated_offset=generated_total,
                total_overall=count,
            )
        except KeyboardInterrupt:
            pass  # Возвращаем то, что успели сгенерировать

        # Объединяем и перемешиваем
        all_examples = geo_examples + tag_examples
        if all_examples:
            random.shuffle(all_examples)

        # Обрезаем до нужного количества
        all_examples = all_examples[:count]

        return all_examples

    def _generate_batch(
        self,
        label: str,
        total: int,
        batch_size: int,
        temperature: float,
        progress_callback: Callable[[int, int], None] | None = None,
        generated_offset: int = 0,
        total_overall: int = 0,
    ) -> list[dict[str, str]]:
        """Сгенерировать батч примеров с заданной меткой."""
        results: list[dict[str, str]] = []
        # Максимум итераций: плановое число батчей × 3 (защита от бесконечного цикла)
        min_batches = (total + batch_size - 1) // batch_size
        max_iterations = min_batches * 3
        iteration = 0
        consecutive_errors = 0
        max_consecutive_errors = 3

        while len(results) < total and iteration < max_iterations:
            iteration += 1
            remaining = total - len(results)
            count = min(batch_size, remaining)
            prompt = geo_vs_tag_instruction(count, label)

            try:
                response = self.client.chat_retry(
                    messages=[Message(role="user", content=prompt)],
                    temperature=temperature,
                    max_tokens=4096,
                )
                consecutive_errors = 0
            except KeyboardInterrupt:
                raise  # Пробрасываем — generate() перехватит и вернёт частичные результаты
            except Exception as e:
                consecutive_errors += 1
                self.errors.append(f"[{label}] Батч {iteration}: {e}")
                if consecutive_errors >= max_consecutive_errors:
                    self.errors.append(
                        f"[{label}] {max_consecutive_errors} ошибок подряд — прекращаю генерацию {label}"
                    )
                    break
                continue

            # Парсим строки
            lines = [s.strip() for s in response.content.split("\n") if s.strip()]

            # Фильтруем пустые и нумерованные строки
            clean_lines = []
            for line in lines:
                # Убираем нумерацию типа "1. ", "1) ", "- "
                if line and len(line) > 3:
                    if (line[0].isdigit() and len(line) > 1 and line[1] in ".)") or line[:2] == "- ":
                        line = line[2:].strip()
                    if line:
                        clean_lines.append(line)

            for line in clean_lines[:count]:
                results.append({"question": line, "label": label})

            if progress_callback:
                progress_callback(generated_offset + len(results), total_overall)

        if len(results) < total and iteration >= max_iterations:
            self.errors.append(
                f"[{label}] Достигнут лимит итераций ({max_iterations}). "
                f"Получено {len(results)}/{total} примеров"
            )

        return results
