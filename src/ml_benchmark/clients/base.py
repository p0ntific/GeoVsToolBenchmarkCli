"""Абстрактный базовый клиент для LLM API."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Message:
    """Сообщение чата."""

    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class ChatResponse:
    """Ответ от API чата."""

    content: str
    raw_response: dict[str, Any]
    model: str
    usage: Optional[dict[str, int]] = None


class BaseClient(ABC):
    """Абстрактный базовый клиент для LLM API."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Вернуть имя текущей модели."""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        """Отправить запрос на генерацию."""

    def chat_with_prompt(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        """Удобный метод для отправки одного промпта."""
        messages = []
        if system:
            messages.append(Message(role="system", content=system))
        messages.append(Message(role="user", content=prompt))
        return self.chat(messages, temperature, max_tokens)

    @abstractmethod
    def chat_retry(
        self,
        messages: list[Message],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        retries: int = 3,
        backoff_sec: float = 1.5,
    ) -> ChatResponse:
        """Отправить запрос с повторными попытками."""
