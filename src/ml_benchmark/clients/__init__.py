from ml_benchmark.clients.base import BaseClient, Message, ChatResponse
from ml_benchmark.clients.yandex_cloud import YandexCloudClient

# === Регистрация кастомных клиентов ===
# Добавьте свои клиенты здесь. Каждый должен наследовать BaseClient.
# Файлы кладутся в clients/custom/ (эта папка в .gitignore).
CUSTOM_CLIENTS: dict[str, type] = {}

try:
    from ml_benchmark.clients.custom.zeliboba import ZelibobaClient
    CUSTOM_CLIENTS["zeliboba"] = ZelibobaClient
except ImportError:
    pass

try:
    from ml_benchmark.clients.custom.eliza import ElizaClient
    CUSTOM_CLIENTS["eliza"] = ElizaClient
except ImportError:
    pass
# === Конец регистрации ===

__all__ = [
    "BaseClient",
    "Message",
    "ChatResponse",
    "YandexCloudClient",
    "CUSTOM_CLIENTS",
]
