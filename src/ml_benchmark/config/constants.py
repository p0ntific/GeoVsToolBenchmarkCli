"""Константы и дефолтные значения."""

# Маппинг label → tool
LABEL_TO_TOOL = {
    "GEO": "ResolveEntities",
    "TAG": "SearchTags",
}

TOOL_TO_LABEL = {v: k for k, v in LABEL_TO_TOOL.items()}

# Допустимые labels
VALID_LABELS = {"GEO", "TAG"}

# Дефолтные пути (относительно корня проекта)
DEFAULT_ARTIFACTS_DIR = "artifacts"
DEFAULT_SAVES_DIR = "saves"
DEFAULT_CONFIGS_DIR = "configs"

# Дефолтные параметры
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT = 120
DEFAULT_DELAY = 0.5
DEFAULT_RETRIES = 3
DEFAULT_TRAIN_RATIO = 0.67
DEFAULT_SEED = 42
DEFAULT_BENCHMARK_COUNT = 1500
DEFAULT_BATCH_SIZE = 100

# API URLs (Yandex Cloud — встроенный провайдер)
YC_FOUNDATION_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
YC_IAM_URL = "https://iam.api.cloud.yandex.net/iam/v1/tokens"
