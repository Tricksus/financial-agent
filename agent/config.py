import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES_PATH = ROOT / "categories.yaml"
DB_PATH = ROOT / "data" / "finance.db"
INPUT_DIR = ROOT / "input"

# Ключи и настройки читаются из .env (см. .env.example). Файл в git не попадает.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _int_env(name, default):
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


BATCH_SIZE = _int_env("BATCH_SIZE", 12)

# Какой провайдер LLM использовать: anthropic | deepseek | ollama | auto.
# auto — первый, для которого есть ключ; иначе локальная Ollama.
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5").strip()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()

PROVIDERS = ("anthropic", "deepseek", "ollama")

# Цены за миллион токенов (вход, выход), доллары. Нужны только для того, чтобы
# показать пользователю стоимость импорта; на логику не влияют.
PRICES = {
    "deepseek-v4-flash": (0.14, 0.28),
    "deepseek-v4-pro": (0.435, 0.87),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}

PROVIDER_TITLES = {
    "anthropic": "Claude (Anthropic API)",
    "deepseek": "DeepSeek (API)",
    "ollama": "Ollama (локально)",
}

SOURCE_TITLES = {
    "memory": "память",
    "rule": "правила",
    "mcc": "MCC",
    "llm": "LLM",
    "weak": "не определено",
    "none": "не определено",
}
