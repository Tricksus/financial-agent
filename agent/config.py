from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES_PATH = ROOT / "categories.yaml"
DB_PATH = ROOT / "data" / "finance.db"
INPUT_DIR = ROOT / "input"

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:4b"
BATCH_SIZE = 12
