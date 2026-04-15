import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
GEMINI_ANALYSIS_MODEL = os.getenv("GEMINI_ANALYSIS_MODEL") or GEMINI_MODEL

RPM_LIMIT = int(os.getenv("RPM_LIMIT", "8"))
RPD_LIMIT = int(os.getenv("RPD_LIMIT", "400"))

RUNS_DIR = Path(os.getenv("RUNS_DIR", str(BASE_DIR / "runs"))).resolve()
QUOTA_STATE_PATH = RUNS_DIR / "quota_state.json"
RUNS_INDEX_PATH = RUNS_DIR / "runs_index.csv"

SENTIMENT_BATCH_SIZE = int(os.getenv("SENTIMENT_BATCH_SIZE", "12"))

PROMPT_VERSION = "1.0.0"
