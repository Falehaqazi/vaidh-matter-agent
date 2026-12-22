"""Settings. Everything can be overridden with environment variables (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("VAIDH_DATA", ROOT.parent / "VAIDH_Agentic_AI_Data_230"))
RUNS = Path(os.environ.get("VAIDH_RUNS", ROOT / "runs"))

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "local")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "170"))
