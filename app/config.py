import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "storage" / "chroma"
DB_PATH = ROOT / "storage" / "medicare.db"
LLM_MODEL = os.getenv("LLM_MODEL", "openrouter/free")
MAX_DENSE_DISTANCE = float(os.getenv("MAX_DENSE_DISTANCE", "1.15"))
EMERGENCY_NUMBERS = "112 (India) / 911 (US) / your local emergency number"
