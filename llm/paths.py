"""Common folder paths, so every script finds data and models the same way."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"      # saved checkpoints (git-ignored)
OUTPUTS_DIR = ROOT / "outputs"    # plots from your own runs (git-ignored)

VERDICT_PATH = DATA_DIR / "the-verdict.txt"


def read_verdict():
    with open(VERDICT_PATH, "r", encoding="utf-8") as f:
        return f.read()
