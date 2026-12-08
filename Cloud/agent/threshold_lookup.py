"""Tool #1: lookup_threshold - tra truc tiep threshold.json (flat, khong chia giai doan)."""
import json
from pathlib import Path

THRESHOLD_PATH = Path(__file__).parent.parent / "data" / "threshold.json"

_cache = None


def _load():
    global _cache
    if _cache is None:
        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            _cache = json.load(f)
    return _cache


def lookup_threshold(feature_name: str) -> dict:
    """Tra nguong cho 1 feature (vd 'ph', 'ec', 'soil_humidity').
    Tra ve {} neu khong co - Agent phai tu xu ly, khong bia gia tri."""
    return _load().get(feature_name, {})


def lookup_all_thresholds() -> dict:
    return _load()


if __name__ == "__main__":
    print(lookup_threshold("ec"))
    print(lookup_threshold("khong_ton_tai"))  # -> {}
