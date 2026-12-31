import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

PROJECT_DEVICE = os.getenv("PROJECT_DEVICE", "")

_cfg_path = Path(__file__).parent.parent / "config.yaml"
with open(_cfg_path) as f:
    _cfg = yaml.safe_load(f)

DATA = _cfg["data"]
TUNING = _cfg["tuning"]
SEQUENCES = _cfg.get("sequences", {})
WAVE_SEQ = _cfg.get("wave_seq", {})
SERVING = _cfg.get("serving", {})
HARDWARE = _cfg.get("hardware", {})
XGB_DEVICE = os.getenv("HEARTWAVEML_XGB_DEVICE") or (
    "cuda" if PROJECT_DEVICE.lower() == "cuda" else HARDWARE.get("xgb_device", "cpu")
)
