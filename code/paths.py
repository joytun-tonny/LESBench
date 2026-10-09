"""Locations of the data, the released results and new run outputs."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
RUNS_DIR = os.path.join(ROOT, "runs")
MANIFEST = os.path.join(DATA_DIR, "MANIFEST.json")
API_KEYS = os.path.join(ROOT, "api_keys.local.json")
os.makedirs(RUNS_DIR, exist_ok=True)
