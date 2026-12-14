from pathlib import Path

import pandas as pd

from .logging import setup_logger

WORK_DIR = Path.cwd() 
JOBS_JSON_PATH = WORK_DIR / 'data' / 'jobs.jsonl'

GOLDEN_PATH = WORK_DIR / 'data' / 'golden_nations.jsonl'
output_path = WORK_DIR / 'output' / 'nations_experiments.csv'
output_path.parent.mkdir(exist_ok=True)

def load_jsonl(path: Path) -> pd.DataFrame:
    """Read a JSON Lines file into a DataFrame validated against `JobSchema`."""
    return pd.read_json(path, lines=True)
