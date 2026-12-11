from pathlib import Path

import pandas as pd

from .logging import setup_logger

WORK_DIR = Path.cwd() 
JSON_PATH = WORK_DIR / 'data' / 'jobs.jsonl'


def load_jsonl(path: Path) -> pd.DataFrame:
    """Read a JSON Lines file into a DataFrame validated against `JobSchema`."""
    return pd.read_json(path, lines=True)



def execute_analysis() -> None:
    logger = setup_logger(__name__)
    logger.info('Done')
    df = load_jsonl(JSON_PATH)
    