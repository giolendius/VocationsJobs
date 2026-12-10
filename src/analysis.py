from pathlib import Path

import pandas as pd
from pandera.typing import DataFrame

from .types import JobSchema

JSON_PATH = Path.cwd() / 'data' / 'jobs.jsonl'


def load_jsonl(path: Path) -> DataFrame[JobSchema]:
    """Read a JSON Lines file into a DataFrame validated against `JobSchema`."""
    return JobSchema.validate(pd.read_json(path, lines=True))


def execute_analysis():
    df = load_jsonl(JSON_PATH)
