from dataclasses import dataclass
from pathlib import Path

import pandas as pd

WORK_DIR = Path.cwd()
input_path = WORK_DIR / 'data' / 'input'
output_path = WORK_DIR / 'data' / 'output'
results_path = WORK_DIR / 'results'
output_path.mkdir(parents=True, exist_ok=True)
results_path.mkdir(exist_ok=True)

JOBS_JSON_PATH = input_path / 'jobs.jsonl'
GOLDEN_PATH = input_path / 'golden_nations.jsonl'
nations_experiments_path = results_path / 'nations_experiments.csv'
distinct_arrays_path = results_path / 'distinct_arrays.csv'


@dataclass(frozen=True)
class NationsResultName:
    """Experiment configuration encoded in the file name of a nations result df."""

    threshold: float
    llm_name: str | None


def nations_result_path(threshold: float, llm_name: str | None) -> Path:
    """Return the path of the result df of one experiment; `llm_name` is None when no LLM was used."""
    return output_path / f'nations_result_{threshold}_{llm_name or "no_llm"}.csv'


def list_nations_result_paths() -> list[Path]:
    """Return the paths of all the saved nations result dfs, sorted by name."""
    return sorted(output_path.glob('nations_result_*.csv'))


def parse_nations_result_path(path: Path) -> NationsResultName:
    """Read the experiment configuration back from the file name made by `nations_result_path`."""
    threshold, llm_name = path.stem.removeprefix('nations_result_').split('_', 1)
    return NationsResultName(float(threshold), None if llm_name == 'no_llm' else llm_name)


def load_jsonl(path: Path) -> pd.DataFrame:
    """Read a JSON Lines file into a DataFrame."""
    return pd.read_json(path, lines=True)
