import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.path import GOLDEN_PATH, load_jsonl

from .constants import Confidence, Stage

RawValue = str
Label = str


@dataclass(frozen=True)
class Assignment:
    """Label given to one raw value by one stage of the cascade.

    `score` is the cosine similarity for the embedding stage, None for the LLM rounds.
    """

    value: RawValue
    label: Label | None
    confidence: Confidence
    stage: Stage
    score: float | None = None


def normalise_value(value: str) -> str:
    """Apply Unicode NFKC, strip gender tags such as `(M/F/D)`, collapse spaces and lowercase."""
    value = unicodedata.normalize('NFKC', value)
    value = re.sub(r'\((?:[mfwdx]\s*/\s*)+[mfwdx]\)', ' ', value, flags=re.IGNORECASE)
    return ' '.join(value.split()).lower()


def build_base_df(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return one row per golden item (job x value) with columns `job_id, value, correct`."""
    golden = load_jsonl(GOLDEN_PATH)
    return (
        golden.merge(df[['id', column]], left_on='job_id', right_on='id')
        .explode([column, 'correct_nation'])
        .rename(columns={column: 'value', 'correct_nation': 'correct'})[['job_id', 'value', 'correct']]
        .reset_index(drop=True)
    )


def update_df_with_assignments(df: pd.DataFrame, assignments: list[Assignment], stage: Stage) -> pd.DataFrame:
    """Add the `<stage>_label` and `<stage>_confidence` columns of one stage.

    Items whose value is not in `assignments` (not evaluated by this stage) get NaN in the two columns.
    With no assignments (round skipped) the two columns are all empty.
    """
    label_column, confidence_column = f'{stage}_label', f'{stage}_confidence'
    stage_table = pd.DataFrame(
        [{'value': a.value, label_column: a.label, confidence_column: a.confidence} for a in assignments],
        columns=['value', label_column, confidence_column],
    )
    return df.merge(stage_table, on='value', how='left')


def current_results(df: pd.DataFrame) -> pd.DataFrame:
    """Return the `label` and `confidence` of each row, taken from the last stage that evaluated it.

    Computed on the fly from the stage columns, so the df keeps no column for it.
    """
    label = pd.Series(pd.NA, index=df.index, dtype='object')
    confidence = label.copy()
    for stage in Stage:
        if f'{stage}_confidence' not in df:
            continue
        evaluated = df[f'{stage}_confidence'].notna()
        label = df[f'{stage}_label'].where(evaluated, label)
        confidence = df[f'{stage}_confidence'].where(evaluated, confidence)
    return pd.DataFrame({'label': label, 'confidence': confidence})


def unsure_values(df: pd.DataFrame) -> list[RawValue]:
    """Return the distinct values still `unsure` after the last stage: the ones to send to the next round."""
    unsure = current_results(df)['confidence'] == Confidence.UNSURE
    return df.loc[unsure, 'value'].drop_duplicates().tolist()


def apply_mapping(df: pd.DataFrame, column: str, assignments: list[Assignment]) -> pd.DataFrame:
    """Add `<column>_clean`, where each raw value is replaced by its label.

    Values still `unsure` become None, so they stay visible for human review.
    """
    mapping: dict[RawValue, Label | None] = {
        assignment.value: assignment.label if assignment.confidence is Confidence.SURE else None
        for assignment in assignments
    }
    return df.assign(**{
        f'{column}_clean': df[column].map(lambda values: [mapping.get(value) for value in values])
    })


def save_assignments(assignments: list[Assignment], path: Path) -> None:
    """Write the mapping table `raw value -> label` with confidence, stage and score to CSV."""
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame([asdict(assignment) for assignment in assignments]).to_csv(
        path, index=False, encoding='utf-8-sig'
    )
