import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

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
