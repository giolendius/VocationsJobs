from dataclasses import asdict, dataclass

import pandas as pd

from src.path import GOLDEN_PATH, load_jsonl

from .constants import Confidence
from .utils import Assignment


@dataclass(frozen=True)
class EvaluationReport:
    """Counts of the comparison between the cascade output and the golden set, per item (job x value).

    An LLM model of `None` means that round was skipped.
    """

    embedding_model: str
    embedding_threshold: float
    llm_model_1: str | None
    llm_model_2: str | None
    total_items: int
    sure: int
    unsure: int
    correct: int
    incorrect: int
    sure_correct: int
    sure_incorrect: int

    def __str__(self) -> str:
        def share(part: int, whole: int) -> str:
            return f'{part:>5} ({part / whole:.1%})' if whole else f'{part:>5}'

        return '\n'.join([
            f'embedding model:     {self.embedding_model}',
            f'embedding threshold: {self.embedding_threshold}',
            f'LLM model 1:         {self.llm_model_1}',
            f'LLM model 2:         {self.llm_model_2}',
            f'total items:    {self.total_items:>5}',
            f'sure:           {share(self.sure, self.total_items)}',
            f'unsure:         {share(self.unsure, self.total_items)}',
            f'correct:        {share(self.correct, self.total_items)}',
            f'incorrect:      {share(self.incorrect, self.total_items)}',
            f'sure correct:   {share(self.sure_correct, self.sure)}',
            f'sure incorrect: {share(self.sure_incorrect, self.sure)}',
        ])

    def to_row(self) -> dict[str, str | float | int | None]:
        """Flatten the report for a CSV row: each group of counts is followed by its `_pct` columns.

        `sure`, `unsure`, `correct` and `incorrect` are percentages of the total items;
        `sure_correct` and `sure_incorrect` are percentages of the `sure` items.
        """
        def pct(part: int, whole: int) -> float | None:
            return round(100 * part / whole, 1) if whole else None

        row = asdict(self)
        groups = (
            (('sure', 'unsure'), self.total_items),
            (('correct', 'incorrect'), self.total_items),
            (('sure_correct', 'sure_incorrect'), self.sure),
        )
        for names, whole in groups:
            for name in names:
                row[f'{name}_pct'] = pct(row[name], whole)
        ordered = [name for names, _ in groups for name in (*names, *(f'{n}_pct' for n in names))]
        return {key: row[key] for key in [*list(row)[:5], *ordered]}



def build_comparison(
    df: pd.DataFrame, column: str, assignments: list[Assignment]) -> pd.DataFrame:
    """Return one row per golden item (job x value) with columns
    `job_id, value, correct, predicted, confidence, stage`.

    `predicted` is the label proposed even when the item is `unsure`.
    """
    golden = load_jsonl(GOLDEN_PATH)
    items = (
        golden.merge(df[['id', column]], left_on='job_id', right_on='id')
        .explode([column, 'correct_nation'])
        .rename(columns={column: 'value', 'correct_nation': 'correct'})
    )
    predictions = pd.DataFrame([asdict(assignment) for assignment in assignments]).rename(
        columns={'label': 'predicted'}
    )
    return items.merge(predictions, on='value')[['job_id', 'value', 'correct', 'predicted', 'confidence', 'stage']]


def summarise(
    comparison: pd.DataFrame,
    embedding_model: str,
    embedding_threshold: float,
    llm_model_1: str | None,
    llm_model_2: str | None,
) -> EvaluationReport:
    """Count sure/unsure and correct/incorrect items, overall and among the `sure` ones."""
    is_sure = comparison['confidence'] == Confidence.SURE
    is_correct = comparison['predicted'] == comparison['correct']
    return EvaluationReport(
        embedding_model=embedding_model,
        embedding_threshold=embedding_threshold,
        llm_model_1=llm_model_1,
        llm_model_2=llm_model_2,
        total_items=len(comparison),
        sure=int(is_sure.sum()),
        unsure=int((~is_sure).sum()),
        correct=int(is_correct.sum()),
        incorrect=int((~is_correct).sum()),
        sure_correct=int((is_sure & is_correct).sum()),
        sure_incorrect=int((is_sure & ~is_correct).sum()),
    )
