from typing import Protocol

from pydantic import BaseModel

from ..logging import setup_logger
from .constants import Confidence, Stage
from .utils import Assignment, Label, RawValue


class LlmLabel(BaseModel):
    """Structured answer the LLM must return for one value."""

    value: RawValue
    label: Label | None
    confidence: Confidence


class LlmClient(Protocol):
    """Any LLM backend. The model is not chosen yet: implement this to plug one in."""

    def assign_labels(self, values: list[RawValue], labels: list[Label]) -> list[LlmLabel]:
        """Return one `LlmLabel` per value, choosing each label from `labels`."""
        ...


def llm_round_1(
    assignments: list[Assignment], labels: list[Label], client: LlmClient | None = None
) -> list[Assignment]:
    """Round 1, small model: relabel only the `unsure` values left by the embedding stage."""
    return _run_llm_round(assignments, labels, client, Stage.LLM_ROUND_1)


def llm_round_2(
    assignments: list[Assignment], labels: list[Label], client: LlmClient | None = None
) -> list[Assignment]:
    """Round 2, large model: relabel only the values still `unsure` after round 1.

    Values still `unsure` after this round are left for human review.
    """
    return _run_llm_round(assignments, labels, client, Stage.LLM_ROUND_2)


def _run_llm_round(
    assignments: list[Assignment], labels: list[Label], client: LlmClient | None, stage: Stage
) -> list[Assignment]:
    """Send the `unsure` values to `client` and replace their assignments with its answers.

    With no client the round is skipped. An answer whose label is not in `labels` stays `unsure`.
    """
    logger = setup_logger(__name__)
    unsure = [assignment.value for assignment in assignments if assignment.confidence is Confidence.UNSURE]
    if client is None or not unsure:
        logger.info(f'{stage}: skipped ({len(unsure)} unsure values, client: {client})')
        return assignments

    answers = {answer.value: answer for answer in client.assign_labels(unsure, labels)}
    updated = []
    for assignment in assignments:
        answer = answers.get(assignment.value)
        if assignment.confidence is Confidence.SURE or answer is None:
            updated.append(assignment)
            continue
        label_is_valid = answer.label in labels
        updated.append(Assignment(
            value=assignment.value,
            label=answer.label if label_is_valid else None,
            confidence=answer.confidence if label_is_valid else Confidence.UNSURE,
            stage=stage,
        ))
    still_unsure = sum(assignment.confidence is Confidence.UNSURE for assignment in updated)
    logger.info(f'{stage}: {len(unsure)} sent, {still_unsure} still unsure')
    return updated
