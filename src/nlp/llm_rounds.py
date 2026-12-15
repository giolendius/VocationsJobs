from ..logging import setup_logger
from .constants import Confidence, Stage
from .llm_clients import LlmClient
from .utils import Assignment, Label, RawValue


def run_llm_round(
    values: list[RawValue], labels: list[Label], client: LlmClient | None, stage: Stage
) -> list[Assignment]:
    """Send `values` to `client` and return one assignment per value, or `[]` if there is no client.

    An answer whose label is not in `labels` becomes an `unsure` assignment with no label.
    """
    logger = setup_logger(__name__)
    if client is None or not values:
        logger.info(f'{stage}: skipped ({len(values)} unsure values, client: {client and client.model})')
        return []

    assignments = []
    for answer in client.assign_labels(values, labels):
        label_is_valid = answer.label in labels
        assignments.append(Assignment(
            value=answer.value,
            label=answer.label if label_is_valid else None,
            confidence=answer.confidence if label_is_valid else Confidence.UNSURE,
            stage=stage,
        ))
    still_unsure = sum(assignment.confidence is Confidence.UNSURE for assignment in assignments)
    logger.info(f'{stage}: {len(values)} sent, {still_unsure} still unsure')
    return assignments
