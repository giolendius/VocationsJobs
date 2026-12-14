from sentence_transformers import SentenceTransformer

from ..logging import setup_logger
from .constants import Confidence, Stage
from .utils import Assignment, Label, RawValue, normalise_value


def assign_by_embedding(
    values: list[RawValue],
    labels: list[Label],
    threshold: float = 0.8,
    model_name: str = 'sentence-transformers/LaBSE',
) -> list[Assignment]:
    """Give each value the label with the highest cosine similarity.

    Values and labels are normalised and embedded with a multilingual encoder, so no translation
    is needed. A value is `sure` when its best similarity reaches or exceeds `threshold`, `unsure` otherwise.
    """
    logger = setup_logger(__name__)
    logger.info(f'Embedding {len(values)} values against {len(labels)} labels with {model_name}')
    model = SentenceTransformer(model_name)
    value_vectors = model.encode([normalise_value(value) for value in values], normalize_embeddings=True)
    label_vectors = model.encode([normalise_value(label) for label in labels], normalize_embeddings=True)
    similarities = value_vectors @ label_vectors.T

    assignments = []
    for value, label_similarities in zip(values, similarities, strict=True):
        best = int(label_similarities.argmax())
        score = float(label_similarities[best])
        assignments.append(Assignment(
            value=value,
            label=labels[best],
            confidence=Confidence.SURE if score >= threshold else Confidence.UNSURE,
            stage=Stage.EMBEDDING,
            score=score,
        ))
    unsure = sum(assignment.confidence is Confidence.UNSURE for assignment in assignments)
    logger.info(f'Embedding: {len(values) - unsure} sure, {unsure} unsure (threshold {threshold})')
    return assignments
