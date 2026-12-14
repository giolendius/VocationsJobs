import pandas as pd

from src.logging import setup_logger
from src.nlp.constants import NATION_LABELS
from src.nlp.embedding import assign_by_embedding
from src.nlp.evaluation import EvaluationReport, build_comparison, summarise
from src.nlp.llm_rounds import llm_round_1, llm_round_2
from src.path import JOBS_JSON_PATH, load_jsonl, output_path


def clean_nation_pipeline(df: pd.DataFrame, threshold: float, model_name: str) -> EvaluationReport:
    """Run the cascade on `nations` (embedding, LLM round 1, LLM round 2) and evaluate it on the golden set.

    The LLM rounds get no client yet (model choice pending), so they are skipped.
    """
    values = sorted(df['nations'].explode().dropna().unique())

    assignments = assign_by_embedding(values, NATION_LABELS, threshold=threshold, model_name=model_name)
    assignments = llm_round_1(assignments, NATION_LABELS, client=None)
    assignments = llm_round_2(assignments, NATION_LABELS, client=None)

    comparison_df = build_comparison(df, 'nations', assignments)
    return summarise(
        comparison_df,
        embedding_model=model_name,
        embedding_threshold=threshold,
        llm_model_1=None,
        llm_model_2=None,
    )


def cleaning_nation_comparison() -> None:
    """Run `clean_nation` with three embedding thresholds and save the three summaries to one CSV."""
    logger = setup_logger('nations')
    df = load_jsonl(JOBS_JSON_PATH)

    reports = []
    for threshold in (0.80, 0.90, 0.95):
        report = clean_nation_pipeline(df, threshold=threshold, model_name='sentence-transformers/LaBSE')
        logger.info(f'Evaluation on golden set:\n{report}')
        reports.append(report)

    report_df = pd.DataFrame([report.to_row() for report in reports])
    report_df.to_csv(output_path, index=False, encoding='utf-8-sig', na_rep='None')
    logger.info(f'Saved {len(reports)} experiments to {output_path}')