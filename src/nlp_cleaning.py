import pandas as pd

from src.logging import setup_logger
from src.nlp.constants import NATION_LABELS, Stage
from src.nlp.embedding import assign_by_embedding
from src.nlp.evaluation import summarise
from src.nlp.llm_clients import CloudflareLlmClient, LlmClient
from src.nlp.llm_rounds import run_llm_round
from src.nlp.utils import build_base_df, unsure_values, update_df_with_assignments
from src.path import (
    JOBS_JSON_PATH,
    list_nations_result_paths,
    load_jsonl,
    nations_experiments_path,
    nations_result_path,
    parse_nations_result_path,
)

EMBEDDING_MODEL = 'sentence-transformers/LaBSE'


def clean_nation_pipeline(
    df: pd.DataFrame,
    threshold: float,
    model_name: str,
    llm_client_1: LlmClient | None = None,
    llm_client_2: LlmClient | None = None,
) -> pd.DataFrame:
    """Run the cascade on `nations` and return the golden-item df with the result of every stage.

    The base df has `job_id, value, correct`. Each stage (embedding, LLM round 1, LLM round 2) adds its
    `<stage>_label` and `<stage>_confidence` columns, filled only for the values that stage evaluated.
    The embedding evaluates every value; each LLM round only the values still `unsure`.
    A round with no client is skipped: its columns stay empty.
    """
    values = sorted(df['nations'].explode().dropna().unique())
    base_df = build_base_df(df, 'nations')

    assignments = assign_by_embedding(values, NATION_LABELS, threshold=threshold, model_name=model_name)
    base_df = update_df_with_assignments(base_df, assignments, Stage.EMBEDDING)

    assignments = run_llm_round(unsure_values(base_df), NATION_LABELS, client=llm_client_1, stage=Stage.LLM_ROUND_1)
    base_df = update_df_with_assignments(base_df, assignments, Stage.LLM_ROUND_1)

    assignments = run_llm_round(unsure_values(base_df), NATION_LABELS, client=llm_client_2, stage=Stage.LLM_ROUND_2)
    return update_df_with_assignments(base_df, assignments, Stage.LLM_ROUND_2)


def run_nation_experiments() -> None:
    """Run `clean_nation_pipeline` once per configuration and save each result df in the output folder.

    Without Cloudflare credentials the configurations that need the LLM are skipped with a warning,
    the embedding-only ones still run.
    """
    logger = setup_logger('nations')
    df = load_jsonl(JOBS_JSON_PATH)
    
    
    try:
        llama = CloudflareLlmClient('@cf/meta/llama-3.1-8b-instruct')
    except RuntimeError as error:
        llama = 'unset'
        logger.warning(f'No access to Cloudflare ({error}): LLM configurations are skipped, only the embedding runs')

    for threshold, llm_client_1 in ((0.80, None), (0.90, None), (0.95, None), (0.95, llama)):
        if llm_client_1 == 'unset':
            logger.warning(f'Skipping the configuration with threshold {threshold} and LLM: no Cloudflare access')
            continue
        result_df = clean_nation_pipeline(df, threshold, EMBEDDING_MODEL, llm_client_1=llm_client_1)
        llm_name = llm_client_1.model.split('/')[-1] if llm_client_1 else None
        result_df.to_csv(nations_result_path(threshold, llm_name), index=False, encoding='utf-8-sig')


def evaluate_nation_experiments() -> None:
    """Evaluate every saved result df on the golden set and save the summaries to one CSV.

    The threshold and the LLM name come from the file name, the embedding model is the same for all.
    """
    logger = setup_logger('nations')

    reports = []
    for result_path in list_nations_result_paths():
        configuration = parse_nations_result_path(result_path)
        report = summarise(
            result_path,
            embedding_model=EMBEDDING_MODEL,
            embedding_threshold=configuration.threshold,
            llm_model_1=configuration.llm_name,
            llm_model_2=None,
        )
        logger.info(f'Evaluation of {result_path.name}:\n{report}')
        reports.append(report)

    report_df = pd.DataFrame([report.to_row() for report in reports])
    report_df.to_csv(nations_experiments_path, index=False, encoding='utf-8-sig', na_rep='None')
    logger.info(f'Saved {len(reports)} experiments to {nations_experiments_path}')
