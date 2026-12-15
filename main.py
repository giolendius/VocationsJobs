from dotenv import load_dotenv

from src.logging import setup_logger
from src.nlp_cleaning import evaluate_nation_experiments, run_nation_experiments

if __name__ == '__main__':
    load_dotenv()
    logger = setup_logger('main')
    logger.info('Starting analysis')
    run_nation_experiments()
    evaluate_nation_experiments()
