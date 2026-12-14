from src.logging import setup_logger
from src.nlp_cleaning import cleaning_nation_comparison

if __name__ == '__main__':
    logger = setup_logger('main')
    logger.info('Starting analysis')
    cleaning_nation_comparison()
