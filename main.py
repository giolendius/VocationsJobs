from src.analysis import execute_analysis
from src.logging import setup_logger

if __name__=='__main__':
    logger = setup_logger('main')
    logger.info('Starting analysis')
    execute_analysis()