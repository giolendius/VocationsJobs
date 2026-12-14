import logging
import sys


def setup_logger(name: str = 'voc_jb', level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing to stdout; safe to call more than once."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter('%(asctime)s | %(levelname)-8s | %(name)-10s | %(message)s')
        )
        logger.addHandler(handler)
    return logger
