import logging
import sys
from src.utils.aux_functions import *

logger = logging.getLogger(__name__)


def loader(cfg):
    logger.info(f"Loading dataset {cfg['name']}")
    class_ = getattr(sys.modules[__name__], cfg['loader'])
    run_loader = class_(cfg)
    run_loader.dataset_loader()
