# import logging
# import sys
# from src.preprocessing.feature_extraction import *

# logger = logging.getLogger(__name__)


# def extractor(cfg):
#     logger.info(f"Extracting Features {cfg['name']}")
#     class_ = getattr(sys.modules[__name__], cfg['extractor'])
#     run_loader = class_(cfg)
#     run_loader.prepare_features()
