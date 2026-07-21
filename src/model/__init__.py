# import logging
# import sys
# from src.model.random_forest_model import *
# from src.model.random_forest_model_bin import *
# from src.model.svm_model import *
# from src.model.nn_model import *
# logger = logging.getLogger(__name__)


# def model(cfg):
#     logger.info(f"Model Training: {cfg['name']}")

#     class_ = getattr(sys.modules[__name__], cfg['name'])
#     run_loader = class_(cfg)
#     print(run_loader)
#     # run_loader.prepare_features()
