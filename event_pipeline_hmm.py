import os
import sys
import re
import pickle
import pandas as pd
import tensorflow as tf

from src.postprocessing.post_hmm import run_hmm_and_episode_detection
from src.preprocessing.preprocessing import GesturePreprocessor
from src.preprocessing.normalizer import Normalizer
from src.utils.utils import GenericTools
import matplotlib.pyplot as plt


plt.style.available
plt.style.use('default')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

PATH = '/home/mnrylo/Documents/AnotacaoDataset2/labeled_output'

SEQUENCE_NAME_RULE = {
    "S01":("G1","G2","G3","G4"),
    "S02":("G1","G4","G2","G3"),
    "S03":("G1","G4"),
    "S04":("G1","G2"),
    "S05":("G1","G2","G3")
}

MAPPING_GESTURE_RULE = {
    0:'G1',
    1:'G2',
    2:'G3',
    3:'G4',
    4:'G5',
    5:'T',
}

MAPPING_GESTURE_RULE_INV = {
    'G1':0,
    'G2':1,
    'G3':2,
    'G4':3,
    'G5':4,
    'T':5,
}
def run(file, cfg):
    print("Processing File:", file)
    event_tracker = {}
    window_targets = []
    df_sample = pd.read_csv(file)
    metadata = tools.parse_filename_metadata_regex(file)
    print(metadata)

    event_tracker["target"] = metadata["target"]
    event_tracker["sequence"] = metadata["sequence"]

    event_tracker["target_sequence"] = SEQUENCE_NAME_RULE.get(metadata["sequence"])

    event_tracker["filename"] = file

    processor = GesturePreprocessor(apply_filter=False, experiment_id=cfg['experiment_uuid'])

    normalizer_parameters = cfg.get('normalizer', None)
    filter_parameters = cfg.get('filter', None)

    with open(f'./output/{cfg["experiment_uuid"]}/training_records.pkl', 'rb') as f:
        records = pickle.load(f)
    labels = records['labels']

    model_path = f"./output/{cfg['experiment_uuid']}/best_model.keras"
    model = tf.keras.models.load_model(model_path)
    # model.summary()

    try:
        X, y = processor.create_windows([df_sample], frame_length=cfg['frame_length'], overlap=cfg['overlap'])

        y_base_from_ovp = tools.aggregate_overlap_labels_to_base([MAPPING_GESTURE_RULE_INV[i] for i in y], cfg['frame_length'], cfg['overlap'])
        y_base_from_ovp = [MAPPING_GESTURE_RULE[i] for i in y_base_from_ovp]
        event_tracker["target_window"] = y_base_from_ovp



        window_targets.extend(list(y_base_from_ovp))
        if filter_parameters is not None:
            X = tools.apply_butterworth_filter(X, filter_parameters)
        if normalizer_parameters is not None:
            normalizer = Normalizer(**normalizer_parameters)
            X = normalizer.transform(X)
        pred = model.predict(X)

        result = run_hmm_and_episode_detection(
            pred_proba=pred,
            labels=list(labels),
            frame_length=cfg['frame_length'],
            sampling_rate_hz=100,
            overlap=cfg['overlap'],
            use_overlap_aggregation=True,  # recomendado se X foi gerado com overlap
            min_episode_s=10.0,
            max_episode_s=40.0,
            required_labels=("G1", "G3"),  # G4 opcional
            g5_label="G5"
        )

        event_tracker["ingestion"] = result.episode.is_ingestion
        event_tracker["windows"] = [MAPPING_GESTURE_RULE[i] for i in result.y_viterbi]
        event_tracker['pred_sequence'] = tools.get_unique_gestures(result.y_viterbi)

        return event_tracker

    except Exception as e:
        print(e)



if __name__ == '__main__':
    print("Running Post-processing pipeline")

    tools = GenericTools()
    cfg = {
        "experiment_uuid": '9a1c9671-9da7-4862-81fb-be71e7a827d9',
        "frame_length": 75,
        "overlap": 0.5,
    }

    list_of_files = tools.list_files_os_walk(PATH)
    sequence_files = [i for i in list_of_files if 'labeled_subject' in i]
    events = []
    for file in sequence_files:
        event = run(file, cfg)
        events.append(event)
        print(event)

    with open('processed_output_hmm.pkl', 'wb') as f:
        pickle.dump(events, f)







