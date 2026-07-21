import os
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional

import pandas as pd
import tensorflow as tf

from src.postprocessing.post_hmm import run_hmm_and_episode_detection
from src.preprocessing.preprocessing import GesturePreprocessor
from src.preprocessing.normalizer import Normalizer
from src.utils.utils import GenericTools

from src.postprocessing.postproc_metrics import (
    build_results_dict,
    flatten_list,
    save_confusion_matrix,
    save_postproc_outputs,
)

SEQUENCE_NAME_RULE = {
    "S01": ("G1", "G2", "G3", "G4"),
    "S02": ("G1", "G4", "G2", "G3"),
    "S03": ("G1", "G4"),
    "S04": ("G1", "G2"),
    "S05": ("G1", "G2", "G3"),
}

MAPPING_GESTURE_RULE = {
    0: "G1",
    1: "G2",
    2: "G3",
    3: "G4",
    4: "G5",
    5: "T",
}

MAPPING_GESTURE_RULE_INV = {
    "G1": 0,
    "G2": 1,
    "G3": 2,
    "G4": 3,
    "G5": 4,
    "T": 5,
}


class PostProcessingExperimentRunner:
    def __init__(self, test_path: str):
        self.test_path = test_path
        self.tools = GenericTools()
        self.sequence_files = self._list_test_files()

    def _list_test_files(self) -> List[str]:
        list_of_files = self.tools.list_files_os_walk(self.test_path)
        return [i for i in list_of_files if "labeled_subject" in i]

    def _load_experiment_assets(self, experiment_uuid: str):
        base_dir = f"./output/{experiment_uuid}"

        with open(os.path.join(base_dir, "training_records.pkl"), "rb") as f:
            records = pickle.load(f)

        labels = list(records["labels"])
        model_path = os.path.join(base_dir, "best_model.keras")
        model = tf.keras.models.load_model(model_path)

        return labels, model

    def _process_single_file(
        self,
        file: str,
        experiment_uuid: str,
        frame_length: int,
        overlap: float,
        labels: List[str],
        model,
        normalizer_parameters: Optional[Dict[str, Any]] = None,
        filter_parameters: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:

        event_tracker = {}
        df_sample = pd.read_csv(file)
        metadata = self.tools.parse_filename_metadata_regex(file)

        event_tracker["target"] = metadata["target"]
        event_tracker["sequence"] = metadata["sequence"]
        event_tracker["target_sequence"] = SEQUENCE_NAME_RULE.get(metadata["sequence"])
        event_tracker["filename"] = file

        processor = GesturePreprocessor(
            apply_filter=False,
            experiment_id=experiment_uuid
        )

        try:
            X, y = processor.create_windows(
                [df_sample],
                frame_length=frame_length,
                overlap=overlap
            )

            y_base_from_ovp = self.tools.aggregate_overlap_labels_to_base(
                [MAPPING_GESTURE_RULE_INV[i] for i in y],
                frame_length,
                overlap
            )
            y_base_from_ovp = [MAPPING_GESTURE_RULE[i] for i in y_base_from_ovp]
            event_tracker["target_window"] = y_base_from_ovp

            if filter_parameters is not None:
                X = self.tools.apply_butterworth_filter(X, filter_parameters)

            if normalizer_parameters is not None:
                normalizer = Normalizer(**normalizer_parameters)
                X = normalizer.transform(X)

            pred = model.predict(X, verbose=0)

            use_overlap_aggregation = bool(overlap > 0)

            result = run_hmm_and_episode_detection(
                pred_proba=pred,
                labels=labels,
                frame_length=frame_length,
                sampling_rate_hz=100,
                overlap=overlap,
                use_overlap_aggregation=use_overlap_aggregation,
                min_episode_s=10.0,
                max_episode_s=40.0,
                required_labels=("G1", "G3"),
                g5_label="G5",
            )

            event_tracker["ingestion"] = result.episode.is_ingestion
            event_tracker["windows"] = [MAPPING_GESTURE_RULE[i] for i in result.y_viterbi]
            event_tracker["pred_sequence"] = self.tools.get_unique_gestures(result.y_viterbi)

            return event_tracker

        except Exception as e:
            print(f"[ERROR] file={file} experiment={experiment_uuid}: {e}")
            return None

    def run_experiment(
        self,
        experiment_uuid: str,
        frame_length: int,
        overlap: float,
        batch_size: float,
        lstm_units: float,
        dropout: float,
        features_preset: str,
        normalizer_parameters: Optional[Dict[str, Any]] = None,
        filter_parameters: Optional[Dict[str, Any]] = None,
        max_workers: int = 1,
    ) -> Dict[str, Any]:

        labels, model = self._load_experiment_assets(experiment_uuid)
        events = []

        if max_workers <= 1:
            for file in self.sequence_files:
                event = self._process_single_file(
                    file=file,
                    experiment_uuid=experiment_uuid,
                    frame_length=frame_length,
                    overlap=overlap,

                    labels=labels,
                    model=model,

                    normalizer_parameters=normalizer_parameters,
                    filter_parameters=filter_parameters,
                )
                if event is not None:
                    events.append(event)
        else:
            # ThreadPool evita copiar modelo entre processos.
            # Em TensorFlow isso tende a ser mais seguro que multiprocessing bruto.
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        self._process_single_file,
                        file,
                        experiment_uuid,
                        frame_length,
                        overlap,
                        labels,
                        model,
                        normalizer_parameters,
                        filter_parameters,
                    )
                    for file in self.sequence_files
                ]

                for future in as_completed(futures):
                    event = future.result()
                    if event is not None:
                        events.append(event)

        results = build_results_dict(
            experiment_uuid=experiment_uuid,
            frame_length=frame_length,
            overlap=overlap,
            batch_size=batch_size,
            lstm_units= lstm_units,
            dropout=dropout,
            features_preset=features_preset,
            events=events,
        )

        posproc_dir = f"./output/{experiment_uuid}/posproc"
        save_postproc_outputs(results, posproc_dir)

        target_windows = flatten_list([event["target_window"] for event in events])
        predicted_windows = flatten_list([event["windows"] for event in events])
        save_confusion_matrix(
            target_windows,
            predicted_windows,
            os.path.join(posproc_dir, "confusion_matrix_windows.png")
        )

        return results