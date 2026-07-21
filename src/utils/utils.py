import os
import numpy as np
import importlib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from typing import List, Tuple
import random
import pandas as pd
from scipy.signal import butter, filtfilt
import re
from collections import Counter

class GenericTools:
    @staticmethod
    def train_test_split_sequences(
            sequences: List[pd.DataFrame], test_ratio: float = 0.2, seed: int = 42
    ) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        random.seed(seed)
        np.random.seed(seed)
        indices = np.arange(len(sequences))
        np.random.shuffle(indices)

        split_point = int(len(indices) * (1 - test_ratio))
        train_indices = indices[:split_point]
        test_indices = indices[split_point:]

        train_sequences = [sequences[i] for i in train_indices]
        test_sequences = [sequences[i] for i in test_indices]

        return train_sequences, test_sequences

    @staticmethod
    def create_folder(folder_path):
        if not os.path.exists(folder_path):
            try:
                os.makedirs(folder_path)
                print(f"Folder '{folder_path}' created successfully.")
            except FileExistsError:
                print(f"Folder '{folder_path}' already exists.")
            except PermissionError:
                print(f"Permission denied: Unable to create '{folder_path}'.")
            except Exception as e:
                print(f"An error occurred: {e}")

    @staticmethod
    def set_global_determinism(seed):
        def set_seeds(seed):
            os.environ['PYTHONHASHSEED'] = str(seed)
            random.seed(seed)
            tf.random.set_seed(seed)
            np.random.seed(seed)

        set_seeds(seed=seed)

        os.environ['TF_DETERMINISTIC_OPS'] = '1'
        os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)

    @staticmethod
    def load_class(full_path: str):
        module_path, class_name = full_path.rsplit('.', 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    @staticmethod
    def categorical_labels(y_raw, frame_length, num_classes, mode='single'):
        """
        Converte um vetor de labels (por sequência) em vetores por frame,
        replicando o label da sequência para todos os frames.
        """
        if mode == 'expand':
            y_expanded = np.repeat(y_raw[:, np.newaxis], frame_length, axis=1)
            return to_categorical(y_expanded, num_classes=num_classes)
        else:
            return to_categorical(y_raw, num_classes=num_classes)


    @staticmethod
    def split_dataset(X, y, val_size, seed=42):
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)
        return X_train, X_val, y_train, y_val

    @staticmethod
    def apply_butterworth_filter(data: np.ndarray, params) -> np.ndarray:
        """
        Apply a Butterworth filter to batched time-series windows.

        Parameters
        ----------
        data : np.ndarray
            Input array of shape (N, T, C)
            - N = number of windows
            - T = number of samples per window (e.g., 100)
            - C = number of channels (e.g., 6: acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z)

        params : dict
            Dictionary with filter configuration:
            {
                "filter_type": "lowpass" | "highpass" | "bandpass",
                "order": int,
                "cutoff": float | tuple,
                "fs": float   # Sampling frequency (Hz)
            }

        Returns
        -------
        np.ndarray
            Filtered data with same shape as input (N, T, C).
        """
        filter_type = params.get("filter_type", "lowpass")
        order = params.get("order", 4)
        cutoff = params.get("cutoff", 0.3)  # Hz
        fs = params.get("fs", 100.0)        # Hz

        nyq = 0.5 * fs

        # Normalize cutoff frequencies
        if isinstance(cutoff, (list, tuple)):
            normal_cutoff = [c / nyq for c in cutoff]
        else:
            normal_cutoff = cutoff / nyq

        # Design filter
        b, a = butter(order, normal_cutoff, btype=filter_type, analog=False)

        # Apply filter across all windows & channels
        N, T, C = data.shape
        filtered = np.zeros_like(data)

        for i in range(N):
            for j in range(C):
                filtered[i, :, j] = filtfilt(b, a, data[i, :, j])

        return filtered

    @staticmethod
    def create_subsequences(df, conf):
        def get_hash(input: list):
            if len(input) > 1:
                np.random.seed(42)
                random_index = np.random.randint(0, len(input))
                # Access the element at the random index
                random_element = input[random_index]
            elif len(input) == 1:
                random_element = input[0]

            else:
                print('Error getting hash')
                random_element = None
            return random_element

        available_gestures = dict()
        for gesture in df.Gesto.unique():
            df_gesture = df[df.Gesto == gesture]
            unique_hash = df_gesture.Hash.unique()
            available_gestures[gesture] = unique_hash

        subsequences = []

        for conf_item in conf:
            output_hash_sequence = list()
            sequence_conf = conf_item['sequence']
            for i in np.arange(len(sequence_conf)):
                gesture = sequence_conf[i]
                gesture_hash = get_hash(available_gestures[gesture])
                output_hash_sequence.append(gesture_hash)
            df_temp = pd.DataFrame()
            for hash in output_hash_sequence:
                df_hash = df[df.Hash == hash]
                df_temp = pd.concat([df_temp, df_hash])
            subsequences.append((df_temp, conf_item['target'], conf_item['confidence']))

        return subsequences

    @staticmethod
    def accuracy_score(true, pred):
        correct = 0
        for i, j in zip(true, pred):
            if set(i) == set(j):
                correct += 1
            else:
                pass
        return np.round(correct / len(true),3)

    @staticmethod
    def list_files_os_walk(start_dir):
        file_paths = []
        for root, dirs, files in os.walk(start_dir):
            for file in files:
                full_path = os.path.join(root, file)
                file_paths.append(full_path)
        return file_paths

    @staticmethod
    def parse_filename_metadata_regex(path: str) -> dict:
        pattern = re.compile(
            r"""
            ^labeled_
            (?P<sub_id>subject\d+)_
            (?P<datetime>\d{8}-\d{6})_
            (?P<target>\d{1,2})_
            (?P<seq>S\d{1,2})
            """,
            re.VERBOSE
        )

        filename = os.path.basename(path)
        m = pattern.match(filename)
        if not m:
            raise ValueError(f"Filename fora do padrão esperado: {filename}")

        d = m.groupdict()
        return {
            "sub_id": d["sub_id"],
            "datetime": d["datetime"],
            "sequence": d["seq"],
            "target": int(d["target"]),
        }

    @staticmethod
    def aggregate_overlap_labels_to_base(y_ovp: np.ndarray,
                                         frame_length: int,
                                         overlap: float) -> np.ndarray:
        T = int(frame_length)
        stride_overlap = int(round(T * (1.0 - overlap)))
        if stride_overlap <= 0:
            raise ValueError("overlap muito alto: stride_overlap <= 0.")

        n_win = len(y_ovp)
        starts = np.arange(n_win) * stride_overlap
        n_base = int(np.floor((starts[-1] + T - 1) / T)) + 1

        bins = [[] for _ in range(n_base)]
        for i in range(n_win):
            b = int(starts[i] // T)
            bins[b].append(int(y_ovp[i]))

        y_base = np.zeros((n_base,), dtype=np.int32)
        for b in range(n_base):
            if len(bins[b]) == 0:
                # fallback (não deveria acontecer)
                y_base[b] = y_base[b - 1] if b > 0 else int(y_ovp[0])
            else:
                y_base[b] = Counter(bins[b]).most_common(1)[0][0]

        return y_base

    @staticmethod
    def get_unique_gestures(sequence, remove_label='G5'):
        """
        Remove duplicatas consecutivas e, opcionalmente, remove um rótulo
        específico do resultado final (por padrão, G5).
        """

        def map_gestures(sequence):
            mapping = {
                0: 'G1',
                1: 'G2',
                2: 'G3',
                3: 'G4',
                4: 'G5'
            }
            return [mapping[x] for x in sequence]
        mapped = map_gestures(sequence)

        unique_sequence = []
        previous = None

        for gesture in mapped:
            if gesture != previous:
                unique_sequence.append(gesture)
                previous = gesture

        if remove_label is not None:
            unique_sequence = tuple(g for g in unique_sequence if g != remove_label)

        return unique_sequence