import pandas as pd
from typing import List, Tuple
import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import detrend
from scipy.stats import zscore


class GesturePreprocessor:
    def __init__(self, target_length: int = 300, features: List[str] = None,experiment_id=None, **kwargs):
        self.target_length = target_length
        self.features = features or ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']
        self.overlap = kwargs.get('overlap',0.0)
        self.experiment_id = experiment_id


    def create_sequences(self, df: pd.DataFrame, gesture_sequence: List[str], seed: int = None) -> List[pd.DataFrame]:
        """
        Cria o maior número possível de sequências compostas a partir de uma única lista de gestos.
        G5 pode ser reutilizado livremente, os demais gestos usam Hashs exclusivos.

        :param df: DataFrame com colunas ['acc_x', ..., 'Gesto', 'Hash']
        :param gesture_sequence: Lista com a sequência desejada, ex: ["G1", "G5", "G2", "G5", "G3"]
        :param seed: Seed para tornar o processo determinístico
        :return: Lista de DataFrames, cada um contendo uma sequência completa na ordem dos gestos
        """
        reusable_gesture = "G5"
        used_hashes = set()
        composite_sequences = []

        if seed is not None:
            np.random.seed(seed)

        # Agrupar segmentos por gesto e hash
        gesture_to_hash_groups = {}
        for gesture in set(gesture_sequence):
            grouped = [g for h, g in df[df['Gesto'] == gesture].groupby('Hash')]
            if gesture != reusable_gesture:
                np.random.shuffle(grouped)  # Embaralha a ordem para seleção aleatória
            gesture_to_hash_groups[gesture] = grouped

        # Determinar o número máximo de sequências completas que podemos montar (ignorando G5)
        gestures_requiring_unique_hashes = [g for g in gesture_sequence if g != reusable_gesture]
        counts_per_gesture = {
            g: len(gesture_to_hash_groups[g])
            for g in gestures_requiring_unique_hashes
        }
        max_sequences = min(counts_per_gesture.values()) if counts_per_gesture else 0

        for seq_idx in range(max_sequences):
            selected_segments = []
            current_hashes_used = set()

            for gesture in gesture_sequence:
                if gesture == reusable_gesture:
                    # selected_segments.append(gesture_to_hash_groups[gesture][0])  # Reutilizável
                    idx = np.random.randint(0, len(gesture_to_hash_groups[gesture]))
                    selected_segments.append(gesture_to_hash_groups[gesture][idx])  # Reutilizável
                else:
                    available_groups = [
                        g for g in gesture_to_hash_groups[gesture]
                        if g['Hash'].iloc[0] not in used_hashes
                    ]
                    if not available_groups:
                        break  # Acabaram os segmentos disponíveis
                    selected = available_groups[0]
                    hash_value = selected['Hash'].iloc[0]
                    used_hashes.add(hash_value)
                    current_hashes_used.add(hash_value)
                    selected_segments.append(selected)

            if len(selected_segments) == len(gesture_sequence):
                composite_df = pd.concat(selected_segments, ignore_index=True)
                composite_sequences.append(composite_df)

        return composite_sequences

    # Mode to determine the Gestures
    # def create_windows(self, sequences: List[pd.DataFrame], frame_length: int, **kwargs):
    #     """
    #     Gera janelas de tamanho fixo a partir das sequências compostas.
    #     Cada janela é rotulada com o modo dos gestos dentro da janela.
    #
    #     :param sequences: Lista de DataFrames compostos (cada um com vários gestos)
    #     :param frame_length: Tamanho da janela (em amostras)
    #     :param seed: Semente para embaralhamento (reprodutibilidade)
    #     :return: X (janelas), y (labels por janela)
    #     """
    #     X, y = [], []
    #
    #
    #     for seq_df in sequences:
    #         df = seq_df.copy()
    #
    #         data = df[self.features].to_numpy()
    #         labels = df['Gesto'].to_numpy()
    #
    #         for start in range(0, len(data) - frame_length + 1, frame_length):
    #             end = start + frame_length
    #             window = data[start:end]
    #             window_labels = labels[start:end]
    #
    #             # Usar a moda dos rótulos da janela como rótulo principal
    #             if len(window) == frame_length:
    #                 X.append(window)
    #                 dominant_label = pd.Series(window_labels).mode().iloc[0]
    #                 y.append(dominant_label)
    #
    #     return np.array(X), np.array(y)

    # #Create a Transition gesture
    #
    def create_windows(self, sequences: List[pd.DataFrame], frame_length: int, overlap: float = 0.0):
        """
        Gera janelas de tamanho fixo a partir das sequências compostas.
        Cada janela é rotulada com o modo dos gestos dentro da janela.

        :param sequences: Lista de DataFrames compostos (cada um com vários gestos)
        :param frame_length: Tamanho da janela (em amostras)
        :param overlap: Fração de sobreposição (0.0 = sem sobreposição, 0.1 = 10%, etc.)
        :return: X (janelas), y (labels por janela)
        """
        X, y = [], []

        # Garantir valor válido
        if not (0 <= overlap < 1):
            raise ValueError("overlap deve estar entre 0.0 e 1.0")

        step = int(frame_length * (1 - overlap))
        if step <= 0:
            step = 1  # evita travamento quando overlap é muito alto

        for seq_df in sequences:
            df = seq_df.copy()
            data = df[self.features].to_numpy()
            labels = df['Gesto'].to_numpy()

            for start in range(0, len(data) - frame_length + 1, step):
                end = start + frame_length
                window = data[start:end]
                window_labels = labels[start:end]

                if len(window) == frame_length:
                    X.append(window)
                    unique_labels = np.unique(window_labels)

                    if len(unique_labels) == 1:
                        if unique_labels[0] == 'G5':
                            y.append('G5')
                        else:
                            y.append(unique_labels[0])
                    else:
                        # Janela mista → Transição
                        y.append("G5") #  MODIFICAR AQUI PARA INCLUIR OU NAO O GESTO DE TRANSICAO

        return np.array(X), np.array(y)

    def plot_sequence_with_gestures(self, sequence_df: pd.DataFrame, gesture_column='Gesto', title='Gesture Sequence',save=True):
        """
        Plota uma sequência de dados com timestamp sequencial simulado a 100Hz.
        Exibe dois subplots (acelerômetro e giroscópio) e destaca os gestos.

        :param sequence_df: DataFrame com colunas ['acc_x', 'acc_y', ..., 'Gesto']
        :param gesture_column: Nome da coluna com o rótulo dos gestos
        """
        df = sequence_df.copy()

        # Gerar timestamp com amostragem de 100Hz (10 ms por amostra)
        df['timestamp'] = np.arange(len(df)) * 0.01  # tempo em segundos

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)

        time = df['timestamp'].values
        acc = df[['acc_x', 'acc_y', 'acc_z']].values
        gyr = df[['gyr_x', 'gyr_y', 'gyr_z']].values
        gestures = df[gesture_column].values

        # Plotar acelerômetro
        ax1.plot(time, acc)
        ax1.set_ylabel('Accelerometer')
        ax1.legend(['acc_x', 'acc_y', 'acc_z'])

        # Plotar giroscópio
        ax2.plot(time, gyr)
        ax2.set_ylabel('Gyroscope')
        ax2.legend(['gyr_x', 'gyr_y', 'gyr_z'])
        ax2.set_xlabel('Time (s)')

        # Realçar gestos
        current_gesture = gestures[0]
        start_idx = 0

        for i in range(1, len(gestures)):
            if gestures[i] != current_gesture:
                start_time = time[start_idx]
                end_time = time[i - 1]
                for ax in [ax1, ax2]:
                    ax.axvspan(start_time, end_time, alpha=0.2)
                    ax.axvline(start_time, color='k', linestyle='--', linewidth=0.5)
                    ax.axvline(end_time, color='k', linestyle='--', linewidth=0.5)
                    ax.text((start_time + end_time) / 2, ax.get_ylim()[1] * 0.9,
                            current_gesture, ha='center', fontsize=8, color='red')
                current_gesture = gestures[i]
                start_idx = i

        # Último gesto
        start_time = time[start_idx]
        end_time = time[-1]
        for ax in [ax1, ax2]:
            ax.axvspan(start_time, end_time, alpha=0.2)
            ax.axvline(start_time, color='k', linestyle='--', linewidth=0.5)
            ax.axvline(end_time, color='k', linestyle='--', linewidth=0.5)
            ax.text((start_time + end_time) / 2, ax.get_ylim()[1] * 0.9,
                    current_gesture, ha='center', fontsize=8, color='red')
        plt.title(title)
        plt.tight_layout()
        if save:
            try:
                plt.savefig(f'output/{self.experiment_id}/{title}.png', dpi=300)
            except Exception as e:
                print('Image not saved')
        plt.show()



class SequentialGesturePreprocessor:
    def __init__(self, window_size=200, overlap=0.5, features=None, apply_filter=False):
        self.window_size = window_size
        self.overlap = overlap
        self.features = features or ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']
        self.apply_filter = apply_filter

    def create_sequences(self, df: pd.DataFrame, gesture_sequence: List[str], seed: int = None) -> List[pd.DataFrame]:
        """
        Cria o maior número possível de sequências compostas a partir de uma única lista de gestos.
        G5 pode ser reutilizado livremente, os demais gestos usam Hashs exclusivos.

        :param df: DataFrame com colunas ['acc_x', ..., 'Gesto', 'Hash']
        :param gesture_sequence: Lista com a sequência desejada, ex: ["G1", "G5", "G2", "G5", "G3"]
        :param seed: Seed para tornar o processo determinístico
        :return: Lista de DataFrames, cada um contendo uma sequência completa na ordem dos gestos
        """
        reusable_gesture = "G5"
        used_hashes = set()
        composite_sequences = []

        if seed is not None:
            np.random.seed(42)

        # Agrupar segmentos por gesto e hash
        gesture_to_hash_groups = {}
        for gesture in set(gesture_sequence):
            grouped = [g for h, g in df[df['Gesto'] == gesture].groupby('Hash')]
            if gesture != reusable_gesture:
                np.random.shuffle(grouped)  # Embaralha a ordem para seleção aleatória
            gesture_to_hash_groups[gesture] = grouped

        # Determinar o número máximo de sequências completas que podemos montar (ignorando G5)
        gestures_requiring_unique_hashes = [g for g in gesture_sequence if g != reusable_gesture]
        counts_per_gesture = {
            g: len(gesture_to_hash_groups[g])
            for g in gestures_requiring_unique_hashes
        }
        max_sequences = min(counts_per_gesture.values()) if counts_per_gesture else 0

        for seq_idx in range(max_sequences):
            selected_segments = []
            current_hashes_used = set()

            for gesture in gesture_sequence:
                if gesture == reusable_gesture:
                    selected_segments.append(gesture_to_hash_groups[gesture][0])  # Reutilizável
                else:
                    available_groups = [
                        g for g in gesture_to_hash_groups[gesture]
                        if g['Hash'].iloc[0] not in used_hashes
                    ]
                    if not available_groups:
                        break  # Acabaram os segmentos disponíveis
                    selected = available_groups[0]
                    hash_value = selected['Hash'].iloc[0]
                    used_hashes.add(hash_value)
                    current_hashes_used.add(hash_value)
                    selected_segments.append(selected)

            if len(selected_segments) == len(gesture_sequence):
                composite_df = pd.concat(selected_segments, ignore_index=True)
                composite_sequences.append(composite_df)

        return composite_sequences


    def normalize_zscore(self, df: pd.DataFrame):
        df[self.features] = df[self.features].apply(zscore)
        return df

    def remove_drift(self, df: pd.DataFrame):
        df[self.features] = detrend(df[self.features], axis=0)
        return df

    def plot_sequence_with_gestures(self, sequence_df: pd.DataFrame, gesture_column='Gesto', title='Gesture Sequence'):
        """
        Plota uma sequência de dados com timestamp sequencial simulado a 100Hz.
        Exibe dois subplots (acelerômetro e giroscópio) e destaca os gestos.

        :param sequence_df: DataFrame com colunas ['acc_x', 'acc_y', ..., 'Gesto']
        :param gesture_column: Nome da coluna com o rótulo dos gestos
        """
        df = sequence_df.copy()

        # Gerar timestamp com amostragem de 100Hz (10 ms por amostra)
        df['timestamp'] = np.arange(len(df)) * 0.01  # tempo em segundos

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)

        time = df['timestamp'].values
        acc = df[['acc_x', 'acc_y', 'acc_z']].values
        gyr = df[['gyr_x', 'gyr_y', 'gyr_z']].values
        gestures = df[gesture_column].values

        # Plotar acelerômetro
        ax1.plot(time, acc)
        ax1.set_ylabel('Accelerometer')
        ax1.legend(['acc_x', 'acc_y', 'acc_z'])

        # Plotar giroscópio
        ax2.plot(time, gyr)
        ax2.set_ylabel('Gyroscope')
        ax2.legend(['gyr_x', 'gyr_y', 'gyr_z'])
        ax2.set_xlabel('Time (s)')

        # Realçar gestos
        current_gesture = gestures[0]
        start_idx = 0

        for i in range(1, len(gestures)):
            if gestures[i] != current_gesture:
                start_time = time[start_idx]
                end_time = time[i - 1]
                for ax in [ax1, ax2]:
                    ax.axvspan(start_time, end_time, alpha=0.2)
                    ax.axvline(start_time, color='k', linestyle='--', linewidth=0.5)
                    ax.axvline(end_time, color='k', linestyle='--', linewidth=0.5)
                    ax.text((start_time + end_time) / 2, ax.get_ylim()[1] * 0.9,
                            current_gesture, ha='center', fontsize=8, color='red')
                current_gesture = gestures[i]
                start_idx = i

        # Último gesto
        start_time = time[start_idx]
        end_time = time[-1]
        for ax in [ax1, ax2]:
            ax.axvspan(start_time, end_time, alpha=0.2)
            ax.axvline(start_time, color='k', linestyle='--', linewidth=0.5)
            ax.axvline(end_time, color='k', linestyle='--', linewidth=0.5)
            ax.text((start_time + end_time) / 2, ax.get_ylim()[1] * 0.9,
                    current_gesture, ha='center', fontsize=8, color='red')
        plt.title(title)
        plt.tight_layout()
        plt.show()

    def create_windows(self, sequences: List[pd.DataFrame], frame_length: int):
        """
        Gera janelas de tamanho fixo a partir das sequências compostas.
        Cada janela é rotulada com o modo dos gestos dentro da janela.

        :param sequences: Lista de DataFrames compostos (cada um com vários gestos)
        :param frame_length: Tamanho da janela (em amostras)
        :param seed: Semente para embaralhamento (reprodutibilidade)
        :return: X (janelas), y (labels por janela)
        """
        X, y = [], []


        for seq_df in sequences:
            df = seq_df.copy()

            # Filtro e normalização se desejado
            if self.apply_filter:
                df = self.remove_drift(df)
                df = self.normalize_zscore(df)

            data = df[self.features].to_numpy()
            labels = df['Gesto'].to_numpy()

            for start in range(0, len(data) - frame_length + 1, frame_length):
                end = start + frame_length
                window = data[start:end]
                window_labels = labels[start:end]

                # Usar a moda dos rótulos da janela como rótulo principal
                if len(window) == frame_length:
                    X.append(window)
                    dominant_label = pd.Series(window_labels).mode().iloc[0]
                    y.append(dominant_label)

        return np.array(X), np.array(y)
