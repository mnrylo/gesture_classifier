import pandas as pd
from typing import List, Tuple
import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import detrend
from scipy.stats import zscore


class GesturePreprocessor:
    def __init__(self, target_length: int = 300, features: List[str] = None):
        self.target_length = target_length
        self.features = features or ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']

    def extract_segments(self, df: pd.DataFrame) -> List[Tuple[np.ndarray, str]]:
        """
        Agrupa os dados por 'Hash' e retorna uma lista de tuplas (dados_interpolados, label)
        """
        segments = []
        grouped = df.groupby('Hash')
        for hash_value, group in grouped:
            signal = group[self.features].to_numpy()
            if len(signal) < 2:
                continue  # Ignorar sinais muito curtos
            interpolated = self._interpolate(signal)
            label = group['Gesto'].iloc[0]
            segments.append((interpolated, label))
        return segments

    def _interpolate(self, signal: np.ndarray) -> np.ndarray:
        """
        Redimensiona a série temporal para o comprimento alvo via interpolação linear
        """
        original_length = signal.shape[0]
        x_old = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, self.target_length)
        f = interp1d(x_old, signal, axis=0)
        return f(x_new)

    def generate_rest_gestures(self, n_segments=50, length=400, seed=42):
        np.random.seed(seed)
        rest_segments = []
        for _ in range(n_segments):
            acc = np.random.normal(loc=[0.0, 0.0, 9.8], scale=[0.05, 0.05, 0.05], size=(length, 3))
            gyr = np.random.normal(loc=0.0, scale=0.01, size=(length, 3))
            signal = np.hstack([acc, gyr])
            rest_segments.append((signal, 'G5'))
        return rest_segments



class SequentialGesturePreprocessor:
    def __init__(self, window_size=200, overlap=0.5, features=None, **kwargs):
        self.window_size = window_size
        self.overlap = overlap
        self.features = features or ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']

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
