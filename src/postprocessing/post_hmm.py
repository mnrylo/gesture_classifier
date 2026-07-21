# Imports
import os
import sys
import re
sys.path.append("../")

import pickle
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict


def plot_predictions_on_sequence(sequence_df, y_pred_windowed, labels, frame_length=100):
    """
    Sobrepõe as predições feitas em janelas ao gráfico da sequência bruta.

    :param sequence_df: DataFrame com colunas ['acc_x', ..., 'Gesto'] da sequência bruta.
    :param y_pred_windowed: array (n_windows, frame_length, n_classes)
    :param labels: lista de rótulos, ex: ['G1', 'G2', 'G3', 'G4', 'G5']
    :param frame_length: tamanho da janela usada para predição
    """
    df = sequence_df.copy()
    df['timestamp'] = np.arange(len(df)) * 0.01  # 100Hz

    time = df['timestamp'].values
    acc = df[['acc_x', 'acc_y', 'acc_z']].values
    gyr = df[['gyr_x', 'gyr_y', 'gyr_z']].values


    y_pred_mode = y_pred_windowed

    # Cores por gesto
    gesture_colors = {
        'G1': 'green',
        'G2': 'blue',
        'G3': 'orange',
        'G4': 'purple',
        'G5': 'gray'
    }

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    ax1.plot(time, acc)
    ax1.set_ylabel("Accelerometer")
    ax1.legend(['acc_x', 'acc_y', 'acc_z'])

    ax2.plot(time, gyr)
    ax2.set_ylabel("Gyroscope")
    ax2.legend(['gyr_x', 'gyr_y', 'gyr_z'])
    ax2.set_xlabel("Time (s)")

    # Sombreamento de predição
    for i, gesture_idx in enumerate(y_pred_mode):
        gesture = labels[gesture_idx]
        color = gesture_colors.get(gesture, 'red')
        start_idx = i * frame_length
        end_idx = start_idx + frame_length

        if end_idx > len(time):
            break

        for ax in [ax1, ax2]:
            ax.axvspan(time[start_idx], time[end_idx-1], alpha=0.2, color=color)
            ax.text((time[start_idx] + time[end_idx-1]) / 2,
                    ax.get_ylim()[1] * 0.9,
                    gesture,
                    ha='center', fontsize=8, color=color)
            ax.text((time[start_idx] + time[end_idx-1]) / 2,
                    ax.get_ylim()[1] * -0.9,
                    f'WD: {i}',
                    ha='center', fontsize=5, color=color)

    plt.suptitle("Predictions over time")
    plt.tight_layout()
    plt.show()

def create_subsequences(df, conf):
    def get_hash(input: list):
        if len(input)>1:
            random_index = np.random.randint(0, len(input))
            # Access the element at the random index
            random_element = input[random_index]
        elif len(input)==1:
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
            df_temp= pd.concat([df_temp, df_hash])
        subsequences.append((df_temp, conf_item['target'], conf_item['confidence']))

    return subsequences

# ============================================================
# 1) Viterbi (log-domain)
# ============================================================
def viterbi_decode_log(emission_proba: np.ndarray,
                       A: np.ndarray,
                       pi: np.ndarray,
                       eps: float = 1e-12) -> np.ndarray:
    """
    emission_proba: [T, K] (softmax)
    A: [K, K] transições (linhas somam 1)
    pi: [K] distribuição inicial (soma 1)
    """
    T, K = emission_proba.shape

    logB = np.log(np.clip(emission_proba, eps, 1.0))
    logA = np.log(np.clip(A, eps, 1.0))
    logpi = np.log(np.clip(pi, eps, 1.0))

    dp = np.empty((T, K), dtype=np.float64)
    back = np.empty((T, K), dtype=np.int32)

    dp[0] = logpi + logB[0]
    back[0] = -1

    for t in range(1, T):
        # dp[t, k] = max_j dp[t-1, j] + logA[j,k] + logB[t,k]
        scores = dp[t - 1][:, None] + logA  # [K, K]
        back[t] = np.argmax(scores, axis=0)
        dp[t] = scores[back[t], np.arange(K)] + logB[t]

    states = np.empty((T,), dtype=np.int32)
    states[T - 1] = int(np.argmax(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]

    return states


# ============================================================
# 2) Matriz de transição HMM voltada para "G5 intercalado"
# ============================================================
def build_transition_matrix_interleaved_g5(labels,
                                           g5_label="G5",
                                           p_stay_gesture=0.88,
                                           p_to_g5=0.10,
                                           p_stay_g5=0.92,
                                           p_g5_to_any=0.08) -> np.ndarray:
    """
    Modelo simples e eficaz para sequências do tipo:
      Gi, G5, Gj, G5, ...

    - Em gestos (Gi != G5):
        stay: p_stay_gesture
        go to G5: p_to_g5
        go to other gestures: massa residual pequena e uniforme

    - Em G5:
        stay: p_stay_g5
        go to any other gesture: massa residual (p_g5_to_any) distribuída

    Observação: p_stay_gesture + p_to_g5 deve ser <= 1.0
    """
    labels_arr = np.asarray(labels)
    K = len(labels_arr)

    matches = np.where(labels_arr == g5_label)[0]
    g5 = int(matches[0]) if len(matches) else K - 1

    A = np.zeros((K, K), dtype=np.float64)

    for i in range(K):
        if i == g5:
            # G5
            A[i, i] = p_stay_g5
            rest = 1.0 - A[i, i]
            # distribui para todos os outros gestos
            targets = [j for j in range(K) if j != g5]
            if targets:
                A[i, targets] = rest / len(targets)
        else:
            # Gi
            A[i, i] = p_stay_gesture
            A[i, g5] = p_to_g5
            rest = 1.0 - (A[i, i] + A[i, g5])
            # distribui resto para outros gestos (fraco)
            targets = [j for j in range(K) if j not in (i, g5)]
            if targets:
                A[i, targets] = rest / len(targets)
            else:
                # só para garantir soma 1 em casos degeneraods
                A[i, i] += rest

    # normaliza por segurança
    A = A / A.sum(axis=1, keepdims=True)
    return A


def initial_pi(labels, g5_label="G5") -> np.ndarray:
    labels_arr = np.asarray(labels)
    K = len(labels_arr)
    matches = np.where(labels_arr == g5_label)[0]
    g5 = int(matches[0]) if len(matches) else K - 1
    pi = np.full((K,), 1e-6, dtype=np.float64)
    pi[g5] = 1.0
    return pi / pi.sum()


# ============================================================
# 3) (Opcional) Agregar overlap -> base (sem overlap)
# ============================================================
def aggregate_overlap_predictions(pred_proba: np.ndarray,
                                  frame_length: int,
                                  overlap: float,
                                  eps: float = 1e-8) -> np.ndarray:
    """
    Agrega predições de janelas com overlap para bins sem overlap.
    Retorna [n_base, K].
    """
    T = int(frame_length)
    stride_overlap = int(round(T * (1.0 - overlap)))
    if stride_overlap <= 0:
        raise ValueError("overlap muito alto: stride_overlap <= 0.")

    n_win, K = pred_proba.shape
    starts = np.arange(n_win) * stride_overlap
    n_base = int(np.floor((starts[-1] + T - 1) / T)) + 1

    agg = np.zeros((n_base, K), dtype=np.float64)
    wsum = np.zeros((n_base,), dtype=np.float64)

    for i in range(n_win):
        b = int(starts[i] // T)
        agg[b] += pred_proba[i]
        wsum[b] += 1.0

    wsum = np.maximum(wsum, eps)
    return agg / wsum[:, None]


# ============================================================
# 4) Run-length encoding (eventos)
# ============================================================
@dataclass
class Segment:
    label_idx: int
    start: int   # índice de bin (janela-base)
    end: int     # exclusivo
    duration_bins: int

def to_segments(y: np.ndarray) -> List[Segment]:
    segs: List[Segment] = []
    if len(y) == 0:
        return segs
    start = 0
    cur = int(y[0])
    for i in range(1, len(y)):
        if int(y[i]) != cur:
            segs.append(Segment(cur, start, i, i - start))
            start = i
            cur = int(y[i])
    segs.append(Segment(cur, start, len(y), len(y) - start))
    return segs


# ============================================================
# 5) Detecção de episódio e decisão de ingestão (20–40s, G4 opcional)
# ============================================================
@dataclass
class IngestionEpisodeResult:
    is_ingestion: bool
    best_window: Optional[Tuple[int, int]]  # (start_bin, end_bin_exclusive)
    score: float
    details: Dict[str, float]

def detect_ingestion_episode(
        y_seq: np.ndarray,
        labels: List[str],
        step_seconds: float,
        min_episode_s: float = 10.0,
        max_episode_s: float = 40.0,
        required_labels: Tuple[str, ...] = ("G1","G3"),
        optional_labels: Tuple[str, ...] = ("G2","G4",),
        g5_label: str = "G5",
        min_bins_per_required: int = 1,
        allow_g5_inside: bool = True,
) -> IngestionEpisodeResult:
    """
    Busca a melhor janela temporal (20–40s) que contenha evidência suficiente.

    Regra default (G4 opcional):
      precisa conter G1, G2, G3 dentro da janela (com duração mínima em bins).
    """
    labels_arr = np.asarray(labels)
    K = len(labels_arr)

    # mapa label -> idx
    idx = {lab: int(np.where(labels_arr == lab)[0][0]) for lab in labels_arr}

    T = len(y_seq)
    if T == 0:
        return IngestionEpisodeResult(False, None, 0.0, {"reason": "empty_sequence"})

    min_w = int(np.ceil(min_episode_s / step_seconds))
    max_w = int(np.floor(max_episode_s / step_seconds))
    max_w = max(max_w, min_w)

    # pré-computa contagens cumulativas por classe (para janelas O(1))
    counts = np.zeros((K, T + 1), dtype=np.int32)
    for t in range(T):
        counts[:, t + 1] = counts[:, t]
        counts[int(y_seq[t]), t + 1] += 1

    def window_counts(s, e):
        return counts[:, e] - counts[:, s]

    best_score = -1.0
    best_win = None
    best_details = {}

    req_idxs = [idx[r] for r in required_labels if r in idx]
    opt_idxs = [idx[o] for o in optional_labels if o in idx]
    g5_idx = idx.get(g5_label, None)

    # janela deslizante em múltiplos tamanhos
    for w in range(min_w, max_w + 1):
        for s in range(0, T - w + 1):
            e = s + w
            c = window_counts(s, e)

            # evidência por label (bins)
            req_ok = True
            req_strength = 0.0
            for ridx in req_idxs:
                if c[ridx] < min_bins_per_required:
                    req_ok = False
                    break
                # força cresce com frequência relativa
                req_strength += c[ridx] / w

            if not req_ok:
                continue

            # opcional: bônus por G4
            opt_strength = 0.0
            for oidx in opt_idxs:
                opt_strength += c[oidx] / w

            # penalização por "outros" dentro da janela, se desejado
            # Aqui, por default, G5 é permitido e não penaliza (pausas).
            other_pen = 0.0
            if not allow_g5_inside and g5_idx is not None and c[g5_idx] > 0:
                other_pen += 0.5  # penalização se você quiser exigir sequência "limpa"

            # score: requisitos dominam; G4 dá bônus pequeno
            score = req_strength + 0.25 * opt_strength - other_pen

            if score > best_score:
                best_score = score
                best_win = (s, e)
                best_details = {
                    "req_strength": float(req_strength),
                    "opt_strength": float(opt_strength),
                    "other_pen": float(other_pen),
                    "window_bins": int(w),
                    "window_seconds": float(w * step_seconds),
                }

    is_ingestion = best_win is not None
    return IngestionEpisodeResult(is_ingestion, best_win, float(best_score if is_ingestion else 0.0), best_details)


# ============================================================
# 6) Função de alto nível para rodar tudo
# ============================================================
@dataclass
class PipelineResult:
    pred_used: np.ndarray         # [T, K]
    y_viterbi: np.ndarray         # [T]
    A: np.ndarray                 # [K, K]
    episode: IngestionEpisodeResult

def run_hmm_and_episode_detection(
        pred_proba: np.ndarray,
        labels: List[str],
        frame_length: int,
        sampling_rate_hz: float,
        overlap: Optional[float] = None,
        use_overlap_aggregation: bool = False,
        min_episode_s: float = 20.0,
        max_episode_s: float = 40.0,
        required_labels: Tuple[str, ...] = ("G1", "G3"),
        optional_label = ("G2","G4"),
        g5_label: str = "G5",
) -> PipelineResult:
    """
    - pred_proba: saída softmax do seu modelo por janela (overlap ou não)
    - frame_length: em amostras
    - sampling_rate_hz: ex.: 100
    - overlap: ex.: 0.5 (se use_overlap_aggregation=True)
    """
    # step_seconds na grade que você vai usar no episódio
    # Se você agregar overlap -> base (sem overlap): step = frame_length / fs
    # Se NÃO agregar: step = stride_overlap / fs
    if use_overlap_aggregation:
        if overlap is None:
            raise ValueError("Informe overlap ao usar agregação.")
        pred_used = aggregate_overlap_predictions(pred_proba, frame_length, overlap)
        step_seconds = frame_length / float(sampling_rate_hz)
    else:
        pred_used = pred_proba
        if overlap is None:
            # assume sem overlap
            step_seconds = frame_length / float(sampling_rate_hz)
        else:
            stride_overlap = int(round(frame_length * (1.0 - overlap)))
            step_seconds = stride_overlap / float(sampling_rate_hz)

    # HMM
    A = build_transition_matrix_interleaved_g5(labels, g5_label=g5_label)
    pi = initial_pi(labels, g5_label=g5_label)
    y_viterbi = viterbi_decode_log(pred_used, A, pi)

    # Episódio (20–40s)
    episode = detect_ingestion_episode(
        y_seq=y_viterbi,
        labels=labels,
        step_seconds=step_seconds,
        min_episode_s=min_episode_s,
        max_episode_s=max_episode_s,
        required_labels=required_labels,
        optional_labels=optional_label,   # opcional
        g5_label=g5_label,
        min_bins_per_required=1,
        allow_g5_inside=True
    )

    return PipelineResult(pred_used=pred_used, y_viterbi=y_viterbi, A=A, episode=episode)
