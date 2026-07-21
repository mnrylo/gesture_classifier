from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


GESTURES = ("G1", "G2", "G3", "G4", "G5", "T")


def extract_sequence_features(sequence: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Converte uma sequência Viterbi em características fixas e interpretáveis."""
    seq = [str(item) for item in sequence]
    n = max(len(seq), 1)
    values: list[float] = []
    names: list[str] = []

    for gesture in GESTURES:
        count = seq.count(gesture)
        values.extend((float(count), count / n, float(count > 0)))
        names.extend(
            (f"count_{gesture}", f"proportion_{gesture}", f"present_{gesture}")
        )

    changes = sum(left != right for left, right in zip(seq, seq[1:]))
    runs = 0 if not seq else changes + 1
    values.extend((float(len(seq)), float(changes), float(runs)))
    names.extend(("sequence_length", "n_changes", "n_runs"))

    for source in GESTURES:
        for target in GESTURES:
            count = sum(
                left == source and right == target
                for left, right in zip(seq, seq[1:])
            )
            values.append(float(count))
            names.append(f"transition_{source}_{target}")

    return np.asarray(values, dtype=float), names


def build_feature_matrix(
    sequences: Iterable[Sequence[str]],
) -> tuple[np.ndarray, list[str]]:
    rows = []
    feature_names: list[str] | None = None
    for sequence in sequences:
        row, names = extract_sequence_features(sequence)
        rows.append(row)
        feature_names = names
    if not rows:
        raise ValueError("Nenhuma sequência foi fornecida.")
    return np.vstack(rows), feature_names or []


def build_logistic_model(random_state: int = 42) -> Pipeline:
    """Modelo pequeno; class_weight reduz o efeito de desbalanceamento."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def categorical_dtw_distance(
    first: Sequence[str],
    second: Sequence[str],
    mismatch_cost: float = 1.0,
) -> float:
    """DTW categórico normalizado; igualdade custa zero e substituição custa um."""
    a, b = list(first), list(second)
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0

    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0.0
    for i, left in enumerate(a, start=1):
        current = np.full(len(b) + 1, np.inf)
        for j, right in enumerate(b, start=1):
            local_cost = 0.0 if left == right else mismatch_cost
            current[j] = local_cost + min(
                previous[j], current[j - 1], previous[j - 1]
            )
        previous = current
    return float(previous[-1] / max(len(a), len(b)))


@dataclass
class DTWKNNClassifier:
    n_neighbors: int = 3

    def fit(
        self, sequences: Iterable[Sequence[str]], labels: Iterable[int]
    ) -> "DTWKNNClassifier":
        self.sequences_ = [list(sequence) for sequence in sequences]
        self.labels_ = np.asarray(list(labels), dtype=int)
        if len(self.sequences_) != len(self.labels_):
            raise ValueError("Quantidade de sequências e rótulos incompatível.")
        if not self.sequences_:
            raise ValueError("Nenhuma sequência foi fornecida.")
        return self

    def predict_proba(self, sequences: Iterable[Sequence[str]]) -> np.ndarray:
        output = []
        k = min(self.n_neighbors, len(self.sequences_))
        for sequence in sequences:
            distances = np.asarray(
                [
                    categorical_dtw_distance(sequence, reference)
                    for reference in self.sequences_
                ]
            )
            nearest = np.argsort(distances)[:k]
            weights = 1.0 / (distances[nearest] + 1e-6)
            positive_probability = float(
                np.average(self.labels_[nearest], weights=weights)
            )
            output.append([1.0 - positive_probability, positive_probability])
        return np.asarray(output)

    def predict(self, sequences: Iterable[Sequence[str]]) -> np.ndarray:
        return (self.predict_proba(sequences)[:, 1] >= 0.5).astype(int)

