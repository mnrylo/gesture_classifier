from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from experiments.personalized_ingestion.data import load_episodes
from experiments.personalized_ingestion.models import (
    DTWKNNClassifier,
    build_feature_matrix,
    build_logistic_model,
)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(matrix[0, 0] / max(matrix[0].sum(), 1)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(results_json: str, subject: str, folds: int, seed: int) -> dict:
    episodes = load_episodes(results_json, subject)
    sequences = [episode.viterbi_sequence for episode in episodes]
    targets = np.asarray([episode.target for episode in episodes], dtype=int)
    features, feature_names = build_feature_matrix(sequences)

    class_counts = np.bincount(targets, minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("A avaliação requer exemplos positivos e negativos.")
    effective_folds = min(folds, int(class_counts.min()))
    splitter = StratifiedKFold(
        n_splits=effective_folds, shuffle=True, random_state=seed
    )

    logistic_pred = np.zeros(len(episodes), dtype=int)
    logistic_prob = np.zeros(len(episodes), dtype=float)
    dtw_pred = np.zeros(len(episodes), dtype=int)
    dtw_prob = np.zeros(len(episodes), dtype=float)
    fold_ids = np.zeros(len(episodes), dtype=int)

    for fold, (train, test) in enumerate(splitter.split(features, targets), start=1):
        logistic = build_logistic_model(seed)
        logistic.fit(features[train], targets[train])
        logistic_pred[test] = logistic.predict(features[test])
        logistic_prob[test] = logistic.predict_proba(features[test])[:, 1]

        dtw = DTWKNNClassifier(n_neighbors=3)
        dtw.fit([sequences[index] for index in train], targets[train])
        dtw_pred[test] = dtw.predict([sequences[index] for index in test])
        dtw_prob[test] = dtw.predict_proba(
            [sequences[index] for index in test]
        )[:, 1]
        fold_ids[test] = fold

    predictions = pd.DataFrame(
        {
            "filename": [episode.filename for episode in episodes],
            "sequence_name": [episode.sequence_name for episode in episodes],
            "target": targets,
            "fold": fold_ids,
            "logistic_prediction": logistic_pred,
            "logistic_probability": logistic_prob,
            "dtw_prediction": dtw_pred,
            "dtw_probability": dtw_prob,
        }
    )
    return {
        "subject": subject.lower(),
        "n_episodes": len(episodes),
        "class_counts": {"negative": int(class_counts[0]), "positive": int(class_counts[1])},
        "folds": effective_folds,
        "warning": (
            "No dataset atual, o roteiro/gesto G3 está confundido com o alvo; "
            "as métricas medem este protocolo de coleta, não generalização clínica."
        ),
        "logistic_regression": metrics(targets, logistic_pred, logistic_prob),
        "dtw_knn": metrics(targets, dtw_pred, dtw_prob),
        "feature_names": feature_names,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--subject", default="subject01")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="experiments/personalized_ingestion/results",
    )
    args = parser.parse_args()

    result = evaluate(args.results_json, args.subject, args.folds, args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{result['subject']}_{Path(args.results_json).parents[1].name}"
    report_path = output_dir / f"{stem}_report.json"
    predictions_path = output_dir / f"{stem}_predictions.csv"

    predictions = result.pop("predictions")
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    predictions.to_csv(predictions_path, index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nRelatório: {report_path}")
    print(f"Predições: {predictions_path}")


if __name__ == "__main__":
    main()

