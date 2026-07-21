import os
import json
import pickle
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


def evaluate_multiclass_metrics(true_labels, predicted_labels) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision_macro": precision_score(true_labels, predicted_labels, average="macro", zero_division=0),
        "recall_macro": recall_score(true_labels, predicted_labels, average="macro", zero_division=0),
        "f1_macro": f1_score(true_labels, predicted_labels, average="macro", zero_division=0),
    }


def exact_sequence_metrics(target, pred) -> Dict[str, float]:
    tp = sum(t == p for t, p in zip(target, pred))
    fp = sum(t != p for t, p in zip(target, pred))
    fn = fp

    accuracy = tp / len(target) if target else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def flatten_list(list_of_lists):
    return [item for sublist in list_of_lists for item in sublist]


def normalize_sequence_for_json(seq):
    if seq is None:
        return None
    return list(seq) if isinstance(seq, tuple) else seq


def build_results_dict(
    experiment_uuid: str,
    frame_length: int,
    overlap: float,
    batch_size: float,
    lstm_units: float,
    dropout: float,
    features_preset: str,
    events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    target_ingestion = [event["target"] for event in events]
    pred_ingestion = [int(event["ingestion"]) for event in events]

    target_sequence = [event["target_sequence"] for event in events]
    pred_sequence = [event["pred_sequence"] for event in events]

    ingestion_metrics = evaluate_multiclass_metrics(target_ingestion, pred_ingestion)
    sequence_metrics = exact_sequence_metrics(target_sequence, pred_sequence)

    target_windows = flatten_list([event["target_window"] for event in events])
    predicted_windows = flatten_list([event["windows"] for event in events])

    labels = ["G1", "G2", "G3", "G4", "G5"]
    windows_report_dict = classification_report(
        target_windows,
        predicted_windows,
        labels=labels,
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )

    windows_metrics = {
        "accuracy": accuracy_score(target_windows, predicted_windows),
        "precision_macro": precision_score(target_windows, predicted_windows, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(target_windows, predicted_windows, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(target_windows, predicted_windows, labels=labels, average="macro", zero_division=0),
    }

    return {
        "experiment_uuid": experiment_uuid,
        "frame_length": frame_length,
        "overlap": overlap,
        "batch_size": batch_size,
        "lstm_units": lstm_units,
        "dropout": dropout,
        "features_preset": features_preset,
        "n_events": len(events),
        "metrics": {
            "ingestion": ingestion_metrics,
            "sequence": sequence_metrics,
            "windows": windows_metrics,
        },
        "classification_report_windows": windows_report_dict,
        "events": [
            {
                **event,
                "target_sequence": normalize_sequence_for_json(event.get("target_sequence")),
                "pred_sequence": normalize_sequence_for_json(event.get("pred_sequence")),
            }
            for event in events
        ],
    }


def results_dict_to_row(results: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "experiment_uuid": results["experiment_uuid"],

        "frame_length": results["frame_length"],
        "overlap": results["overlap"],
        "batch_size": results["batch_size"],
        "lstm_units": results["lstm_units"],
        "dropout": results["dropout"],
        "features_preset": results["features_preset"],


        "n_events": results["n_events"],

        "ingestion_accuracy": results["metrics"]["ingestion"]["accuracy"],
        "ingestion_precision_macro": results["metrics"]["ingestion"]["precision_macro"],
        "ingestion_recall_macro": results["metrics"]["ingestion"]["recall_macro"],
        "ingestion_f1_macro": results["metrics"]["ingestion"]["f1_macro"],

        "sequence_accuracy": results["metrics"]["sequence"]["accuracy"],
        "sequence_precision": results["metrics"]["sequence"]["precision"],
        "sequence_recall": results["metrics"]["sequence"]["recall"],
        "sequence_f1": results["metrics"]["sequence"]["f1"],
        "sequence_tp": results["metrics"]["sequence"]["tp"],
        "sequence_fp": results["metrics"]["sequence"]["fp"],
        "sequence_fn": results["metrics"]["sequence"]["fn"],

        "window_accuracy": results["metrics"]["windows"]["accuracy"],
        "window_precision_macro": results["metrics"]["windows"]["precision_macro"],
        "window_recall_macro": results["metrics"]["windows"]["recall_macro"],
        "window_f1_macro": results["metrics"]["windows"]["f1_macro"],
    }


def save_confusion_matrix(target_windows, predicted_windows, output_path: str):
    labels = ["G1", "G2", "G3", "G4", "G5"]
    cm = confusion_matrix(target_windows, predicted_windows, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="gray_r", xticks_rotation=0, ax=ax, colorbar=False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_postproc_outputs(results: Dict[str, Any], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "results_dict.pkl"), "wb") as f:
        pickle.dump(results, f)

    with open(os.path.join(output_dir, "results_dict.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    events_df = pd.DataFrame(results["events"])
    events_df.to_csv(os.path.join(output_dir, "events.csv"), index=False)

    summary_row = pd.DataFrame([results_dict_to_row(results)])
    summary_row.to_csv(os.path.join(output_dir, "summary.csv"), index=False)