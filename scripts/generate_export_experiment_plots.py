import json
import os
import pickle
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)


DEFAULT_EXPERIMENTS = [
    "4525ebff-8996-44e6-8fe1-6817eab2d856",
    "85b4ca2a-2548-432d-b3f6-6ca5a74c373a",
    "ecbbdf11-f628-45e6-a7a7-8d810a81e006",
]

GESTURE_LABELS = ["G1", "G2", "G3", "G4", "G5"]
GESTURE_COLORS = {
    "G1": "green",
    "G2": "blue",
    "G3": "orange",
    "G4": "purple",
    "G5": "gray",
}
SEQUENCE_LABELS = [
    ("G1", "G2", "G3", "G4"),
    ("G1", "G4", "G2", "G3"),
    ("G1", "G4"),
    ("G1", "G2"),
    ("G1", "G2", "G3"),
]


def as_label_ids(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim > 1:
        return np.argmax(values, axis=1)
    return values.astype(int)


def safe_title_from_metadata(exp_dir: Path) -> str:
    summary = exp_dir / "posproc" / "summary.csv"
    if not summary.exists():
        return "Experiment"

    row = pd.read_csv(summary).iloc[0]
    return (
        f"{row['features_preset']} | frame={int(row['frame_length'])} | "
        f"overlap={row['overlap']} | lstm={int(row['lstm_units'])} | "
        f"dropout={row['dropout']}"
    )


def plot_training_history(history: dict, out_dir: Path, title: str) -> None:
    epochs = np.arange(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["accuracy"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Acc", linewidth=2)
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "training_loss_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    ax.set_title("Loss over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_loss.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["accuracy"], label="Train Acc", linewidth=2)
    ax.plot(epochs, history["val_accuracy"], label="Val Acc", linewidth=2)
    ax.set_title("Accuracy over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[str],
    out_path: Path,
    title: str,
    normalize: bool = False,
) -> None:
    label_ids = list(range(len(labels)))
    if normalize:
        cm = confusion_matrix(y_true, y_pred, labels=label_ids, normalize="true")
        values_format = ".2f"
    else:
        cm = confusion_matrix(y_true, y_pred, labels=label_ids)
        values_format = "d"

    fig, ax = plt.subplots(figsize=(6.5, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(
        cmap="Blues",
        xticks_rotation=0,
        ax=ax,
        colorbar=True,
        values_format=values_format,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_postproc_windows(results_path: Path) -> Tuple[List[int], List[int], List[str]]:
    data = json.loads(results_path.read_text())
    y_true = []
    y_pred = []
    for event in data["events"]:
        y_true.extend(event["target_window"])
        y_pred.extend(event["windows"])

    label_to_id = {label: i for i, label in enumerate(GESTURE_LABELS)}
    return (
        [label_to_id[label] for label in y_true],
        [label_to_id[label] for label in y_pred],
        GESTURE_LABELS,
    )


def sequence_to_label(seq: Iterable[str]) -> str:
    return "-".join(seq)


def load_postproc_sequences(results_path: Path) -> Tuple[List[Tuple[str, ...]], List[Tuple[str, ...]]]:
    data = json.loads(results_path.read_text())
    target_sequences = [tuple(event["target_sequence"]) for event in data["events"]]
    predicted_sequences = [tuple(event["pred_sequence"]) for event in data["events"]]
    return target_sequences, predicted_sequences


def plot_rectangular_sequence_matrix(
    target_sequences: Sequence[Tuple[str, ...]],
    predicted_sequences: Sequence[Tuple[str, ...]],
    out_path: Path,
    title: str,
    normalize: bool = False,
) -> None:
    true_labels = list(SEQUENCE_LABELS)
    predicted_labels = []
    for seq in predicted_sequences:
        if seq not in predicted_labels:
            predicted_labels.append(seq)

    for seq in true_labels:
        if seq not in predicted_labels:
            predicted_labels.append(seq)

    true_to_id = {seq: i for i, seq in enumerate(true_labels)}
    pred_to_id = {seq: i for i, seq in enumerate(predicted_labels)}
    matrix = np.zeros((len(true_labels), len(predicted_labels)), dtype=np.float64)

    for target, predicted in zip(target_sequences, predicted_sequences):
        if target not in true_to_id:
            continue
        matrix[true_to_id[target], pred_to_id[predicted]] += 1

    if normalize:
        row_sum = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sum, out=np.zeros_like(matrix), where=row_sum != 0)
        values_format = ".2f"
    else:
        values_format = ".0f"

    fig_width = max(9, len(predicted_labels) * 0.65)
    fig, ax = plt.subplots(figsize=(fig_width, 5.8))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(predicted_labels)))
    ax.set_yticks(np.arange(len(true_labels)))
    ax.set_xticklabels([sequence_to_label(seq) if seq else "empty" for seq in predicted_labels])
    ax.set_yticklabels([sequence_to_label(seq) for seq in true_labels])
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="top")

    threshold = matrix.max() / 2 if matrix.size and matrix.max() > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = format(value, values_format)
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sequence_confusion_matrix(results_path: Path, out_dir: Path) -> None:
    target_sequences, predicted_sequences = load_postproc_sequences(results_path)
    plot_rectangular_sequence_matrix(
        target_sequences,
        predicted_sequences,
        out_dir / "confusion_matrix_sequence_counts.png",
        "Sequence Confusion Matrix",
        normalize=False,
    )
    plot_rectangular_sequence_matrix(
        target_sequences,
        predicted_sequences,
        out_dir / "confusion_matrix_sequence_normalized.png",
        "Sequence Confusion Matrix - Normalized",
        normalize=True,
    )


def plot_sequence_with_gestures(
    sequence_df: pd.DataFrame,
    out_path: Path,
    gesture_column: str = "Gesto",
    title: str = "Gesture Sequence",
    sampling_rate_hz: float = 100.0,
) -> None:
    df = sequence_df.copy()
    df["timestamp"] = np.arange(len(df)) / sampling_rate_hz

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    time = df["timestamp"].values
    acc = df[["acc_x", "acc_y", "acc_z"]].values
    gyr = df[["gyr_x", "gyr_y", "gyr_z"]].values
    gestures = df[gesture_column].values

    ax1.plot(time, acc)
    ax1.set_ylabel("Accelerometer")
    ax1.legend(["acc_x", "acc_y", "acc_z"])

    ax2.plot(time, gyr)
    ax2.set_ylabel("Gyroscope")
    ax2.legend(["gyr_x", "gyr_y", "gyr_z"])
    ax2.set_xlabel("Time (s)")

    current_gesture = gestures[0]
    start_idx = 0
    for i in range(1, len(gestures)):
        if gestures[i] != current_gesture:
            add_gesture_span(ax1, ax2, time, start_idx, i - 1, current_gesture)
            current_gesture = gestures[i]
            start_idx = i

    add_gesture_span(ax1, ax2, time, start_idx, len(gestures) - 1, current_gesture)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_predictions_on_sequence(
    sequence_df: pd.DataFrame,
    predicted_windows: Sequence[str],
    frame_length: int,
    out_path: Path,
    title: str = "Predictions over Sequence",
    sampling_rate_hz: float = 100.0,
) -> None:
    df = sequence_df.copy()
    df["timestamp"] = np.arange(len(df)) / sampling_rate_hz

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    time = df["timestamp"].values
    acc = df[["acc_x", "acc_y", "acc_z"]].values
    gyr = df[["gyr_x", "gyr_y", "gyr_z"]].values

    ax1.plot(time, acc)
    ax1.set_ylabel("Accelerometer")
    ax1.legend(["acc_x", "acc_y", "acc_z"])

    ax2.plot(time, gyr)
    ax2.set_ylabel("Gyroscope")
    ax2.legend(["gyr_x", "gyr_y", "gyr_z"])
    ax2.set_xlabel("Time (s)")

    for i, gesture in enumerate(predicted_windows):
        start_idx = i * frame_length
        end_idx = min(start_idx + frame_length, len(time))
        if start_idx >= len(time) or end_idx <= start_idx:
            break

        color = GESTURE_COLORS.get(gesture, "red")
        start_time = time[start_idx]
        end_time = time[end_idx - 1]
        for ax in [ax1, ax2]:
            ax.axvspan(start_time, end_time, alpha=0.2, color=color)
            ax.text(
                (start_time + end_time) / 2,
                ax.get_ylim()[1] * 0.9,
                gesture,
                ha="center",
                fontsize=8,
                color=color,
            )
            ax.text(
                (start_time + end_time) / 2,
                ax.get_ylim()[1] * -0.9,
                f"WD: {i}",
                ha="center",
                fontsize=5,
                color=color,
            )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def add_gesture_span(ax1, ax2, time, start_idx: int, end_idx: int, gesture: str) -> None:
    start_time = time[start_idx]
    end_time = time[end_idx]
    for ax in [ax1, ax2]:
        ax.axvspan(start_time, end_time, alpha=0.2)
        ax.axvline(start_time, color="k", linestyle="--", linewidth=0.5)
        ax.axvline(end_time, color="k", linestyle="--", linewidth=0.5)
        ax.text(
            (start_time + end_time) / 2,
            ax.get_ylim()[1] * 0.9,
            gesture,
            ha="center",
            fontsize=8,
            color="red",
        )


def plot_raw_sequence_examples(results_path: Path, out_dir: Path, limit: int = 3) -> None:
    data = json.loads(results_path.read_text())
    frame_length = int(data["frame_length"])
    sequence_dir = out_dir / "sequences"
    sequence_dir.mkdir(exist_ok=True)

    generated = 0
    for event in data["events"]:
        filename = Path(event["filename"])
        if not filename.exists():
            continue

        df = pd.read_csv(filename)
        sequence = event.get("sequence", "sequence")
        stem = filename.name
        out_path = sequence_dir / f"{generated + 1:02d}_{sequence}_{stem}.png"
        plot_sequence_with_gestures(
            df,
            out_path,
            title=f"Raw Sensor Sequence - {sequence}",
        )

        pred_out_path = sequence_dir / f"{generated + 1:02d}_{sequence}_{stem}_predictions.png"
        plot_predictions_on_sequence(
            df,
            event["windows"],
            frame_length=frame_length,
            out_path=pred_out_path,
            title=f"Predicted Windows - {sequence}",
        )
        generated += 1
        if generated >= limit:
            break


def generate_plots_for_experiment(exp_dir: Path, raw_sequence_examples: int = 3) -> None:
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    title = safe_title_from_metadata(exp_dir)

    with (exp_dir / "training_records.pkl").open("rb") as f:
        records = pickle.load(f)

    labels = [str(label) for label in records["labels"]]
    y_true = as_label_ids(records["y_test"])
    y_pred = as_label_ids(records["y_pred"])

    plot_training_history(records["history"], plots_dir, title)
    plot_confusion_matrix(
        y_true,
        y_pred,
        labels,
        plots_dir / "confusion_matrix_gesture_counts.png",
        "Gesture Classifier Confusion Matrix",
    )
    plot_confusion_matrix(
        y_true,
        y_pred,
        labels,
        plots_dir / "confusion_matrix_gesture_normalized.png",
        "Gesture Classifier Confusion Matrix - Normalized",
        normalize=True,
    )

    report = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
    (plots_dir / "classification_report_gesture.txt").write_text(report)

    results_path = exp_dir / "posproc" / "results_dict.json"
    if results_path.exists():
        pp_true, pp_pred, pp_labels = load_postproc_windows(results_path)
        plot_confusion_matrix(
            pp_true,
            pp_pred,
            pp_labels,
            plots_dir / "confusion_matrix_postproc_windows_counts.png",
            "Post-processing Window Confusion Matrix",
        )
        plot_confusion_matrix(
            pp_true,
            pp_pred,
            pp_labels,
            plots_dir / "confusion_matrix_postproc_windows_normalized.png",
            "Post-processing Window Confusion Matrix - Normalized",
            normalize=True,
        )
        plot_sequence_confusion_matrix(results_path, plots_dir)
        plot_raw_sequence_examples(results_path, plots_dir, limit=raw_sequence_examples)


def generate_export_experiment_plots(
    export_dir: Path = Path("export_experiments"),
    experiments: Sequence[str] = DEFAULT_EXPERIMENTS,
    raw_sequence_examples: int = 3,
) -> None:
    plt.style.use("default")
    plt.rcParams.update({"font.size": 11, "font.family": "serif"})

    for exp_id in experiments:
        generate_plots_for_experiment(export_dir / exp_id, raw_sequence_examples)


if __name__ == "__main__":
    generate_export_experiment_plots()
