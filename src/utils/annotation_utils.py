import os
import numpy as np
from itertools import cycle
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

plt.style.available
plt.style.use('default')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

def plot_training_history(training_records, output_path=None):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(training_records['loss'], label='Train Loss')
    plt.plot(training_records['val_loss'], label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid()
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(training_records['accuracy'], label='Train Acc')
    plt.plot(training_records['val_accuracy'], label='Val Acc')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.grid()
    if output_path is not None:
        plt.savefig(f'{output_path}/training_history.png')
    plt.show()


def save_classification_report(y_test, y_pred, labels, path="classification_report.txt"):
    """
    Saves classification report to a .txt file.

    Parameters
    ----------
    y_test : np.ndarray
        Ground truth one-hot encoded labels or integer labels.
    y_pred : np.ndarray
        Predicted probabilities or integer labels.
    labels : list
        List of class names for the report.
    path : str
        Path to save the txt file.
    """
    # Ensure we work with argmax
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
    y_pred_argmax = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else y_pred

    # Generate classification report as string
    report = classification_report(y_true, y_pred_argmax, target_names=labels)

    # Save to file
    with open(os.path.join(path,'classification_report.txt'), "w") as f:
        f.write(report)

    print(f"✅ Classification report saved to {path}")


def save_confusion_matrix(y_test, y_pred, labels, path="confusion_matrix.png"):
    """
    Saves confusion matrix plot to an image file.

    Parameters
    ----------
    y_test : np.ndarray
        Ground truth one-hot encoded labels or integer labels.
    y_pred : np.ndarray
        Predicted probabilities or integer labels.
    labels : list
        List of class names for axis labels.
    path : str
        Path to save the image (e.g., .png, .jpg).
    """
    # Convert to argmax if one-hot/probabilities
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
    y_pred_argmax = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else y_pred

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred_argmax)

    # Create display
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    # Plot with style
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap='binary', xticks_rotation=0, ax=ax, colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()

    # Save to file
    plt.savefig(os.path.join(path,'confusion_matrix_gesture.png'), dpi=300)
    plt.close(fig)  # close figure to avoid overlapping in notebooks

    print(f"✅ Confusion matrix saved to {path}")


def save_roc_curve(y_test, y_pred, labels, path="roc_curve.png"):
    """
    Saves ROC curve plot with per-class and macro-average AUC.

    Parameters
    ----------
    y_test : np.ndarray
        Ground truth one-hot encoded labels or integer labels.
    y_pred : np.ndarray
        Predicted probabilities or integer labels.
    labels : list
        List of class names for plotting.
    path : str
        Path to save the ROC curve image.
    """
    # Ensure y_true is integer form
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test

    # Binarize for ROC curve
    y_true_bin = label_binarize(y_true, classes=range(len(labels)))

    # Compute ROC for each class
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(len(labels)):
        fpr[i], tpr[i], _ = roc_curve(
            y_true_bin[:, i],
            y_pred[:, i] if y_pred.ndim > 1 else (y_pred == i).astype(int)
        )
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(labels))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(labels)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(labels)

    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    # Plot ROC curves
    plt.figure(figsize=(6, 5))
    colors = cycle(["blue", "green", "red", "purple", "orange"])

    # Per-class curves
    for i, color in zip(range(len(labels)), colors):
        plt.plot(fpr[i], tpr[i], lw=2, color=color,
                 label=f"{labels[i]} (AUC = {roc_auc[i]:.2f})")

    # Macro-average curve
    plt.plot(
        fpr["macro"], tpr["macro"],
        color="black", linestyle="--", linewidth=2.5,
        label=f"Macro-average (AUC = {roc_auc['macro']:.2f})"
    )

    # Reference diagonal
    plt.plot([0, 1], [0, 1], "k--", lw=1)

    # Axis formatting
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True)
    plt.tight_layout()

    # Save and close
    plt.savefig(os.path.join(path,'roc_curve.png'), dpi=300)
    plt.close()

    print(f"✅ ROC curve (per-class + macro) saved to {path}")

def save_gesture_sequence_confusion_matrix(
    target_sequences, predicted_sequences, path="gesture_sequence_cm.png"
):
    """
    Saves confusion matrix for gesture sequence classification.

    Parameters
    ----------
    target_sequences : list of tuple
        True gesture subsequences (as tuples of gestures).
    predicted_sequences : list of tuple
        Predicted gesture subsequences (as tuples of gestures).
    gesture_confidence_rule : dict
        Mapping {gesture_sequence_tuple: label_index}.
    path : str
        Path to save the confusion matrix plot.
    """

    gesture_confidence_rule = {
        ("G1", "G2", "G3", "G4"): 0,
        ("G1", "G2", "G4"): 1,
        ("G1", "G2", "G3"): 2,
        ("G1", "G2"): 3,
        ("G1", "G3"): 4,
        ("G1", "G4"): 5,
    }

    # Map gesture sequences to integer labels
    target_sequences_label = [gesture_confidence_rule[seq] for seq in target_sequences]
    predicted_sequences_label = [gesture_confidence_rule[seq] for seq in predicted_sequences]

    # Get readable labels for confusion matrix
    Labels_Gesture_Sequence = list(gesture_confidence_rule.keys())

    # Compute confusion matrix
    cm = confusion_matrix(target_sequences_label, predicted_sequences_label)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=Labels_Gesture_Sequence)
    disp.plot(cmap="binary", xticks_rotation=90, ax=ax, colorbar=False)
    plt.title("Confusion Matrix (Gesture Sequences)")
    plt.tight_layout()

    # Save and close
    plt.savefig(os.path.join(path,'confusion_matrix_sequence.png'), dpi=300)
    plt.close(fig)

    print(f"✅ Gesture sequence confusion matrix saved to {path}")