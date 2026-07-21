from sklearn.metrics import accuracy_score, precision_score, recall_score

def evaluate_multiclass_metrics(true_labels, predicted_labels):
    """
    Calculate Accuracy, Precision (Macro), and Recall (Macro).

    Args:
        true_labels (list): Ground truth labels
        predicted_labels (list): Predicted labels

    Returns:
        dict: Performance metrics
    """
    # Calculate Accuracy
    accuracy = accuracy_score(true_labels, predicted_labels)

    # Calculate Precision and Recall with 'macro' averaging
    # (Average of scores for each class without weighting by support)
    precision = precision_score(true_labels, predicted_labels, average='macro', zero_division=0)
    recall = recall_score(true_labels, predicted_labels, average='macro', zero_division=0)

    return {
        'test_accuracy': accuracy,
        'test_precision': precision,
        'test_recall': recall
    }

# # --- Your Data ---
# true = [4, 4, 4, 4, 0, 2, 0, 4, 4, 4, 4, 1, 1, 1, 3, 2, 4, 4, 4, 2]
# predicted = [4, 4, 4, 4, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 3, 2, 4, 4, 4, 2] # Wait, looking at your previous prompt...
#
# # Re-checking your input arrays:
# true_labels = [4, 4, 4, 4, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 1, 4, 4, 4, 2]
# predicted_labels = [4, 4, 4, 4, 0, 2, 0, 4, 4, 4, 4, 1, 1, 1, 3, 2, 4, 4, 4, 2]
#
# # Run the function
# results = evaluate_multiclass_metrics(true_labels, predicted_labels)
#
# print(f"Accuracy:  {results['accuracy']:.2%}")
# print(f"Precision: {results['precision']:.2%}")
# print(f"Recall:    {results['recall']:.2%}")