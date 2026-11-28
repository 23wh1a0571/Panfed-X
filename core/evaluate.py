import numpy as np
from sklearn.metrics import (
    recall_score,
    precision_score,
    roc_auc_score,
    cohen_kappa_score,
    confusion_matrix,
)


def compute_clinical_metrics(y_true, y_probs):
    """
    y_true: 1D array of integer class labels [0, 1, 2]
    y_probs: 2D array of softmax probabilities [N, 3]
    """
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    y_pred = np.argmax(y_probs, axis=1)

    sensitivity = recall_score(y_true, y_pred, average="macro", zero_division=0)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)

    # Macro specificity from per-class confusion matrices
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    specificities = []
    for c in range(3):
        tn = cm.sum() - (cm[c, :].sum() + cm[:, c].sum() - cm[c, c])
        fp = cm[:, c].sum() - cm[c, c]
        specificities.append(tn / (tn + fp + 1e-8))
    specificity = float(np.mean(specificities))

    try:
        auroc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
    except ValueError:
        auroc = 0.0

    return {
        "Sensitivity (Recall)": round(float(sensitivity), 4),
        "Specificity": round(specificity, 4),
        "Precision": round(float(precision), 4),
        "Macro AUROC": round(float(auroc), 4),
        "Cohen's Kappa": round(float(kappa), 4),
    }