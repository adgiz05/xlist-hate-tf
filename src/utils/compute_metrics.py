import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(preds, labels, probs=None):
    """
    Compute metrics for evaluation.

    `preds` should be the predicted class labels [0, 1, ...].
    `labels` should be the true class labels [0, 1, ...].
    `probs` should be the predicted probabilities for the positive class (if available) [0.9, 0.1, ...].
    """
    
    # Calculate metrics
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    if probs is not None:
        auc = roc_auc_score(labels, probs)
    else:
        auc = float("nan")
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }

def compute_metrics_huggingface(eval_pred):
    preds, labels = eval_pred
    # Handle tuple logits
    logits = preds[0] if isinstance(preds, tuple) else preds
    # Predicted class
    pred_labels = logits.argmax(axis=-1)
    # Probabilities for AUC
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    
    return compute_metrics(pred_labels, labels, probs)