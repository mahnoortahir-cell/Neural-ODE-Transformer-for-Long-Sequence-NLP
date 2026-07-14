import torch
from typing import Dict, Tuple

def compute_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """
    preds: tensor of shape (N,) or (N, C) -- if (N, C) will take argmax
    labels: tensor of shape (N,)
    returns: accuracy (0..1)
    """
    if preds.ndim == 2:
        preds = preds.argmax(dim=1)
    preds = preds.view(-1).cpu()
    labels = labels.view(-1).cpu()
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total if total > 0 else 0.0

def confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Returns a (num_classes x num_classes) confusion matrix where
    cm[i,j] = number of times true class i was predicted as j
    """
    if preds.ndim == 2:
        preds = preds.argmax(dim=1)
    preds = preds.view(-1).cpu()
    labels = labels.view(-1).cpu()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(labels.tolist(), preds.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm

def precision_recall_f1_from_confusion(cm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-class precision, recall, f1 from confusion matrix.
    Returns (precision, recall, f1) each tensor shape (num_classes,)
    """
    tp = torch.diag(cm).float()
    fp = cm.sum(dim=0).float() - tp
    fn = cm.sum(dim=1).float() - tp

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1

def aggregate_metrics(cm: torch.Tensor, average: str = "macro") -> Dict[str, float]:
    """
    Given confusion matrix, return dict with accuracy, precision, recall, f1.
    average: "macro" or "micro"
    """
    num_classes = cm.size(0)
    tp = torch.diag(cm).float().sum().item()
    total = cm.sum().item()
    accuracy = tp / total if total > 0 else 0.0

    prec_per, rec_per, f1_per = precision_recall_f1_from_confusion(cm)

    if average == "macro":
        precision = prec_per.mean().item()
        recall = rec_per.mean().item()
        f1 = f1_per.mean().item()
    elif average == "micro":
        # micro: compute total tp, fp, fn then compute scores
        tp_sum = torch.diag(cm).float().sum()
        fp_sum = (cm.sum(dim=0).float() - torch.diag(cm).float()).sum()
        fn_sum = (cm.sum(dim=1).float() - torch.diag(cm).float()).sum()
        precision = (tp_sum / (tp_sum + fp_sum + 1e-12)).item()
        recall = (tp_sum / (tp_sum + fn_sum + 1e-12)).item()
        f1 = (2 * precision * recall / (precision + recall + 1e-12))
    else:
        raise ValueError("average must be 'macro' or 'micro'")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }

def compute_metrics(preds: torch.Tensor, labels: torch.Tensor, num_classes: int, average: str = "macro") -> Dict[str, float]:
    """
    Convenience function:
      - builds confusion matrix,
      - returns aggregated metrics dict
    """
    cm = confusion_matrix(preds, labels, num_classes)
    return aggregate_metrics(cm, average=average)
