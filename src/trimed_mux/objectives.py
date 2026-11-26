"""Losses and metrics; all reported multi-class quantities are macro one-vs-rest."""
import numpy as np
import torch
from torch.nn import functional as F


def distillation_loss(student_logits, teacher_logits, temperature):
    """KL(p_teacher || p_student), with the standard temperature-squared factor."""
    return temperature ** 2 * F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits.detach() / temperature, dim=1), reduction="batchmean")


def feature_loss(student_features, teacher_features):
    return (F.normalize(student_features, dim=1) -
            F.normalize(teacher_features.detach(), dim=1)).square().sum(1).mean()


def classification_metrics(y_true, y_pred, classes):
    """Predictions outside [0, classes) are counted as errors (e.g. wrong domain)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("Cannot score an empty test set")
    recall, specificity, precision, f1, per_class = [], [], [], [], []
    confusion = np.zeros((classes, classes + 1), dtype=int)
    for a, b in zip(y_true, y_pred):
        confusion[a, b if 0 <= b < classes else classes] += 1
    for c in range(classes):
        pos, pred = y_true == c, y_pred == c
        tp, fn = int((pos & pred).sum()), int((pos & ~pred).sum())
        fp, tn = int((~pos & pred).sum()), int((~pos & ~pred).sum())
        r = tp / (tp + fn) if tp + fn else float("nan")
        s = tn / (tn + fp) if tn + fp else float("nan")
        p = tp / (tp + fp) if tp + fp else 0.0
        f = 2 * tp / (2 * tp + fn + fp) if 2 * tp + fn + fp else 0.0
        recall.append(r); specificity.append(s); precision.append(p); f1.append(f)
        per_class.append({"class": c, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                          "sensitivity": r, "specificity": s, "f1": f})
    return {"n": len(y_true), "accuracy": float((y_true == y_pred).mean()),
            "sensitivity": float(np.nanmean(recall)), "specificity": float(np.nanmean(specificity)),
            "macro_f1": float(np.nanmean(f1)), "confusion": confusion.tolist(), "per_class": per_class}


def class_weights(labels, classes):
    counts = torch.bincount(torch.as_tensor(labels).long(), minlength=classes).float()
    if (counts == 0).any():
        raise ValueError("Every class must appear in the training partition")
    return counts.sum() / (classes * counts)
