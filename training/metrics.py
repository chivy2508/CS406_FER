"""Seven-class metrics; no omission of rare classes."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def classification_metrics(y_true, y_pred):
    labels = np.arange(7)
    p, r, f, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": [{"label": int(i), "precision": float(p[i]), "recall": float(r[i]),
                       "f1": float(f[i]), "support": int(support[i])} for i in labels],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n": len(y_true),
    }
    return result
