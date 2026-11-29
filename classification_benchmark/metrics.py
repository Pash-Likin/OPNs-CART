"""Classification metrics with an explicit, fixed class axis."""
import numpy as np

METRICS = ("accuracy", "macro_f1", "weighted_f1")


def classification_metrics(truth, prediction, classes):
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    classes = np.unique(np.asarray(classes))
    if truth.ndim != 1 or truth.shape != prediction.shape or not len(truth) or not len(classes):
        raise ValueError("Nonempty, matching one-dimensional label arrays are required")
    if not np.isin(truth, classes).all() or not np.isin(prediction, classes).all():
        raise ValueError("Observed labels are outside the declared class axis")
    observed = np.searchsorted(classes, truth)
    predicted = np.searchsorted(classes, prediction)
    confusion = np.bincount(observed * len(classes) + predicted,
                            minlength=len(classes) ** 2).reshape(len(classes), len(classes))
    support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    denominator = support + predicted_support
    f1 = np.divide(2.0 * true_positive, denominator,
                   out=np.zeros(len(classes), dtype=float), where=denominator > 0)
    scores = {"accuracy": float(true_positive.sum() / len(truth)),
              "macro_f1": float(np.mean(f1)),
              "weighted_f1": float(np.dot(support, f1) / len(truth))}
    details = [{"class": label.item(), "support": int(support[index]),
                "predicted_support": int(predicted_support[index]),
                "true_positive": int(true_positive[index]),
                "false_positive": int(predicted_support[index] - true_positive[index]),
                "false_negative": int(support[index] - true_positive[index]),
                "recall": float(true_positive[index] / support[index]) if support[index] else 0.0,
                "f1": float(f1[index])}
               for index, label in enumerate(classes)]
    return scores, details
