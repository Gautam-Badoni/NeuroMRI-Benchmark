import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, log_loss)
from . import CLASSES


def metrics(y, probabilities):
    y = np.asarray(y)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")

    if (probabilities < 0).any():
        raise ValueError("Negative probabilities")

    row_sums = probabilities.sum(axis=1, keepdims=True)

    if (row_sums <= 0).any():
        raise ValueError("Invalid probability sums")

    probabilities = probabilities / row_sums
    pred = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=np.arange(len(CLASSES)), average="macro", zero_division=0)
    conf = probabilities.max(axis=1)
    correct = y == pred
    ece = sum(float(mask.mean())*abs(float(correct[mask].mean())-float(conf[mask].mean()))
              for lo, hi in zip(np.linspace(0,1,16)[:-1], np.linspace(0,1,16)[1:])
              if (mask := ((conf >= lo) & (conf < hi if hi < 1 else conf <= hi))).any())
    return {"accuracy": float(accuracy_score(y,pred)), "balanced_accuracy": float(balanced_accuracy_score(y,pred)),
            "macro_f1": float(f1), "macro_precision": float(precision), "macro_recall": float(recall),
            "loss": float(log_loss(y, probabilities, labels=np.arange(len(CLASSES)))),
            "ece_15_bins": float(ece), "n": len(y)}


def save_evaluation(out, paths, labels, probs, group_ids=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pred = probs.argmax(axis=1)
    score = metrics(labels, probs)
    report = classification_report(labels, pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, pred, labels=range(len(CLASSES)))
    (out/"metrics.json").write_text(json.dumps(score, indent=2))
    pd.DataFrame(report).T.to_csv(out/"classification_report.csv")
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out/"confusion_matrix.csv")
    predictions = pd.DataFrame({"path": paths, "true_label": labels, "pred_label": pred,
                                "true_class": [CLASSES[i] for i in labels],
                                "pred_class": [CLASSES[i] for i in pred], "confidence": probs.max(axis=1)})
    if group_ids is not None:
        predictions["group_id"] = group_ids
    for i, name in enumerate(CLASSES):
        predictions[f"prob_{name}"] = probs[:,i]
    predictions.to_csv(out/"predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(11,9))
    ax.imshow(matrix, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=9,
                    color="white" if matrix[i,j] > matrix.max()/2 else "black")
    ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted label", ylabel="True label", title="Confusion matrix (image level)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out/"confusion_matrix.png", dpi=160)
    plt.close(fig)
    return score


def plot_history(history, out):
    df = pd.DataFrame(history)
    df.to_csv(Path(out)/"history.csv", index=False)
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    for col in ["train_clean_accuracy","val_accuracy","val_macro_f1"]:
        if col in df:
            axes[0].plot(df.epoch,df[col],label=col)
    for col in ["train_clean_loss","val_loss"]:
        if col in df:
            axes[1].plot(df.epoch,df[col],label=col)
    for ax, title in zip(axes, ["Clean accuracy and macro-F1","Unweighted log loss"]):
        ax.set(xlabel="Epoch",title=title)
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(Path(out)/"learning_curves.png",dpi=150)
    plt.close(fig)
