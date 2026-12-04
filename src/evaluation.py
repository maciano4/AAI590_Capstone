"""Metrics and plotting helpers shared by notebooks 03-05."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def scores(y_true, y_pred) -> dict:
    """Accuracy and macro-averaged F1 (the two metrics reported in the paper)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}


def plot_history(history: dict, title: str, save_path=None):
    """Train/validation accuracy and loss curves from a Keras History.history dict."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["accuracy"], label="Train")
    axes[0].plot(history["val_accuracy"], label="Val")
    axes[0].set_title(f"{title} Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history["loss"], label="Train")
    axes[1].plot(history["val_loss"], label="Val")
    axes[1].set_title(f"{title} Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_cm(y_true, y_pred, class_names, title, save_path=None, ax=None):
    """Confusion matrix heat-map (rows = true class, columns = predicted class)."""
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    own_fig = ax is None
    if own_fig:
        plt.figure(figsize=(7, 5))
        ax = plt.gca()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(title); ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    if own_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
    return cm
