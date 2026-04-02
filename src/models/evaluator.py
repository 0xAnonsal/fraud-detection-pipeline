"""
Model evaluation: metrics suited for imbalanced fraud detection.
"""

import logging
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    roc_auc: float
    pr_auc: float
    f1: float
    classification_report: str

    def __str__(self) -> str:
        return (
            f"\n{'='*50}\n"
            f"  ROC-AUC : {self.roc_auc:.4f}\n"
            f"  PR-AUC  : {self.pr_auc:.4f}\n"
            f"  F1      : {self.f1:.4f}\n"
            f"{'='*50}\n"
            f"{self.classification_report}"
        )


class ModelEvaluator:
    """Evaluates fraud detection model performance using fraud-appropriate metrics."""

    def evaluate(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> EvaluationReport:
        roc_auc = roc_auc_score(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        f1 = f1_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=["Legit", "Fraud"])

        result = EvaluationReport(roc_auc=roc_auc, pr_auc=pr_auc, f1=f1, classification_report=report)
        logger.info("Evaluation complete:%s", result)
        return result

    def plot_roc_curve(self, y_true: pd.Series, y_proba: np.ndarray, save_path: str = "artifacts/roc_curve.png") -> None:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.4f})", color="#2563eb", lw=2)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — Fraud Detection")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("ROC curve saved to %s", save_path)

    def plot_precision_recall(self, y_true: pd.Series, y_proba: np.ndarray, save_path: str = "artifacts/pr_curve.png") -> None:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(recall, precision, label=f"PR curve (AP = {pr_auc:.4f})", color="#16a34a", lw=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve — Fraud Detection")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Precision-Recall curve saved to %s", save_path)

    def plot_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray, save_path: str = "artifacts/confusion_matrix.png") -> None:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit", "Fraud"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", save_path)
