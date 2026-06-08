"""Evaluation utilities for Fraud Detection project."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score
)


COLORS = plt.cm.tab10.colors


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    metrics = {
        'accuracy':  (y_pred == y_true).mean(),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall':    recall_score(y_true, y_pred, zero_division=0),
        'f1':        f1_score(y_true, y_pred, zero_division=0),
        'f2':        f1_score(y_true, y_pred, beta=2, zero_division=0),
    }
    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        metrics['avg_precision'] = average_precision_score(y_true, y_prob)
    return metrics


def print_metrics(name: str, metrics: dict):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<18}: {v:.4f}")


def plot_confusion_matrix(y_true, y_pred, title: str, ax=None):
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)


def plot_roc_curves(results: list, save_path: str = None):
    """results: list of (name, y_true, y_prob)"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, y_true, y_prob) in enumerate(results):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=COLORS[i % len(COLORS)])
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — All Models')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_pr_curves(results: list, save_path: str = None):
    """results: list of (name, y_true, y_prob)"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, y_true, y_prob) in enumerate(results):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f'{name} (AP={ap:.3f})', color=COLORS[i % len(COLORS)])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves — All Models')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_metric_comparison(results_df, metric: str = 'roc_auc', save_path: str = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    sorted_df = results_df.sort_values(metric, ascending=True)
    bars = ax.barh(sorted_df['Model'], sorted_df[metric], color=COLORS[:len(sorted_df)])
    ax.set_xlabel(metric.replace('_', ' ').title())
    ax.set_title(f'Model Comparison — {metric.replace("_", " ").title()}')
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, sorted_df[metric]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
