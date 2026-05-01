"""
Anomaly Detection — Visual Verification
Generates scatter plots, score distributions, and confusion matrix
to VISUALLY prove how the model works.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Import data loading functions from evaluate_anomaly
from evaluate_anomaly import (
    load_models, load_real_test_data, inject_anomalies,
    CATEGORY_MAPPING
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)


def get_predictions(models, X_real, X_anomaly, category_labels, anomaly_source_devices):
    """Get predictions and scores for all data."""
    scaler = models['scaler']
    X_real_scaled = scaler.transform(X_real)
    X_anomaly_scaled = scaler.transform(X_anomaly)

    if 'stage3_models' in models:
        stage3_models = models['stage3_models']

        scores_real = np.zeros(len(X_real))
        pred_real = np.zeros(len(X_real))
        for i, cat in enumerate(category_labels):
            model = stage3_models.get(cat, list(stage3_models.values())[0])
            if isinstance(model, dict):
                knn = model['model']
                threshold = model['threshold']
                distances, _ = knn.kneighbors(X_real_scaled[i:i+1])
                avg_distance = distances.mean(axis=1)[0]
                pred_real[i] = -1 if avg_distance > threshold else 1
                scores_real[i] = threshold - avg_distance
            else:
                pred_real[i] = model.predict(X_real_scaled[i:i+1])[0]
                scores_real[i] = model.decision_function(X_real_scaled[i:i+1])[0]

        anomaly_cats = [CATEGORY_MAPPING[d] for d in anomaly_source_devices]
        scores_anomaly = np.zeros(len(X_anomaly))
        pred_anomaly = np.zeros(len(X_anomaly))
        for i, cat in enumerate(anomaly_cats):
            model = stage3_models.get(cat, list(stage3_models.values())[0])
            if isinstance(model, dict):
                knn = model['model']
                threshold = model['threshold']
                distances, _ = knn.kneighbors(X_anomaly_scaled[i:i+1])
                avg_distance = distances.mean(axis=1)[0]
                pred_anomaly[i] = -1 if avg_distance > threshold else 1
                scores_anomaly[i] = threshold - avg_distance
            else:
                pred_anomaly[i] = model.predict(X_anomaly_scaled[i:i+1])[0]
                scores_anomaly[i] = model.decision_function(X_anomaly_scaled[i:i+1])[0]
    else:
        iso = models['stage3_model']
        pred_real = iso.predict(X_real_scaled)
        scores_real = iso.decision_function(X_real_scaled)
        pred_anomaly = iso.predict(X_anomaly_scaled)
        scores_anomaly = iso.decision_function(X_anomaly_scaled)

    return pred_real, scores_real, pred_anomaly, scores_anomaly, X_real_scaled, X_anomaly_scaled


def plot_pca_scatter(X_real_scaled, X_anomaly_scaled, pred_real, pred_anomaly):
    """PCA scatter plot showing normal vs anomaly clusters."""
    print("   Generating PCA scatter plot...")

    # Combine and reduce to 2D
    X_all = np.vstack([X_real_scaled, X_anomaly_scaled])
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_all)

    X_real_2d = X_2d[:len(X_real_scaled)]
    X_anom_2d = X_2d[len(X_real_scaled):]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Plot 1: Ground Truth (what we KNOW)
    ax = axes[0]
    ax.scatter(X_real_2d[:, 0], X_real_2d[:, 1],
               c='#2196F3', alpha=0.4, s=15, label='Normal (Real Data)')
    ax.scatter(X_anom_2d[:, 0], X_anom_2d[:, 1],
               c='#F44336', alpha=0.4, s=15, label='Anomaly (Injected)')
    ax.set_title('Ground Truth Labels', fontsize=14, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Plot 2: Model Predictions
    ax = axes[1]
    # Normal data - model predictions
    real_correct = pred_real == 1
    real_wrong = pred_real == -1
    ax.scatter(X_real_2d[real_correct, 0], X_real_2d[real_correct, 1],
               c='#4CAF50', alpha=0.4, s=15, label=f'True Negative ({real_correct.sum()})')
    ax.scatter(X_real_2d[real_wrong, 0], X_real_2d[real_wrong, 1],
               c='#FF9800', alpha=0.6, s=20, label=f'False Positive ({real_wrong.sum()})')
    # Anomaly data - model predictions
    anom_correct = pred_anomaly == -1
    anom_wrong = pred_anomaly == 1
    ax.scatter(X_anom_2d[anom_correct, 0], X_anom_2d[anom_correct, 1],
               c='#F44336', alpha=0.4, s=15, label=f'True Positive ({anom_correct.sum()})')
    ax.scatter(X_anom_2d[anom_wrong, 0], X_anom_2d[anom_wrong, 1],
               c='#9C27B0', alpha=0.6, s=20, label=f'False Negative ({anom_wrong.sum()})')
    ax.set_title('Model Predictions', fontsize=14, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Anomaly Detection — PCA Scatter Plot (2D Projection)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'scatter_pca.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'scatter_pca.png'}")


def plot_score_distribution(scores_real, scores_anomaly):
    """Score distribution histogram — shows separation between normal and anomaly."""
    print("   Generating score distribution plot...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Anomaly scores (negative values)
    ax = axes[0]
    ax.hist(scores_anomaly, bins=50, alpha=0.7, color='#F44336', edgecolor='white')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Decision Threshold (score=0)')
    ax.set_xlabel('Anomaly Score (decision_function)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Anomaly Scores Distribution (n={len(scores_anomaly)})', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f'Mean: {np.mean(scores_anomaly):+.2f}\nStd: {np.std(scores_anomaly):.2f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#FFB6C1', alpha=0.7))

    # Right: Normal scores (positive values)
    ax = axes[1]
    ax.hist(scores_real, bins=50, alpha=0.7, color='#2196F3', edgecolor='white')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Decision Threshold (score=0)')
    ax.set_xlabel('Normal Score (decision_function)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Normal Scores Distribution (n={len(scores_real)})', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f'Mean: {np.mean(scores_real):+.4f}\nStd: {np.std(scores_real):.4f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#ADD8E6', alpha=0.7))

    gap = np.mean(scores_real) - np.mean(scores_anomaly)
    fig.suptitle(f'Anomaly Score Distribution — Normal vs Injected Anomalies\nScore Gap: {gap:+.2f}',
                 fontsize=14, fontweight='bold', y=1.00)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'score_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'score_distribution.png'}")


def plot_confusion_matrix(pred_real, pred_anomaly):
    """Confusion matrix heatmap."""
    print("   Generating confusion matrix...")

    y_true = np.concatenate([np.zeros(len(pred_real)), np.ones(len(pred_anomaly))])
    y_pred = np.concatenate([(pred_real == -1).astype(int), (pred_anomaly == -1).astype(int)])

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    labels = ['Normal', 'Anomaly']
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix — Anomaly Detection', fontsize=14, fontweight='bold')

    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            label_map = {(0,0): 'TN', (0,1): 'FP', (1,0): 'FN', (1,1): 'TP'}
            text = f'{cm[i, j]}\n({label_map[(i,j)]})'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=14)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'confusion_matrix.png'}")


def plot_roc_curve(scores_real, scores_anomaly):
    """ROC Curve with AUC score."""
    print("   Generating ROC curve...")

    y_true = np.concatenate([np.zeros(len(scores_real)), np.ones(len(scores_anomaly))])
    all_scores = np.concatenate([-scores_real, -scores_anomaly])

    fpr, tpr, _ = roc_curve(y_true, all_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(fpr, tpr, color='#2196F3', lw=2.5, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random (AUC = 0.500)')
    ax.fill_between(fpr, tpr, alpha=0.1, color='#2196F3')

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve — Anomaly Detection', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'roc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'roc_curve.png'}")


def plot_per_attack_detection(pred_anomaly, anomaly_attack_types):
    """Bar chart of detection rate per attack type."""
    print("   Generating per-attack detection chart...")

    attacks = sorted(set(anomaly_attack_types))
    rates = []
    for attack in attacks:
        mask = np.array([a == attack for a in anomaly_attack_types])
        detected = (pred_anomaly[mask] == -1).sum()
        total = mask.sum()
        rates.append(detected / total * 100)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#F44336' if r < 50 else '#FF9800' if r < 80 else '#4CAF50' for r in rates]
    bars = ax.barh(attacks, rates, color=colors, edgecolor='white', height=0.6)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f'{rate:.1f}%', va='center', fontsize=11, fontweight='bold')

    ax.set_xlabel('Detection Rate (%)', fontsize=12)
    ax.set_title('Anomaly Detection Rate by Attack Type', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 110)
    ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'attack_detection_rates.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'attack_detection_rates.png'}")


def plot_per_category_scatter(X_real_scaled, X_anomaly_scaled, category_labels,
                               anomaly_source_devices, pred_real, pred_anomaly):
    """Separate scatter plot for each category."""
    print("   Generating per-category scatter plots...")

    anomaly_cats = [CATEGORY_MAPPING[d] for d in anomaly_source_devices]
    categories = sorted(set(CATEGORY_MAPPING.values()))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for idx, cat in enumerate(categories):
        ax = axes[idx]

        # Filter data for this category
        real_mask = np.array([c == cat for c in category_labels])
        anom_mask = np.array([c == cat for c in anomaly_cats])

        X_cat = np.vstack([X_real_scaled[real_mask], X_anomaly_scaled[anom_mask]])
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_cat)

        n_real = real_mask.sum()
        X_real_2d = X_2d[:n_real]
        X_anom_2d = X_2d[n_real:]

        pred_r = pred_real[real_mask]
        pred_a = pred_anomaly[anom_mask]

        # Plot
        ax.scatter(X_real_2d[pred_r == 1, 0], X_real_2d[pred_r == 1, 1],
                   c='#4CAF50', alpha=0.5, s=20, label='Normal (correct)')
        ax.scatter(X_real_2d[pred_r == -1, 0], X_real_2d[pred_r == -1, 1],
                   c='#FF9800', alpha=0.7, s=25, label='Normal (FP)')
        ax.scatter(X_anom_2d[pred_a == -1, 0], X_anom_2d[pred_a == -1, 1],
                   c='#F44336', alpha=0.5, s=20, label='Anomaly (detected)')
        ax.scatter(X_anom_2d[pred_a == 1, 0], X_anom_2d[pred_a == 1, 1],
                   c='#9C27B0', alpha=0.7, s=25, label='Anomaly (missed)')

        fpr = (pred_r == -1).sum() / len(pred_r) * 100
        tpr = (pred_a == -1).sum() / len(pred_a) * 100 if len(pred_a) > 0 else 0

        ax.set_title(f'{cat.upper()}\nFPR={fpr:.0f}% | TPR={tpr:.0f}%',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Per-Category Anomaly Detection (PCA 2D)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'scatter_per_category.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {OUTPUT_DIR / 'scatter_per_category.png'}")


def main():
    print("=" * 60)
    print("  ANOMALY DETECTION — VISUAL VERIFICATION")
    print("=" * 60)

    # Load everything
    models = load_models()
    feature_list = models['feature_list']

    X_real, device_labels, category_labels = load_real_test_data(models, n_samples_per_device=50)
    X_anomaly, anomaly_attack_types, anomaly_source_devices = inject_anomalies(
        X_real, feature_list, device_labels
    )

    # Get predictions
    print("\n   Running predictions...")
    pred_real, scores_real, pred_anomaly, scores_anomaly, X_real_scaled, X_anomaly_scaled = \
        get_predictions(models, X_real, X_anomaly, category_labels, anomaly_source_devices)

    # Generate all plots
    print(f"\n   Generating plots to: {OUTPUT_DIR}")
    plot_pca_scatter(X_real_scaled, X_anomaly_scaled, pred_real, pred_anomaly)
    plot_score_distribution(scores_real, scores_anomaly)
    plot_confusion_matrix(pred_real, pred_anomaly)
    plot_roc_curve(scores_real, scores_anomaly)
    plot_per_attack_detection(pred_anomaly, anomaly_attack_types)
    plot_per_category_scatter(X_real_scaled, X_anomaly_scaled, category_labels,
                              anomaly_source_devices, pred_real, pred_anomaly)

    print(f"\n   ALL PLOTS SAVED to: {OUTPUT_DIR}")
    print("   Files generated:")
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"     - {f.name}")
    print("\n   Show these to your professor for visual verification!")


if __name__ == "__main__":
    main()
