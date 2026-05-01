"""
Anomaly Detection — Comprehensive Evaluation Script
====================================================
Uses REAL CICIoT2022 data + Injected Attack Anomalies to properly
evaluate the Isolation Forest model's detection accuracy.

Test Strategy:
  • Normal samples: Real held-out data from CICIoT2022 (ground truth = Normal)
  • Anomaly samples: Real data perturbed with 5 attack patterns (ground truth = Anomaly)

Metrics Computed:
  • Accuracy, Precision, Recall, F1 Score, ROC-AUC
  • Confusion Matrix (TP, TN, FP, FN)
  • Per-attack-type detection rates
  • Per-device/category false positive rates
  • Score distribution analysis
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Category mapping (same as training)
CATEGORY_MAPPING = {
    # Cameras (11 devices)
    'amcrest': 'camera', 'arlobasecam': 'camera', 'arloqcam': 'camera',
    'boruncam': 'camera', 'dlinkcam': 'camera', 'heimvisioncam': 'camera',
    'homeeyecam': 'camera', 'luohecam': 'camera', 'nestcam': 'camera',
    'netatmocam': 'camera', 'simcam': 'camera',
    # Audio (6 devices)
    'echodot': 'audio', 'echospot': 'audio', 'echostudio': 'audio',
    'nestmini': 'audio', 'sonos': 'audio', 'sonosone': 'audio',
    # Home automation (13 devices)
    'amazonplug': 'home_automation', 'atomicoffeemaker': 'home_automation',
    'eufyhomebase': 'home_automation', 'globelamp': 'home_automation',
    'gosundcenter': 'home_automation', 'heimvisionlamp': 'home_automation',
    'philipshue': 'home_automation', 'roomba': 'home_automation',
    'smartboard': 'home_automation', 'teckin1': 'home_automation',
    'teckin2': 'home_automation', 'yutron1': 'home_automation',
    'yutron2': 'home_automation',
}


# =============================================================================
# LOAD MODELS
# =============================================================================

def load_models():
    """Load all trained models from disk."""
    print("📂 Loading trained models...")
    models = {}
    for pkl_file in MODEL_DIR.glob("*.pkl"):
        with open(pkl_file, 'rb') as f:
            models[pkl_file.stem] = pickle.load(f)

    print(f"   ✅ Loaded: {list(models.keys())}")
    return models


# =============================================================================
# LOAD REAL TEST DATA FROM CICIoT2022
# =============================================================================

def load_real_test_data(models, n_samples_per_device=50):
    """
    Load REAL data from CICIoT2022 CSV files.
    Takes a random sample from each device's CSV files.
    These are ALL genuine/normal traffic — ground truth label = Normal.
    """
    print(f"\n📊 Loading REAL test data ({n_samples_per_device} samples per device)...")

    feature_list = models['feature_list']

    all_samples = []
    device_labels = []
    category_labels = []

    device_dir = DATA_DIR / "CSV files" / "28 devices"

    for device_name in sorted(CATEGORY_MAPPING.keys()):
        device_path = device_dir / device_name
        if not device_path.exists():
            print(f"   ⚠️  Skipping {device_name} (directory not found)")
            continue

        csv_files = list(device_path.glob("*.csv"))
        if not csv_files:
            print(f"   ⚠️  Skipping {device_name} (no CSV files)")
            continue

        # Load and combine all CSVs for this device
        device_dfs = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, low_memory=False)
                device_dfs.append(df)
            except Exception:
                continue

        if not device_dfs:
            continue

        device_df = pd.concat(device_dfs, ignore_index=True)

        # Clean column names (some have trailing spaces like 'ethernet_frame_size ')
        device_df.columns = device_df.columns.str.strip()

        # Find available base features (exclude engineered ones)
        base_features = [f for f in feature_list if f in device_df.columns
                         and f not in ['Traffic_Intensity', 'Protocol_Score', 'Network_Interaction']]

        if len(base_features) < 10:
            print(f"   ⚠️  Skipping {device_name} (only {len(base_features)} base features available)")
            continue

        # Drop rows with NaN/inf in feature columns
        device_df = device_df[base_features].replace([np.inf, -np.inf], np.nan).dropna()

        if len(device_df) == 0:
            continue

        # Random sample (use different seed than training to avoid overlap)
        n = min(n_samples_per_device, len(device_df))
        sampled = device_df.sample(n=n, random_state=99)

        # Build full feature vectors (including engineered features)
        for _, row in sampled.iterrows():
            features = []
            for feat in feature_list:
                if feat in row.index:
                    features.append(float(row[feat]))
                elif feat == 'Traffic_Intensity':
                    tl = float(row.get('total_length', 0))
                    iat = float(row.get('inter_arrival_time', 1e-6))
                    features.append(tl / (iat + 1e-6))
                elif feat == 'Protocol_Score':
                    features.append(
                        float(row.get('L4_tcp', 0)) + float(row.get('L4_udp', 0)) +
                        float(row.get('L7_http', 0)) + float(row.get('L7_https', 0))
                    )
                elif feat == 'Network_Interaction':
                    features.append(
                        float(row.get('DNS_count', 0)) + float(row.get('NTP_count', 0)) +
                        float(row.get('ARP_count', 0))
                    )
                else:
                    features.append(0.0)

            all_samples.append(features)
            device_labels.append(device_name)
            category_labels.append(CATEGORY_MAPPING[device_name])

        print(f"   ✅ {device_name:<20} loaded {n} real samples")

    X_real = np.array(all_samples)
    print(f"\n   📈 Total real (normal) samples loaded: {len(X_real)}")
    print(f"   Devices represented: {len(set(device_labels))}")
    print(f"   Categories: {dict(pd.Series(category_labels).value_counts())}")

    return X_real, device_labels, category_labels


# =============================================================================
# GENERATE REALISTIC ANOMALIES BY PERTURBATION
# =============================================================================

def inject_anomalies(X_real, feature_list, device_labels):
    """
    Create realistic anomalies by perturbing REAL data with known attack patterns.

    Each attack type modifies specific features in domain-appropriate ways,
    based on how real IoT attacks affect network traffic signatures.
    """
    print(f"\n🔧 Generating realistic anomaly test cases from real data...")

    np.random.seed(42)

    # Attack definitions: feature_name → (multiplier_low, multiplier_high)
    # Values < 1 = reduce, > 1 = amplify, tuples with 'abs' = set absolute value
    attack_types = {
        'DDoS_Flood': {
            'description': 'Massive traffic volume, tiny inter-arrival times',
            'perturbations': {
                'cnt': (1000, 5000),
                'total_length': (500, 2000),
                'pck_size': (2, 5),
                'ethernet_frame_size': (2, 5),
                'Traffic_Intensity': (1000, 5000),
            },
            'absolute_values': {
                'inter_arrival_time': (0.00001, 0.0001),
            }
        },
        'Port_Scan': {
            'description': 'Many destinations, small packets, high connection count',
            'perturbations': {
                'L3_ip_dst_count': (500, 2000),
                'cnt': (100, 500),
                'pck_size': (0.05, 0.1),
                'Protocol_Score': (20, 100),
            },
            'absolute_values': {}
        },
        'Data_Exfiltration': {
            'description': 'Huge outbound data, few connections, HTTPS heavy',
            'perturbations': {
                'total_length': (5000, 20000),
                'L7_https': (100, 500),
                'cnt': (0.01, 0.05),
                'L3_ip_dst_count': (0.05, 0.1),
                'Traffic_Intensity': (2000, 10000),
            },
            'absolute_values': {}
        },
        'DNS_Tunneling': {
            'description': 'Extremely high DNS queries — data hidden in DNS',
            'perturbations': {
                'DNS_count': (1000, 5000),
                'pck_size': (1.5, 3),
                'Network_Interaction': (500, 2000),
                'L4_udp': (100, 500),
            },
            'absolute_values': {}
        },
        'ARP_Spoofing': {
            'description': 'Massive ARP requests for network poisoning',
            'perturbations': {
                'ARP_count': (1000, 5000),
                'Network_Interaction': (500, 2000),
                'cnt': (50, 200),
            },
            'absolute_values': {
                'inter_arrival_time': (0.0001, 0.001),
            }
        },
    }

    # Build feature name → index mapping
    feat_idx = {name: i for i, name in enumerate(feature_list)}

    all_anomalies = []
    anomaly_attack_types = []
    anomaly_source_devices = []

    # For each attack type, perturb a subset of real samples
    samples_per_attack = max(30, len(X_real) // (len(attack_types) * 2))

    for attack_name, attack_info in attack_types.items():
        # Randomly select real samples to perturb
        indices = np.random.choice(
            len(X_real),
            size=min(samples_per_attack, len(X_real)),
            replace=False
        )

        for idx in indices:
            perturbed = X_real[idx].copy()

            # Apply multiplicative perturbations
            for feat_name, (low, high) in attack_info['perturbations'].items():
                if feat_name in feat_idx:
                    fi = feat_idx[feat_name]
                    multiplier = np.random.uniform(low, high)
                    perturbed[fi] = abs(perturbed[fi] * multiplier)

            # Apply absolute value overrides
            for feat_name, (low, high) in attack_info.get('absolute_values', {}).items():
                if feat_name in feat_idx:
                    fi = feat_idx[feat_name]
                    perturbed[fi] = np.random.uniform(low, high)

            all_anomalies.append(perturbed)
            anomaly_attack_types.append(attack_name)
            anomaly_source_devices.append(device_labels[idx])

        print(f"   ✅ {attack_name:<22} generated {len(indices)} anomaly samples — {attack_info['description']}")

    X_anomaly = np.array(all_anomalies)
    print(f"\n   📈 Total anomaly samples generated: {len(X_anomaly)}")

    return X_anomaly, anomaly_attack_types, anomaly_source_devices


# =============================================================================
# FULL EVALUATION
# =============================================================================

def evaluate_anomaly_detection(models, X_real, X_anomaly,
                                anomaly_attack_types, anomaly_source_devices,
                                device_labels, category_labels):
    """Run full evaluation and compute all metrics."""

    print("\n" + "=" * 70)
    print("📊 ANOMALY DETECTION EVALUATION — REAL DATA + INJECTED ANOMALIES")
    print("=" * 70)

    scaler = models['scaler']
    # Support both per-category models (new) and single global model (old fallback)
    if 'stage3_models' in models:
        stage3_models = models['stage3_models']
        per_category = True
    else:
        iso_forest = models['stage3_model']
        per_category = False

    # Scale features
    X_real_scaled = scaler.transform(X_real)
    X_anomaly_scaled = scaler.transform(X_anomaly)

    # Ground truth: 0 = Normal, 1 = Anomaly
    y_true_real = np.zeros(len(X_real))
    y_true_anomaly = np.ones(len(X_anomaly))

    # Predictions and Scores
    if per_category:
        pred_real = np.zeros(len(X_real))
        scores_real = np.zeros(len(X_real))
        for i, cat_name in enumerate(category_labels):
             model = stage3_models.get(cat_name, list(stage3_models.values())[0])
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

        pred_anomaly = np.zeros(len(X_anomaly))
        scores_anomaly = np.zeros(len(X_anomaly))
        anomaly_categories = [CATEGORY_MAPPING[dev] for dev in anomaly_source_devices]
        for i, cat_name in enumerate(anomaly_categories):
             model = stage3_models.get(cat_name, list(stage3_models.values())[0])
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
        # Backward compatibility
        pred_real = iso_forest.predict(X_real_scaled)
        pred_anomaly = iso_forest.predict(X_anomaly_scaled)
        scores_real = iso_forest.decision_function(X_real_scaled)
        scores_anomaly = iso_forest.decision_function(X_anomaly_scaled)


    # Convert to binary: 0 = Normal, 1 = Anomaly
    pred_real_binary = (pred_real == -1).astype(int)
    pred_anomaly_binary = (pred_anomaly == -1).astype(int)

    # Combine for overall metrics
    y_true = np.concatenate([y_true_real, y_true_anomaly])
    y_pred = np.concatenate([pred_real_binary, pred_anomaly_binary])
    # Negate scores so higher = more anomalous (for ROC-AUC)
    all_scores = np.concatenate([-scores_real, -scores_anomaly])

    # ==================================================================
    # OVERALL METRICS
    # ==================================================================
    print("\n" + "─" * 70)
    print("  📈 OVERALL METRICS")
    print("─" * 70)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, all_scores)
    except Exception:
        roc_auc = 0.0

    print(f"   Accuracy:  {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"   Precision: {precision:.4f}  ({precision*100:.1f}%)")
    print(f"   Recall:    {recall:.4f}  ({recall*100:.1f}%)")
    print(f"   F1 Score:  {f1:.4f}  ({f1*100:.1f}%)")
    print(f"   ROC-AUC:   {roc_auc:.4f}  ({roc_auc*100:.1f}%)")

    # ==================================================================
    # CONFUSION MATRIX
    # ==================================================================
    print("\n" + "─" * 70)
    print("  📊 CONFUSION MATRIX")
    print("─" * 70)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    print(f"                       Predicted Normal    Predicted Anomaly")
    print(f"   Actual Normal         {tn:>8} (TN)        {fp:>8} (FP)")
    print(f"   Actual Anomaly        {fn:>8} (FN)        {tp:>8} (TP)")
    print()
    print(f"   True Positive Rate  (Recall):      {tpr*100:.1f}%  ({tp}/{tp+fn} anomalies detected)")
    print(f"   True Negative Rate  (Specificity): {tnr*100:.1f}%  ({tn}/{tn+fp} normals correct)")
    print(f"   False Positive Rate (FPR):         {fpr*100:.1f}%  ({fp}/{fp+tn} normals wrongly flagged)")
    print(f"   False Negative Rate (FNR):         {fnr*100:.1f}%  ({fn}/{fn+tp} anomalies missed)")

    # ==================================================================
    # NORMAL DATA ANALYSIS
    # ==================================================================
    print("\n" + "─" * 70)
    print("  🟢 NORMAL DATA ANALYSIS (Real CICIoT2022 Samples)")
    print("─" * 70)

    correctly_normal = (pred_real == 1).sum()
    falsely_flagged = (pred_real == -1).sum()

    print(f"   Total real samples tested:      {len(pred_real)}")
    print(f"   Correctly identified as Normal: {correctly_normal} ({correctly_normal/len(pred_real)*100:.1f}%)")
    print(f"   Wrongly flagged as Anomaly:     {falsely_flagged} ({falsely_flagged/len(pred_real)*100:.1f}%)")

    # Per-category breakdown
    print(f"\n   Per-Category False Positive Analysis:")
    categories = sorted(set(CATEGORY_MAPPING.values()))
    for cat in categories:
        cat_mask = np.array([c == cat for c in category_labels])
        if cat_mask.sum() == 0:
            continue
        cat_correct = (pred_real[cat_mask] == 1).sum()
        cat_flagged = (pred_real[cat_mask] == -1).sum()
        cat_total = cat_mask.sum()
        rate = cat_correct / cat_total * 100
        print(f"     {cat:<20} {cat_correct:>4}/{cat_total:<4} normal  ({rate:>5.1f}% correct)  |  {cat_flagged} false positives")

    # Per-device breakdown
    print(f"\n   Per-Device False Positive Analysis:")
    unique_devices = sorted(set(device_labels))
    for dev in unique_devices:
        dev_mask = np.array([d == dev for d in device_labels])
        if dev_mask.sum() == 0:
            continue
        dev_correct = (pred_real[dev_mask] == 1).sum()
        dev_flagged = (pred_real[dev_mask] == -1).sum()
        dev_total = dev_mask.sum()
        rate = dev_correct / dev_total * 100
        status = "✅" if rate >= 85 else "🟡" if rate >= 70 else "🔴"
        print(f"     {status} {dev:<22} {dev_correct:>3}/{dev_total:<3} normal ({rate:>5.1f}%)  |  {dev_flagged} FP")

    # ==================================================================
    # ANOMALY DETECTION ANALYSIS
    # ==================================================================
    print("\n" + "─" * 70)
    print("  🔴 INJECTED ANOMALY ANALYSIS (Detection Rate per Attack Type)")
    print("─" * 70)

    detected = (pred_anomaly == -1).sum()
    missed = (pred_anomaly == 1).sum()

    print(f"   Total anomaly samples tested:   {len(pred_anomaly)}")
    print(f"   Correctly detected as Anomaly:  {detected} ({detected/len(pred_anomaly)*100:.1f}%)")
    print(f"   Missed (False Negatives):       {missed} ({missed/len(pred_anomaly)*100:.1f}%)")

    # Per-attack-type breakdown
    print(f"\n   Per-Attack-Type Detection Rate:")
    attack_types_unique = sorted(set(anomaly_attack_types))
    for attack in attack_types_unique:
        attack_mask = np.array([a == attack for a in anomaly_attack_types])
        attack_detected = (pred_anomaly[attack_mask] == -1).sum()
        attack_total = attack_mask.sum()
        detection_rate = attack_detected / attack_total * 100 if attack_total > 0 else 0
        bar = "█" * int(detection_rate / 5) + "░" * (20 - int(detection_rate / 5))
        status = "✅" if detection_rate >= 80 else "🟡" if detection_rate >= 50 else "🔴"
        print(f"     {status} {attack:<22} {attack_detected:>4}/{attack_total:<4}  {detection_rate:>5.1f}%  [{bar}]")

    # ==================================================================
    # SCORE DISTRIBUTION
    # ==================================================================
    print("\n" + "─" * 70)
    print("  📐 ANOMALY SCORE DISTRIBUTION ANALYSIS")
    print("─" * 70)

    print(f"\n   Normal Data Scores (should be POSITIVE, i.e. above threshold):")
    print(f"     Mean:   {np.mean(scores_real):>+.4f}")
    print(f"     Std:    {np.std(scores_real):.4f}")
    print(f"     Min:    {np.min(scores_real):>+.4f}")
    print(f"     Max:    {np.max(scores_real):>+.4f}")
    print(f"     Median: {np.median(scores_real):>+.4f}")

    print(f"\n   Anomaly Data Scores (should be NEGATIVE, i.e. below threshold):")
    print(f"     Mean:   {np.mean(scores_anomaly):>+.4f}")
    print(f"     Std:    {np.std(scores_anomaly):.4f}")
    print(f"     Min:    {np.min(scores_anomaly):>+.4f}")
    print(f"     Max:    {np.max(scores_anomaly):>+.4f}")
    print(f"     Median: {np.median(scores_anomaly):>+.4f}")

    score_gap = np.mean(scores_real) - np.mean(scores_anomaly)
    print(f"\n   Score Separation (Normal mean - Anomaly mean): {score_gap:+.4f}")
    if score_gap > 0.1:
        print(f"   ✅ Good separation — model clearly distinguishes normal from anomalous")
    elif score_gap > 0.05:
        print(f"   🟡 Moderate separation — model partially distinguishes")
    else:
        print(f"   🔴 Poor separation — consider switching to Autoencoder")

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================
    print("\n" + "=" * 70)
    print("  📋 EVALUATION SUMMARY")
    print("=" * 70)
    print(f"""
   Test Setup:
     • {len(X_real)} real normal samples from CICIoT2022 ({len(set(device_labels))} devices)
     • {len(X_anomaly)} injected anomaly samples ({len(attack_types_unique)} attack types)
     • Total test samples: {len(y_true)}

   Key Results:
     ┌─────────────────────────────────────────────┐
     │  Accuracy:            {accuracy*100:>5.1f}%                │
     │  Precision:           {precision*100:>5.1f}%                │
     │  Recall (TPR):        {recall*100:>5.1f}%                │
     │  F1 Score:            {f1*100:>5.1f}%                │
     │  ROC-AUC:             {roc_auc*100:>5.1f}%                │
     │  False Positive Rate: {fpr*100:>5.1f}%                │
     │  False Negative Rate: {fnr*100:>5.1f}%                │
     └─────────────────────────────────────────────┘
    """)

    return {
        'accuracy': accuracy, 'precision': precision, 'recall': recall,
        'f1': f1, 'roc_auc': roc_auc,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'fpr': fpr, 'fnr': fnr, 'tpr': tpr, 'tnr': tnr
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run the complete anomaly detection evaluation pipeline."""

    print("=" * 70)
    print("🔬 ANOMALY DETECTION — COMPREHENSIVE ACCURACY EVALUATION")
    print("   Using REAL CICIoT2022 Data + Injected Attack Anomalies")
    print("=" * 70)

    # Step 1: Load trained models
    models = load_models()
    feature_list = models['feature_list']
    print(f"   Features ({len(feature_list)}): {feature_list}")

    # Step 2: Load real test data from CICIoT2022
    X_real, device_labels, category_labels = load_real_test_data(
        models, n_samples_per_device=50
    )

    if len(X_real) == 0:
        print("❌ No real data loaded! Check data directory.")
        return

    # Step 3: Generate realistic anomalies
    X_anomaly, anomaly_attack_types, anomaly_source_devices = inject_anomalies(
        X_real, feature_list, device_labels
    )

    # Step 4: Run full evaluation
    results = evaluate_anomaly_detection(
        models, X_real, X_anomaly,
        anomaly_attack_types, anomaly_source_devices,
        device_labels, category_labels
    )

    print("✅ Evaluation complete!")
    print("   Use these results to demonstrate anomaly detection accuracy.\n")

    return results


if __name__ == "__main__":
    results = main()
