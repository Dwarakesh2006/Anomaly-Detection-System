"""
Explain why Isolation Forest anomaly scores are negative.
Shows the scoring mechanics and which features contributed most.
"""

import numpy as np
import pickle
from pathlib import Path

MODEL_DIR = Path(r"c:\Users\HP\OneDrive\Documents\minorproject\models")

# Load models
with open(MODEL_DIR / "stage3_model.pkl", "rb") as f:
    iso_forest = pickle.load(f)
with open(MODEL_DIR / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open(MODEL_DIR / "feature_list.pkl", "rb") as f:
    feature_list = pickle.load(f)

# ====================================================================
# 1. HOW ISOLATION FOREST SCORING WORKS
# ====================================================================
print("=" * 70)
print("📖 HOW ISOLATION FOREST ANOMALY SCORES WORK")
print("=" * 70)
print("""
  The Isolation Forest score comes from the AVERAGE PATH LENGTH it takes
  to isolate a data point across all decision trees.

  Score Formula:
    score(x) = -(2^(-E(h(x)) / c(n)) - 0.5)  (simplified)

  Where:
    E(h(x)) = average path length to isolate point x across all trees
    c(n)    = average path length for unsuccessful search in a BST of n samples

  Interpretation:
    score > 0  →  Normal (long path = hard to isolate = blends with data)
    score ≈ 0  →  Borderline
    score < 0  →  Anomaly (short path = easy to isolate = unlike other data)

  Think of it like:
    • Normal points are BURIED DEEP in a crowd — takes many splits to find them
    • Anomalies STAND OUT — can be isolated in just a few splits
""")

# ====================================================================
# 2. MODEL CONFIGURATION
# ====================================================================
print("=" * 70)
print("⚙️  YOUR TRAINED MODEL CONFIGURATION")
print("=" * 70)
print(f"  Number of trees (n_estimators):  {iso_forest.n_estimators}")
print(f"  Contamination level:             {iso_forest.contamination}")
print(f"  Max samples per tree:            {iso_forest.max_samples}")
print(f"  Offset (decision threshold):     {iso_forest.offset_:.4f}")
print(f"  Number of features:              {len(feature_list)}")
print(f"  Features: {feature_list}")

# ====================================================================
# 3. THE THREE TEST CASES — DETAILED BREAKDOWN
# ====================================================================

test_cases = [
    {
        'name': 'Camera-like traffic (high bandwidth)',
        'features': {
            'L4_tcp': 100, 'L4_udp': 10, 'L7_http': 5, 'L7_https': 80,
            'pck_size': 1400, 'total_length': 140000, 'cnt': 100,
            'ethernet_frame_size': 1500, 'DNS_count': 5, 'NTP_count': 2,
            'ARP_count': 3, 'L3_ip_dst_count': 2, 'inter_arrival_time': 0.01,
            'sum_et': 1.0, 'average_et': 0.01, 'var': 0.001
        }
    },
    {
        'name': 'Audio device-like traffic (intermittent)',
        'features': {
            'L4_tcp': 50, 'L4_udp': 30, 'L7_http': 10, 'L7_https': 40,
            'pck_size': 500, 'total_length': 25000, 'cnt': 50,
            'ethernet_frame_size': 600, 'DNS_count': 10, 'NTP_count': 5,
            'ARP_count': 8, 'L3_ip_dst_count': 5, 'inter_arrival_time': 0.1,
            'sum_et': 5.0, 'average_et': 0.1, 'var': 0.05
        }
    },
    {
        'name': 'Smart plug-like traffic (low bandwidth)',
        'features': {
            'L4_tcp': 20, 'L4_udp': 5, 'L7_http': 15, 'L7_https': 10,
            'pck_size': 200, 'total_length': 4000, 'cnt': 20,
            'ethernet_frame_size': 300, 'DNS_count': 2, 'NTP_count': 1,
            'ARP_count': 5, 'L3_ip_dst_count': 1, 'inter_arrival_time': 1.0,
            'sum_et': 20.0, 'average_et': 1.0, 'var': 0.5
        }
    },
]

print("\n" + "=" * 70)
print("🔬 DETAILED SCORE BREAKDOWN FOR EACH TEST CASE")
print("=" * 70)

# Get training data stats from scaler (mean and std of each feature)
train_means = scaler.mean_
train_stds = scaler.scale_

for test in test_cases:
    # Build feature vector
    raw_features = []
    for feat_name in feature_list:
        if feat_name in test['features']:
            raw_features.append(test['features'][feat_name])
        elif feat_name == 'Traffic_Intensity':
            raw_features.append(test['features']['total_length'] / (test['features']['inter_arrival_time'] + 1e-6))
        elif feat_name == 'Protocol_Score':
            raw_features.append(test['features']['L4_tcp'] + test['features']['L4_udp'] +
                               test['features']['L7_http'] + test['features']['L7_https'])
        elif feat_name == 'Network_Interaction':
            raw_features.append(test['features']['DNS_count'] + test['features']['NTP_count'] +
                               test['features']['ARP_count'])
        else:
            raw_features.append(0)

    raw_features = np.array(raw_features).reshape(1, -1)
    scaled_features = scaler.transform(raw_features)

    # Get score and path lengths
    anomaly_score = iso_forest.decision_function(scaled_features)[0]
    raw_score = iso_forest.score_samples(scaled_features)[0]
    prediction = iso_forest.predict(scaled_features)[0]

    # Get average path length from each tree
    path_lengths = []
    for tree in iso_forest.estimators_:
        leaves = tree.apply(scaled_features)
        node_indicator = tree.decision_path(scaled_features)
        path_len = node_indicator.sum(axis=1).item()
        path_lengths.append(path_len)

    avg_path_length = np.mean(path_lengths)

    print(f"\n{'─' * 70}")
    print(f"  📌 {test['name']}")
    print(f"{'─' * 70}")
    print(f"  Raw Anomaly Score (score_samples):    {raw_score:.4f}")
    print(f"  Decision Function (score - offset):   {anomaly_score:.4f}")
    print(f"  Offset (threshold):                   {iso_forest.offset_:.4f}")
    print(f"  Prediction:                           {'Normal' if prediction == 1 else 'ANOMALY'}")
    print(f"  Average Path Length across trees:      {avg_path_length:.2f}")
    print()
    print(f"  📐 score_samples = -(2^(-avg_path/c(n)))  (normalized)")
    print(f"     decision_function = score_samples - offset")
    print(f"     If decision_function < 0  →  ANOMALY")
    print()

    # Show how each feature deviates from training distribution
    print(f"  📊 Feature Deviation from Training Data (Z-scores):")
    print(f"     {'Feature':<25} {'Your Value':>12} {'Train Mean':>12} {'Train Std':>12} {'Z-Score':>10} {'Deviation':>12}")
    print(f"     {'─'*25} {'─'*12} {'─'*12} {'─'*12} {'─'*10} {'─'*12}")

    deviations = []
    for i, feat_name in enumerate(feature_list):
        raw_val = raw_features[0, i]
        mean = train_means[i]
        std = train_stds[i]
        z_score = (raw_val - mean) / std if std > 0 else 0
        deviations.append((feat_name, raw_val, mean, std, z_score))

    # Sort by absolute z-score (biggest deviations first)
    deviations.sort(key=lambda x: abs(x[4]), reverse=True)

    for feat_name, raw_val, mean, std, z_score in deviations:
        if abs(z_score) > 3:
            flag = "🔴 EXTREME"
        elif abs(z_score) > 2:
            flag = "🟠 HIGH"
        elif abs(z_score) > 1:
            flag = "🟡 MODERATE"
        else:
            flag = "🟢 NORMAL"
        print(f"     {feat_name:<25} {raw_val:>12.2f} {mean:>12.2f} {std:>12.2f} {z_score:>+10.2f} {flag:>12}")

    # Count extreme deviations
    extreme = sum(1 for _, _, _, _, z in deviations if abs(z) > 3)
    high = sum(1 for _, _, _, _, z in deviations if 2 < abs(z) <= 3)
    moderate = sum(1 for _, _, _, _, z in deviations if 1 < abs(z) <= 2)

    print(f"\n  ⚡ Deviation Summary: {extreme} extreme, {high} high, {moderate} moderate out of {len(feature_list)} features")
    print(f"     → Features with extreme/high deviations make this point EASY to isolate")
    print(f"     → Easy to isolate = short path in trees = negative anomaly score")


# ====================================================================
# 4. COMPARISON WITH TRAINING DATA SCORES
# ====================================================================
print("\n" + "=" * 70)
print("📈 WHERE YOUR SCORES FALL vs TRAINING DATA")
print("=" * 70)
print("""
  Your test case scores:
    Camera-like:     -0.1974
    Audio-like:      -0.2088
    Smart plug-like: -0.1860

  Score Interpretation Scale:
    ──────────────────────────────────────────────────────────────
    -0.5        -0.3       -0.1        0        +0.1       +0.3
     │           │          │          │          │          │
     ▼           ▼          ▼          ▼          ▼          ▼
    STRONG    MODERATE     MILD     THRESHOLD   NORMAL    VERY
    ANOMALY   ANOMALY    ANOMALY                         NORMAL
    ──────────────────────────────────────────────────────────────
                          ▲ ▲ ▲
                     Your 3 scores land here
                     (MILD to MODERATE anomaly)

  Your scores are in the -0.18 to -0.21 range:
    → They're anomalous, but NOT wildly so
    → The synthetic data partially resembles real traffic
    → But has enough unusual feature combinations to be flagged
""")

print("=" * 70)
print("✅ DONE — Explanation complete!")
print("=" * 70)
