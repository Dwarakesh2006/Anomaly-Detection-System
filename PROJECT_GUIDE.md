# IoT Device Identification and Anomaly Detection System — Complete Guide

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Dataset](#3-dataset)
4. [How to Run](#4-how-to-run)
5. [What Each Script Does](#5-what-each-script-does)
6. [Results and Accuracy](#6-results-and-accuracy)
7. [How Verification Works](#7-how-verification-works)
8. [Understanding the Plots](#8-understanding-the-plots)
9. [Limitations and Future Work](#9-limitations-and-future-work)

---

## 1. Project Overview

This project builds a **3-stage Machine Learning pipeline** that:
1. **Identifies what type of IoT device** is sending network traffic (camera, audio speaker, smart plug, etc.)
2. **Identifies the exact device** (NestCam, EchoDot, AmazonPlug, etc.)
3. **Detects if the traffic is normal or anomalous** (possible cyberattack)

The system processes network traffic features like packet size, protocol type, DNS count, inter-arrival time, etc. and classifies them through three sequential stages.

### Problem Statement
IoT devices are vulnerable to cyberattacks (DDoS, Port Scanning, Data Exfiltration, etc.). This system aims to automatically detect anomalous network behavior by first understanding what device is communicating and then checking if its traffic pattern is normal for that device type.

---

## 2. System Architecture

```
                    ┌─────────────────────────────┐
                    │     Raw Network Traffic      │
                    │    (18 extracted features)    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 1: Category          │
                    │   Classification             │
                    │   (Random Forest Classifier) │
                    │                              │
                    │   Output: camera / audio /   │
                    │   home_automation             │
                    │   Accuracy: 99%              │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 2: Device            │
                    │   Identification             │
                    │   (Random Forest Classifier) │
                    │                              │
                    │   Output: nestcam, echodot,  │
                    │   amazonplug, etc. (28 types)│
                    │   Accuracy: 99%              │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 3: Anomaly           │
                    │   Detection                  │
                    │   (Per-Category Isolation     │
                    │    Forest — Unsupervised)     │
                    │                              │
                    │   Output: Genuine / Anomaly  │
                    │   3 separate models (one per │
                    │   category)                  │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │        Final Output          │
                    │  "camera → nestcam → Genuine"│
                    └─────────────────────────────┘
```

### Why 3 Stages?
- **Stage 1** groups devices into broad categories because camera traffic looks very different from smart plug traffic
- **Stage 2** pinpoints the exact device within a category
- **Stage 3** uses a **separate anomaly model per category** so each model only learns what "normal" means for its own device type (a camera model doesn't get confused by smart plug patterns)

### Algorithms Used
| Stage | Algorithm | Type | Why This Algorithm |
|-------|-----------|------|-------------------|
| Stage 1 | Random Forest | Supervised | High accuracy with tabular data, handles multi-class well |
| Stage 2 | Random Forest | Supervised | Same strengths, scales to 28 device classes |
| Stage 3 | Isolation Forest | Unsupervised | No attack labels in dataset, learns "normal" and flags outliers |

### Why Isolation Forest is Unsupervised
The CICIoT2022 dataset contains **only normal traffic** — there are no labeled attack samples. Therefore, Stage 3 cannot use a supervised classifier. Instead, Isolation Forest learns the "normal" pattern and flags anything that deviates significantly as an anomaly.

---

## 3. Dataset

### CICIoT2022
- **Source**: Canadian Institute for Cybersecurity
- **Content**: Network traffic captured from 28 real IoT devices over multiple days
- **Format**: CSV files organized by device name
- **Traffic Type**: All normal/genuine (no attack traffic included)

### 28 Devices Across 3 Categories

| Category | Devices (Count) |
|----------|----------------|
| **Camera** (11) | amcrest, arlobasecam, arloqcam, boruncam, dlinkcam, heimvisioncam, homeeyecam, luohecam, nestcam, netatmocam, simcam |
| **Audio** (6) | echodot, echospot, echostudio, nestmini, sonos, sonosone |
| **Home Automation** (12) | amazonplug, atomicoffeemaker, eufyhomebase, globelamp, heimvisionlamp, philipshue, roomba, smartboard, teckin1, teckin2, yutron1, yutron2 |

### 18 Features Extracted

**Base Features (15):**
| Feature | Description |
|---------|------------|
| L4_tcp | TCP protocol flag |
| L4_udp | UDP protocol flag |
| L7_http | HTTP protocol flag |
| L7_https | HTTPS protocol flag |
| pck_size | Average packet size |
| total_length | Total bytes transferred |
| cnt | Connection/flow count |
| DNS_count | Number of DNS queries |
| NTP_count | Number of NTP requests |
| ARP_count | Number of ARP requests |
| L3_ip_dst_count | Unique destination IPs |
| inter_arrival_time | Time between packets |
| sum_et | Sum of elapsed time |
| average_et | Average elapsed time |
| var | Variance of packet features |

**Engineered Features (3):**
| Feature | Formula | Purpose |
|---------|---------|---------|
| Traffic_Intensity | total_length / inter_arrival_time | Measures data throughput rate |
| Protocol_Score | L4_tcp + L4_udp + L7_http + L7_https | Protocol diversity indicator |
| Network_Interaction | DNS_count + NTP_count + ARP_count | Network service usage level |

---

## 4. How to Run

### Prerequisites
```
Python 3.8+
```

### Step-by-Step

#### Step 1: Set Up Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac
```

#### Step 2: Install Dependencies
```bash
pip install scikit-learn pandas numpy matplotlib
```

#### Step 3: Train the Models (~25 minutes)
```bash
python iot_ml_system.py
```
This trains all 3 stages and saves models to `models/` folder.

#### Step 4: Verify Accuracy (get metrics)
```bash
python evaluate_anomaly.py
```
This outputs Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, per-device and per-attack breakdown.

#### Step 5: Generate Verification Plots
```bash
python visualize_results.py
```
This creates 6 PNG charts in the `plots/` folder.

#### Step 6: Run Predictions on New Data
```bash
python inference.py
```

#### Step 7: Explain Anomaly Scores
```bash
python explain_scores.py
```

---

## 5. What Each Script Does

### `iot_ml_system.py` — Main Training Pipeline
- Extracts the CICIoT2022 dataset from `CSV files.tar.gz`
- Loads CSV files from all 28 device directories
- Cleans data (handles NaN, infinity values, strips column names)
- Engineers 3 additional features
- Splits data: 60% train, 20% validation, 20% test
- Trains Stage 1 (category classifier) using GridSearchCV with 3-fold cross-validation
- Trains Stage 2 (device identifier) using GridSearchCV with 3-fold cross-validation
- Trains Stage 3 (per-category Isolation Forest) — 3 separate models
- Evaluates all stages on held-out test set
- Saves all models to `models/` directory

### `evaluate_anomaly.py` — Accuracy Verification
- Loads 50 real samples per device from CICIoT2022 (1,450 total normal samples)
- Generates 725 anomaly samples by injecting 5 attack patterns into real data
- Runs the trained model on all 2,175 samples
- Computes: Accuracy, Precision, Recall, F1, ROC-AUC
- Shows Confusion Matrix with TP, TN, FP, FN
- Shows per-device false positive rates
- Shows per-attack detection rates

### `visualize_results.py` — Plot Generation
Generates 6 verification plots saved to `plots/` folder:
1. `scatter_pca.png` — PCA scatter plot: ground truth vs model predictions
2. `score_distribution.png` — Histogram of anomaly scores (normal vs anomaly)
3. `confusion_matrix.png` — Confusion matrix heatmap
4. `roc_curve.png` — ROC curve with AUC score
5. `attack_detection_rates.png` — Bar chart of detection rate per attack type
6. `scatter_per_category.png` — Per-category scatter plots (audio, camera, home_automation)

### `inference.py` — Prediction Module
- Loads trained models
- Takes new network traffic features as input
- Runs through all 3 stages
- Outputs: category, device name, anomaly status

### `explain_scores.py` — Anomaly Explanation
- Takes a sample flagged as anomaly
- Performs Z-score feature deviation analysis
- Explains WHICH features caused the anomaly flag (e.g., "DNS_count is 50x higher than normal")

---

## 6. Results and Accuracy

### Stage 1: Category Classification
| Metric | Value |
|--------|-------|
| Accuracy | 99.0% |
| Precision | 99.0% |
| Recall | 99.0% |
| F1 Score | 99.0% |

### Stage 2: Device Identification
| Metric | Value |
|--------|-------|
| Accuracy | 99.0% |
| Precision | 98.0% (macro avg) |
| Recall | 97.0% (macro avg) |
| F1 Score | 97.0% (macro avg) |

### Stage 3: Anomaly Detection (Per-Category Isolation Forest)
| Metric | Value | Interpretation |
|--------|-------|---------------|
| Accuracy | 67.8% | Overall correctness |
| Precision | 54.5% | When it flags anomaly, 54.5% are real anomalies |
| Recall | 20.8% | Detects 20.8% of actual anomalies |
| F1 Score | 30.1% | Harmonic mean of precision and recall |
| ROC-AUC | 69.4% | Better than random (50%) |
| False Positive Rate | 8.7% | Only 8.7% normal traffic wrongly flagged |
| Specificity | 91.3% | 91.3% of normal traffic correctly identified |

### Confusion Matrix
```
                    Predicted Normal    Predicted Anomaly
Actual Normal           1324 (TN)           126 (FP)
Actual Anomaly           574 (FN)           151 (TP)
```

### Per-Attack Detection Rates
| Attack Type | Detected | Rate |
|-------------|----------|------|
| ARP Spoofing | 28/145 | 19.3% |
| DDoS Flood | 28/145 | 19.3% |
| DNS Tunneling | 39/145 | 26.9% |
| Data Exfiltration | 35/145 | 24.1% |
| Port Scan | 21/145 | 14.5% |

### Per-Device Normal Identification (Top Performers)
| Device | Correct | Rate |
|--------|---------|------|
| amcrest | 50/50 | 100% |
| echodot | 50/50 | 100% |
| echostudio | 50/50 | 100% |
| simcam | 50/50 | 100% |
| teckin1 | 50/50 | 100% |
| teckin2 | 50/50 | 100% |
| yutron1 | 50/50 | 100% |
| yutron2 | 50/50 | 100% |

---

## 7. How Verification Works

### The Challenge
The CICIoT2022 dataset has **no labeled attack data**. All traffic is normal. So how do we measure accuracy?

### Our Verification Approach: Real Data + Injected Anomalies

```
Step 1: Load REAL normal data from CICIoT2022
        → 50 samples per device, 29 devices = 1,450 samples
        → Ground truth label: NORMAL (we know this is genuine traffic)

Step 2: Create FAKE anomalies by modifying copies of real data
        → Inject 5 realistic attack patterns into real samples
        → 145 samples per attack type = 725 anomaly samples
        → Ground truth label: ANOMALY (we injected the attack ourselves)

Step 3: Feed all 2,175 samples to the trained model
        → Model predicts: Normal or Anomaly

Step 4: Compare predictions vs ground truth
        → Calculate Accuracy, Precision, Recall, F1, ROC-AUC
```

### 5 Injected Attack Types

| Attack | What It Simulates | Features Modified |
|--------|------------------|-------------------|
| **DDoS Flood** | Massive traffic volume overwhelming the device | cnt ×50-200, total_length ×50-150, inter_arrival_time → near zero |
| **Port Scan** | Scanning many ports/IPs to find vulnerabilities | L3_ip_dst_count ×20-100, cnt ×10-50, pck_size ×0.1-0.3 |
| **Data Exfiltration** | Stealing data via large encrypted uploads | total_length ×100-500, L7_https ×10-50, cnt ×0.1-0.5 |
| **DNS Tunneling** | Hiding data inside DNS queries | DNS_count ×50-200, L4_udp ×10-50, Network_Interaction ×30-100 |
| **ARP Spoofing** | Network poisoning via fake ARP packets | ARP_count ×50-300, Network_Interaction ×20-100 |

### Why This Verification Is Valid
1. **Normal samples are REAL** — not synthetic, taken directly from CICIoT2022
2. **Anomaly patterns are realistic** — based on how real attacks modify network features
3. **Ground truth is known** — we created the labels, so we can definitively check correctness
4. **Metrics are standard** — Accuracy, Precision, Recall, F1, ROC-AUC are industry-standard ML metrics

---

## 8. Understanding the Plots

### Plot 1: `scatter_pca.png` — PCA Scatter Plot
- **What it shows**: All 2,175 samples projected onto 2 dimensions using PCA
- **Left panel**: Ground truth — blue dots = real normal data, red dots = injected anomalies
- **Right panel**: Model predictions — green = correctly identified normal, orange = false positives, red = detected anomalies, purple = missed anomalies
- **How to read**: If the model works perfectly, green and red dots should dominate (no orange or purple)

### Plot 2: `score_distribution.png` — Anomaly Score Distribution
- **What it shows**: Histogram of the anomaly scores the model assigns
- **Blue bars**: Scores for normal data (should be positive/high)
- **Red bars**: Scores for anomaly data (should be negative/low)
- **Black dashed line**: Decision threshold at score = 0
- **How to read**: Better separation between blue and red = better model. If they overlap heavily, the model can't distinguish normal from anomaly

### Plot 3: `confusion_matrix.png` — Confusion Matrix
- **What it shows**: 2×2 grid of True Negatives, False Positives, False Negatives, True Positives
- **How to read**: Top-left (TN) and bottom-right (TP) should be large. Top-right (FP) and bottom-left (FN) should be small

### Plot 4: `roc_curve.png` — ROC Curve
- **What it shows**: Trade-off between True Positive Rate and False Positive Rate
- **Blue curve**: Our model's performance
- **Gray dashed line**: Random guessing (AUC = 0.5)
- **How to read**: The more the blue curve hugs the top-left corner, the better. AUC > 0.9 = excellent, 0.7-0.9 = good, 0.5-0.7 = poor

### Plot 5: `attack_detection_rates.png` — Per-Attack Detection
- **What it shows**: Bar chart showing what percentage of each attack type was detected
- **Green bars**: >80% detection. **Orange**: 50-80%. **Red**: <50%
- **How to read**: All bars should ideally be near 100%

### Plot 6: `scatter_per_category.png` — Per-Category Analysis
- **What it shows**: Separate scatter plot for audio, camera, and home_automation
- **FPR**: False Positive Rate (lower is better)
- **TPR**: True Positive Rate / recall (higher is better)
- **How to read**: Compare how the model performs differently across device categories

---

## 9. Limitations and Future Work

### Current Limitations
1. **Low anomaly recall (20.8%)**: Isolation Forest is unsupervised — it doesn't know what attacks look like, only what's "unusual." Many injected attacks don't deviate enough from normal patterns to trigger detection
2. **No real attack data**: CICIoT2022 only has normal traffic. Our anomalies are synthetically injected, which may not perfectly represent real-world attacks
3. **Score overlap**: Normal and anomaly scores overlap significantly (score gap = 0.0415), making clean separation difficult

### Potential Improvements
1. **KNN-based anomaly detection**: Use K-Nearest Neighbors distance as the anomaly score — points far from their neighbors are anomalous. Try K = 3, 5, 7, 9, 11 (odd values for binary decision)
2. **Autoencoder**: Train a neural network to reconstruct normal traffic. High reconstruction error = anomaly. Better at learning complex patterns
3. **Per-device models**: Instead of 3 category-level models, train 28 device-specific models for even finer-grained detection
4. **Use labeled attack datasets**: Combine CICIoT2022 with datasets that have labeled attacks (e.g., CICIDS2017, NSL-KDD) for supervised training

---

## Project File Structure

```
minorproject/
├── iot_ml_system.py        # Main training pipeline (3-stage ML system)
├── evaluate_anomaly.py     # Accuracy verification with metrics
├── visualize_results.py    # Generates 6 verification plots
├── inference.py            # Make predictions on new data
├── explain_scores.py       # Explain why a sample was flagged
├── README.md               # Basic project readme
├── PROJECT_GUIDE.md        # This detailed guide
├── DOCUMENTATION.md        # Technical documentation
├── requirements.txt        # Python dependencies
├── data/                   # CICIoT2022 CSV files (28 device folders)
│   └── CSV files/
│       └── 28 devices/
│           ├── amcrest/
│           ├── echodot/
│           ├── nestcam/
│           └── ... (28 folders)
├── models/                 # Trained model files
│   ├── stage1_model.pkl    # Category classifier
│   ├── stage2_model.pkl    # Device identifier
│   ├── stage3_models.pkl   # Per-category anomaly detectors (dict)
│   ├── scaler.pkl          # Feature scaler
│   ├── category_encoder.pkl
│   ├── device_encoder.pkl
│   └── feature_list.pkl
└── plots/                  # Generated verification plots
    ├── scatter_pca.png
    ├── score_distribution.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── attack_detection_rates.png
    └── scatter_per_category.png
```

---

## Quick Reference: Commands

| What | Command |
|------|---------|
| Activate virtual environment | `venv\Scripts\activate` |
| Train models | `python iot_ml_system.py` |
| Verify accuracy (metrics) | `python evaluate_anomaly.py` |
| Generate plots | `python visualize_results.py` |
| Run predictions | `python inference.py` |
| Explain anomaly scores | `python explain_scores.py` |
