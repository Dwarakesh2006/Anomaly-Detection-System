# IoT Anomaly Detection — Beginner's Presentation Guide
### Read this before the presentation. No prior knowledge needed.

---

## PART 1: WHAT IS THIS PROJECT ABOUT?

### The Problem (Why we built this)
- IoT devices (smart cameras, smart speakers, smart plugs) are everywhere in homes
- These devices connect to the internet and send/receive data (network traffic)
- Hackers can attack these devices — sending fake traffic, stealing data, flooding the network
- **Problem**: How do we automatically detect if an IoT device is being attacked just by looking at its network traffic?

### Our Solution
We built a **Machine Learning system** that:
1. Looks at network traffic data
2. Figures out WHICH device is talking (camera? speaker? plug?)
3. Checks if the traffic looks NORMAL or SUSPICIOUS (anomaly)

### One-Line Summary
> "We built an ML system that identifies IoT devices from their network traffic and detects anomalous behavior that could indicate a cyberattack."

---

## PART 2: THE DATASET

### What dataset did we use?
- **CICIoT2022** — created by the Canadian Institute for Cybersecurity
- Contains real network traffic captured from **28 IoT devices** in a smart home setup
- All traffic in the dataset is **normal** (no attacks included)

### What are the 28 devices?
They fall into 3 categories:

| Category | Example Devices | Count |
|----------|----------------|-------|
| **Camera** | NestCam, Amcrest, ArloCam, DlinkCam, SimCam | 11 devices |
| **Audio** | Echo Dot, Echo Spot, Nest Mini, Sonos | 6 devices |
| **Home Automation** | Amazon Plug, Roomba, Philips Hue, Smart Board | 11 devices |

### What data does each sample contain?
Each sample is one "snapshot" of network traffic with **18 numbers** (features):

| Feature | What it means (simple) |
|---------|----------------------|
| L4_tcp | Was TCP protocol used? (1 = yes, 0 = no) |
| L4_udp | Was UDP protocol used? |
| L7_http | Was HTTP used? |
| L7_https | Was HTTPS (secure) used? |
| pck_size | How big were the packets? |
| total_length | Total bytes of data transferred |
| cnt | How many connections/flows? |
| DNS_count | How many DNS lookups? (DNS = converts website names to IP addresses) |
| NTP_count | How many time-sync requests? |
| ARP_count | How many address resolution requests? |
| L3_ip_dst_count | How many different destinations was data sent to? |
| inter_arrival_time | Time gap between consecutive packets |
| sum_et | Total elapsed time |
| average_et | Average elapsed time |
| var | How much the traffic varies |
| Traffic_Intensity | total_length ÷ inter_arrival_time (how fast data flows) |
| Protocol_Score | Sum of all protocol flags |
| Network_Interaction | DNS + NTP + ARP counts combined |

**Last 3 are "engineered features"** — we created them by combining other features to give the model more useful information.

---

## PART 3: HOW THE SYSTEM WORKS (3 Stages)

Think of it like a security checkpoint with 3 guards:

```
Network Traffic comes in
        │
        ▼
   ┌─────────┐
   │ GUARD 1  │  "What TYPE of device is this?"
   │ Stage 1  │   Answer: Camera / Audio / Home Automation
   └────┬─────┘
        │
        ▼
   ┌─────────┐
   │ GUARD 2  │  "Which EXACT device is this?"
   │ Stage 2  │   Answer: NestCam / EchoDot / AmazonPlug / etc.
   └────┬─────┘
        │
        ▼
   ┌─────────┐
   │ GUARD 3  │  "Is this traffic NORMAL or SUSPICIOUS?"
   │ Stage 3  │   Answer: Genuine ✅ / Anomaly 🔴
   └─────────┘
```

### Stage 1: Category Classification
- **Algorithm**: Random Forest (supervised ML)
- **Input**: 18 traffic features
- **Output**: camera, audio, or home_automation
- **Accuracy**: 99%
- **How it works**: Trained on labeled data — it saw thousands of examples like "these features = camera" and learned the patterns

### Stage 2: Device Identification
- **Algorithm**: Random Forest (supervised ML)
- **Input**: Same 18 features
- **Output**: Exact device name (one of 28 devices)
- **Accuracy**: 99%
- **How it works**: Same as Stage 1 but more specific — identifies the exact device

### Stage 3: Anomaly Detection
- **Algorithm**: Isolation Forest (unsupervised ML)
- **Input**: Same 18 features
- **Output**: Genuine or Anomaly
- **Approach**: Per-category models (3 separate models — one for cameras, one for audio, one for home automation)
- **Why per-category?**: A camera's normal traffic looks completely different from a smart plug's traffic. One model for all would get confused.

### What is "Supervised" vs "Unsupervised"?

| | Supervised | Unsupervised |
|---|-----------|-------------|
| **Has labels?** | Yes — each sample has a correct answer | No — no correct answers given |
| **Example** | "This traffic = NestCam" | "Is this normal? I don't know, figure it out" |
| **Our stages** | Stage 1 & 2 (labels = device names) | Stage 3 (no attack labels exist) |

---

## PART 4: WHAT IS RANDOM FOREST?

### Simple Explanation
Imagine you ask 200 people to guess what device sent the traffic. Each person looks at different features and makes a guess. The final answer is whatever the **majority voted for**.

### Technical Explanation
- It creates 200 "decision trees" (each tree asks yes/no questions about the features)
- Each tree gives a prediction
- The final answer = majority vote of all 200 trees
- Why it works well: Individual trees might make mistakes, but the average of 200 trees is very accurate

### Example Decision Tree Logic
```
Is pck_size > 500?
├── YES → Is L7_https == 1?
│         ├── YES → This is a CAMERA (cameras send large encrypted video)
│         └── NO  → Check more features...
└── NO  → Is DNS_count > 10?
          ├── YES → This is a AUDIO device (speakers do many DNS lookups)
          └── NO  → This is HOME AUTOMATION (small, simple traffic)
```

---

## PART 5: WHAT IS ISOLATION FOREST?

### Simple Explanation
If you try to separate one person from a crowd by drawing random lines, a person standing **far away from everyone** gets separated quickly (few lines needed). A person in the **middle of the crowd** takes many lines to separate.

- **Quickly isolated** = They're different = **ANOMALY**
- **Hard to isolate** = They're normal = **GENUINE**

### How It Works in Our System
1. Train on normal traffic data (learns what "normal" looks like)
2. For new traffic, check: "How easily can I isolate this data point?"
3. Easy to isolate → probably an attack → flag as ANOMALY
4. Hard to isolate → looks like normal traffic → mark as GENUINE

### Why Unsupervised?
The CICIoT2022 dataset has **NO attack data**. We don't have examples of "this is what a DDoS attack looks like." So we can't train a supervised model. Instead, Isolation Forest just learns "normal" and flags anything unusual.

---

## PART 6: HOW WE VERIFY ACCURACY

### The Challenge
All our data is normal. So how do we test if the anomaly detector actually works?

### Our Solution: Real Data + Injected Attacks

```
Step 1: Take 1,450 REAL normal samples from the dataset
        → We KNOW these are normal (ground truth)

Step 2: Create 725 FAKE attack samples by modifying real data
        → We multiply certain features by extreme values
        → We KNOW these are anomalies (we created them)

Step 3: Feed all 2,175 samples to the model

Step 4: Check: Did the model correctly identify normal as normal
        and anomaly as anomaly?
```

### 5 Attack Types We Simulate

| Attack | What a hacker does | How we simulate it |
|--------|-------------------|-------------------|
| **DDoS Flood** | Floods the device with massive traffic | Multiply packet count by 50-200x |
| **Port Scan** | Scans many ports to find vulnerabilities | Multiply destination IPs by 20-100x |
| **Data Exfiltration** | Steals data by uploading large files | Multiply total_length by 100-500x |
| **DNS Tunneling** | Hides stolen data inside DNS queries | Multiply DNS_count by 50-200x |
| **ARP Spoofing** | Poisons the network with fake addresses | Multiply ARP_count by 50-300x |

---

## PART 7: RESULTS

### Stage 1 & 2 Results (EXCELLENT)
| Metric | Stage 1 (Category) | Stage 2 (Device) |
|--------|-------------------|-----------------|
| Accuracy | 99% | 99% |
| Precision | 99% | 98% |
| Recall | 99% | 97% |

### Stage 3 Results (Anomaly Detection)
| Metric | Value | Meaning |
|--------|-------|---------|
| Accuracy | 67.8% | Overall correctness |
| Precision | 54.5% | When it says "anomaly," 54.5% of the time it's correct |
| Recall | 20.8% | Out of all real anomalies, it catches only 20.8% |
| Specificity | 91.3% | Out of all normal traffic, 91.3% correctly identified |
| ROC-AUC | 69.4% | Overall discrimination ability (50% = random, 100% = perfect) |
| FPR | 8.7% | False alarm rate — only 8.7% normal traffic wrongly flagged |

### What Do These Metrics Mean?

**Accuracy** = (correct predictions) / (total predictions)

**Precision** = Out of everything the model flagged as anomaly, how many were actually anomalies?
```
Precision = TP / (TP + FP) = 151 / (151 + 126) = 54.5%
```

**Recall** = Out of all actual anomalies, how many did the model catch?
```
Recall = TP / (TP + FN) = 151 / (151 + 574) = 20.8%
```

**F1 Score** = Balance between Precision and Recall (harmonic mean)

**Specificity** = Out of all normal samples, how many were correctly marked as normal?
```
Specificity = TN / (TN + FP) = 1324 / (1324 + 126) = 91.3%
```

**ROC-AUC** = How well can the model separate normal from anomaly overall? 
- 0.5 = random guessing (coin flip)
- 1.0 = perfect separation
- 0.694 = better than random, but not great

### Confusion Matrix (Memorize This!)
```
                     Model says Normal    Model says Anomaly
Actually Normal         1324 (TN)            126 (FP)
Actually Anomaly         574 (FN)            151 (TP)
```
- **TN (True Negative)**: Normal traffic correctly identified as normal ✅
- **TP (True Positive)**: Attack correctly caught ✅
- **FP (False Positive)**: Normal traffic wrongly flagged as attack ❌ (false alarm)
- **FN (False Negative)**: Attack missed, thought it was normal ❌ (dangerous!)

---

## PART 8: VERIFICATION PLOTS (What's in the `plots/` folder)

### 1. scatter_pca.png — Scatter Plot
- Shows all 2,175 samples as dots on a 2D plane
- Blue dots = normal, Red dots = anomaly
- If the model works well, blue and red should be clearly separated

### 2. confusion_matrix.png — Confusion Matrix
- Visual version of the TP/TN/FP/FN table
- Darker blue = more samples in that cell

### 3. roc_curve.png — ROC Curve
- Blue curve = our model. Gray line = random guessing
- The more the blue curve pushes toward the top-left corner, the better
- AUC number tells you how good it is (0.694)

### 4. score_distribution.png — Score Histogram
- Blue bars = scores for normal data
- Red bars = scores for anomaly data
- If they overlap heavily, the model can't tell them apart (which is our problem)

### 5. attack_detection_rates.png — Attack Detection
- Bar chart showing what % of each attack type was detected
- All bars are red (below 30%) — the model misses most attacks

### 6. scatter_per_category.png — Per Category
- Three separate scatter plots for camera, audio, and home automation
- Shows how the model performs differently for each device type

---

## PART 9: HOW TO RUN THE PROJECT (Commands)

```bash
# Step 1: Open terminal in the project folder
cd c:\Users\HP\OneDrive\Documents\minorproject

# Step 2: Activate virtual environment
venv\Scripts\activate

# Step 3: Train all models (takes ~25 minutes)
python iot_ml_system.py

# Step 4: Check accuracy with metrics
python evaluate_anomaly.py

# Step 5: Generate visual plots
python visualize_results.py
# → Plots saved in plots/ folder

# Step 6: Run predictions on new data
python inference.py

# Step 7: Explain why something was flagged
python explain_scores.py
```

---

## PART 10: PROJECT FILES (What each file does)

| File | Purpose | One-line description |
|------|---------|---------------------|
| `iot_ml_system.py` | Training | Trains all 3 stages and saves models |
| `evaluate_anomaly.py` | Verification | Tests accuracy with real data + fake attacks |
| `visualize_results.py` | Plots | Creates 6 charts for visual verification |
| `inference.py` | Prediction | Predicts category, device, anomaly for new data |
| `explain_scores.py` | Explanation | Explains why a sample was flagged as anomaly |
| `models/` | Saved models | Pickle files with trained ML models |
| `data/` | Dataset | CICIoT2022 CSV files for 28 devices |
| `plots/` | Charts | Generated verification plots (PNG images) |

---

## PART 11: POSSIBLE QUESTIONS & ANSWERS

### Q: "What dataset did you use?"
**A:** CICIoT2022 from the Canadian Institute for Cybersecurity. It contains real network traffic from 28 IoT devices across 3 categories — cameras, audio devices, and home automation devices.

### Q: "Why 3 stages? Why not just one model?"
**A:** Because different device types have very different traffic patterns. A camera sends large video packets while a smart plug sends tiny control signals. Separating into stages lets each model specialize — Stage 1 identifies the category, Stage 2 the exact device, and Stage 3 checks for anomalies using a model trained specifically for that category.

### Q: "Why is anomaly detection accuracy only 67%?"
**A:** Two reasons: (1) Isolation Forest is unsupervised — it never sees real attack data, so it doesn't know exactly what to look for. (2) Our per-category models learned normal patterns very tightly, so even perturbed attack data still falls within the "acceptable" range. The normal identification is actually 91.3% accurate — it's the attack detection (20.8% recall) that brings the overall number down.

### Q: "Why not use supervised learning for anomaly detection?"
**A:** Because the CICIoT2022 dataset contains only normal traffic — there are no labeled attack samples. Without examples of attacks, we can't train a supervised classifier. That's why we use Isolation Forest, which only needs normal data to learn from.

### Q: "How did you create test cases for anomalies?"
**A:** We took real normal data and injected 5 realistic attack patterns by modifying specific features. For example, for a DDoS attack, we multiplied the packet count by 50-200x and set inter-arrival time to near zero. Since we created these perturbations ourselves, we know the ground truth label for each sample.

### Q: "What is the Isolation Forest algorithm?"
**A:** It works by randomly partitioning data using tree structures. Points that are easy to isolate (separated with fewer splits) are considered anomalies. Points deep in the crowd (needing many splits) are normal. Think of it like: if someone is standing far from a crowd, one fence can separate them. If they're in the middle, you need many fences.

### Q: "What are the engineered features?"
**A:** We created 3 new features from existing ones: (1) Traffic_Intensity = total_length / inter_arrival_time — measures data throughput rate. (2) Protocol_Score = sum of all protocol flags — measures protocol diversity. (3) Network_Interaction = DNS + NTP + ARP counts — measures network service usage.

### Q: "How can accuracy be improved?"
**A:** Three approaches: (1) Use KNN distance-based anomaly detection instead of Isolation Forest — measures how far a point is from its nearest neighbors. (2) Use an Autoencoder neural network — learns to reconstruct normal traffic and flags high reconstruction error as anomaly. (3) Train per-device models instead of per-category for finer detection.

### Q: "What is GridSearchCV?"
**A:** It's a method to find the best hyperparameters for the model. It tries all combinations of settings (like number of trees: 100 vs 400, max depth: 10 vs 20) and uses cross-validation to pick the combination that gives the best accuracy.

### Q: "What is cross-validation?"
**A:** Instead of testing on one split of data, we divide the data into 3 parts (folds). We train on 2 parts and test on 1 part, then rotate. This gives a more reliable accuracy estimate because every data point gets tested once.

### Q: "Why per-category models for Stage 3?"
**A:** A single global Isolation Forest trained on all devices performed terribly (48% accuracy, 66% false positive rate) because camera traffic looks nothing like smart plug traffic. When trained together, the model gets confused and flags normal camera traffic as anomalous. Per-category models solve this — each model only sees its own category's traffic.

### Q: "What is ROC-AUC?"
**A:** ROC curve plots True Positive Rate vs False Positive Rate at different thresholds. AUC (Area Under Curve) summarizes this into a single number. 0.5 = random guessing, 1.0 = perfect. Our 0.694 means the model is better than random but has significant room for improvement.

---

## PART 12: KEY TERMS CHEAT SHEET

| Term | Simple Meaning |
|------|---------------|
| IoT | Internet of Things — smart devices connected to internet |
| Anomaly | Unusual/suspicious behavior that might be an attack |
| Feature | A measurable property of the traffic (like packet size) |
| Supervised Learning | ML with labeled training data (correct answers provided) |
| Unsupervised Learning | ML without labels (model finds patterns on its own) |
| Random Forest | 200 decision trees voting together |
| Isolation Forest | Detects anomalies by how easily a point can be separated |
| Precision | Of all predicted anomalies, how many are real? |
| Recall | Of all real anomalies, how many did we catch? |
| F1 Score | Balance of precision and recall |
| ROC-AUC | Overall model quality score (0.5 to 1.0) |
| Confusion Matrix | Table showing TP, TN, FP, FN |
| True Positive (TP) | Attack correctly detected |
| True Negative (TN) | Normal correctly identified |
| False Positive (FP) | Normal wrongly flagged as attack (false alarm) |
| False Negative (FN) | Attack missed (the dangerous one!) |
| GridSearchCV | Automatically finds best model settings |
| Cross-validation | Test on different data splits for reliable results |
| PCA | Reduces many features to 2D for visualization |
| Feature Engineering | Creating new features from existing ones |
| Contamination | % of data Isolation Forest expects to be anomalous |
| Decision Function | Gives a score — positive = normal, negative = anomaly |
| Scaler | Normalizes all features to same range before training |
| Pickle (.pkl) | File format to save trained Python models to disk |
