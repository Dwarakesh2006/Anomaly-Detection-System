# IoT Anomaly Detection — Dashboard UI Implementation Guide

## Overview

This document provides a complete blueprint for building a web-based dashboard to visualize and interact with the IoT Anomaly Detection system. The dashboard will allow users to view results, run predictions, and explore metrics through a browser interface.

---

## Recommended Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Backend | **Flask** (Python) | Integrates directly with our ML models (pickle, sklearn) |
| Frontend | **HTML + CSS + JavaScript** | No extra build tools needed |
| Charts | **Chart.js** (via CDN) | Interactive charts, no installation |
| Styling | **Vanilla CSS** with dark theme | Modern, premium look |
| Server | Flask built-in dev server | Simple `python dashboard.py` to run |

### Why Flask?
- Our ML models are in Python (sklearn, pickle)
- Flask can load models and serve predictions via API
- No need for separate frontend framework
- Single command to run: `python dashboard.py`

### Install
```bash
pip install flask
```

---

## Dashboard Pages & Layout

### Page 1: Home / Overview Dashboard

```
┌─────────────────────────────────────────────────────────────┐
│  🌐 IoT Anomaly Detection System                    [Nav]  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Stage 1  │  │ Stage 2  │  │ Stage 3  │  │  Total   │   │
│  │ Category │  │ Device   │  │ Anomaly  │  │ Samples  │   │
│  │  99.0%   │  │  99.0%   │  │  67.8%   │  │ 349,565  │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│                                                             │
│  ┌─────────────────────┐  ┌─────────────────────────────┐  │
│  │  Confusion Matrix   │  │      ROC Curve              │  │
│  │  (interactive)      │  │      AUC = 0.694            │  │
│  └─────────────────────┘  └─────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Per-Device Detection Table                          │  │
│  │  Device    | Category | Normal% | FP Count | Status  │  │
│  │  amcrest   | camera   | 100%    | 0        | ✅      │  │
│  │  echodot   | audio    | 100%    | 0        | ✅      │  │
│  │  nestmini  | audio    | 16%     | 42       | 🔴      │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Page 2: Live Prediction

```
┌─────────────────────────────────────────────────────────────┐
│  🔍 Live Prediction                                  [Nav]  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Enter Network Traffic Features:                            │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ L4_tcp: [____]  L4_udp: [____]  pck_size: [____]    │  │
│  │ total_length: [____]  cnt: [____]  DNS_count: [____] │  │
│  │ inter_arrival_time: [____]  ...                      │  │
│  │                                                      │  │
│  │  [▶ Predict]   [📋 Load Sample]                      │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  Result:                                                    │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Category: camera                                    │  │
│  │  Device:   nestcam                                   │  │
│  │  Status:   ✅ Genuine  (score: +0.1234)              │  │
│  │                                                      │  │
│  │  Feature Deviation Analysis:                         │  │
│  │  • DNS_count:  normal range (no deviation)           │  │
│  │  • pck_size:   normal range (no deviation)           │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Page 3: Plots & Visualization

```
┌─────────────────────────────────────────────────────────────┐
│  📊 Visualization & Analysis                         [Nav]  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  [PCA Scatter] [Score Dist] [ROC Curve] [Per-Attack] [Cat]  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                                                      │  │
│  │        (Selected plot displayed here)                │  │
│  │        Full-size interactive chart                   │  │
│  │                                                      │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  Description:                                               │
│  This scatter plot shows all 2,175 test samples projected   │
│  onto 2 dimensions using PCA. Blue = normal, Red = anomaly  │
└─────────────────────────────────────────────────────────────┘
```

---

## Backend: Flask API Endpoints

### File: `dashboard.py`

```python
from flask import Flask, render_template, jsonify, request
import numpy as np
import pickle
from pathlib import Path

app = Flask(__name__)
MODEL_DIR = Path("models")

# Load models once at startup
def load_all_models():
    models = {}
    for pkl_file in MODEL_DIR.glob("*.pkl"):
        with open(pkl_file, 'rb') as f:
            models[pkl_file.stem] = pickle.load(f)
    return models

models = load_all_models()

# ─── Page Routes ───

@app.route('/')
def home():
    """Render the main dashboard page."""
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    """Render the live prediction page."""
    return render_template('predict.html')

@app.route('/plots')
def plots_page():
    """Render the visualization page."""
    return render_template('plots.html')

# ─── API Routes ───

@app.route('/api/metrics')
def get_metrics():
    """Return all evaluation metrics as JSON."""
    return jsonify({
        'stage1': {'accuracy': 0.99, 'precision': 0.99, 'recall': 0.99, 'f1': 0.99},
        'stage2': {'accuracy': 0.99, 'precision': 0.98, 'recall': 0.97, 'f1': 0.97},
        'stage3': {
            'accuracy': 0.678, 'precision': 0.545, 'recall': 0.208,
            'f1': 0.301, 'roc_auc': 0.694, 'fpr': 0.087, 'fnr': 0.792
        },
        'confusion_matrix': {'tn': 1324, 'fp': 126, 'fn': 574, 'tp': 151},
        'total_samples': 349565,
        'total_devices': 28,
        'total_categories': 3
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Run prediction on submitted features."""
    data = request.json
    feature_list = models['feature_list']

    # Build feature vector from input
    features = np.array([[float(data.get(f, 0)) for f in feature_list]])

    # Scale
    features_scaled = models['scaler'].transform(features)

    # Stage 1: Category
    cat_encoded = models['stage1_model'].predict(features_scaled)
    category = models['category_encoder'].inverse_transform(cat_encoded)[0]

    # Stage 2: Device
    dev_encoded = models['stage2_model'].predict(features_scaled)
    device = models['device_encoder'].inverse_transform(dev_encoded)[0]

    # Stage 3: Anomaly (per-category)
    stage3_models = models['stage3_models']
    anomaly_model = stage3_models.get(category, list(stage3_models.values())[0])
    prediction = anomaly_model.predict(features_scaled)[0]
    score = anomaly_model.decision_function(features_scaled)[0]

    return jsonify({
        'category': category,
        'device': device,
        'status': 'Genuine' if prediction == 1 else 'Anomaly',
        'anomaly_score': round(float(score), 4)
    })

@app.route('/api/devices')
def get_devices():
    """Return per-device results."""
    devices = [
        {'name': 'amcrest', 'category': 'camera', 'normal_rate': 100.0, 'fp': 0},
        {'name': 'echodot', 'category': 'audio', 'normal_rate': 100.0, 'fp': 0},
        {'name': 'nestcam', 'category': 'camera', 'normal_rate': 98.0, 'fp': 1},
        {'name': 'nestmini', 'category': 'audio', 'normal_rate': 16.0, 'fp': 42},
        # ... add all 29 devices
    ]
    return jsonify(devices)

@app.route('/api/attacks')
def get_attacks():
    """Return per-attack detection rates."""
    attacks = [
        {'name': 'DDoS Flood', 'detected': 28, 'total': 145, 'rate': 19.3},
        {'name': 'Port Scan', 'detected': 21, 'total': 145, 'rate': 14.5},
        {'name': 'Data Exfiltration', 'detected': 35, 'total': 145, 'rate': 24.1},
        {'name': 'DNS Tunneling', 'detected': 39, 'total': 145, 'rate': 26.9},
        {'name': 'ARP Spoofing', 'detected': 28, 'total': 145, 'rate': 19.3},
    ]
    return jsonify(attacks)

if __name__ == '__main__':
    print("Dashboard running at http://localhost:5000")
    app.run(debug=True, port=5000)
```

---

## Frontend: HTML Template Structure

### File: `templates/index.html`

The main dashboard page should include:

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IoT Anomaly Detection Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        /* Dark theme variables */
        :root {
            --bg-primary: #0f0f23;
            --bg-card: #1a1a2e;
            --bg-card-hover: #222244;
            --text-primary: #e0e0e0;
            --text-secondary: #a0a0b0;
            --accent-blue: #4fc3f7;
            --accent-green: #66bb6a;
            --accent-red: #ef5350;
            --accent-orange: #ffa726;
            --accent-purple: #ab47bc;
            --border: #2a2a4a;
            --shadow: 0 4px 20px rgba(0,0,0,0.4);
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
        }

        /* Navigation bar */
        .navbar { ... }

        /* Metric cards - glassmorphism style */
        .metric-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
            transition: transform 0.3s, box-shadow 0.3s;
        }
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 8px 30px rgba(79,195,247,0.15);
        }

        /* Large metric number with animation */
        .metric-value {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    </style>
</head>
<body>
    <!-- Navigation -->
    <nav class="navbar">
        <h1>🌐 IoT Anomaly Detection</h1>
        <div class="nav-links">
            <a href="/">Dashboard</a>
            <a href="/predict">Live Prediction</a>
            <a href="/plots">Visualizations</a>
        </div>
    </nav>

    <!-- Metric Cards Row -->
    <div class="metrics-grid">
        <div class="metric-card">
            <span class="metric-label">Stage 1 Accuracy</span>
            <span class="metric-value" id="stage1-acc">99.0%</span>
            <span class="metric-sub">Category Classification</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">Stage 2 Accuracy</span>
            <span class="metric-value" id="stage2-acc">99.0%</span>
            <span class="metric-sub">Device Identification</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">Stage 3 Accuracy</span>
            <span class="metric-value" id="stage3-acc">67.8%</span>
            <span class="metric-sub">Anomaly Detection</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">Devices Monitored</span>
            <span class="metric-value">28</span>
            <span class="metric-sub">Across 3 Categories</span>
        </div>
    </div>

    <!-- Charts Section -->
    <div class="charts-grid">
        <div class="chart-card">
            <h3>Confusion Matrix</h3>
            <canvas id="confusionChart"></canvas>
        </div>
        <div class="chart-card">
            <h3>Attack Detection Rates</h3>
            <canvas id="attackChart"></canvas>
        </div>
    </div>

    <!-- Per-Device Table -->
    <div class="table-card">
        <h3>Per-Device Analysis</h3>
        <table id="deviceTable">
            <thead>
                <tr>
                    <th>Device</th>
                    <th>Category</th>
                    <th>Normal Rate</th>
                    <th>False Positives</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody id="deviceTableBody">
                <!-- Filled by JavaScript -->
            </tbody>
        </table>
    </div>

    <script>
        // Fetch data from API and populate dashboard
        async function loadDashboard() {
            const metrics = await fetch('/api/metrics').then(r => r.json());
            const devices = await fetch('/api/devices').then(r => r.json());
            const attacks = await fetch('/api/attacks').then(r => r.json());

            // Update metric cards
            document.getElementById('stage1-acc').textContent =
                (metrics.stage1.accuracy * 100).toFixed(1) + '%';
            // ... similar for other cards

            // Draw attack detection chart
            new Chart(document.getElementById('attackChart'), {
                type: 'bar',
                data: {
                    labels: attacks.map(a => a.name),
                    datasets: [{
                        label: 'Detection Rate (%)',
                        data: attacks.map(a => a.rate),
                        backgroundColor: attacks.map(a =>
                            a.rate >= 80 ? '#66bb6a' :
                            a.rate >= 50 ? '#ffa726' : '#ef5350'
                        )
                    }]
                },
                options: {
                    indexAxis: 'y',
                    scales: { x: { max: 100 } }
                }
            });

            // Populate device table
            const tbody = document.getElementById('deviceTableBody');
            devices.forEach(d => {
                const status = d.normal_rate >= 85 ? '✅' :
                               d.normal_rate >= 70 ? '🟡' : '🔴';
                tbody.innerHTML += `
                    <tr>
                        <td>${d.name}</td>
                        <td>${d.category}</td>
                        <td>${d.normal_rate}%</td>
                        <td>${d.fp}</td>
                        <td>${status}</td>
                    </tr>`;
            });
        }

        loadDashboard();
    </script>
</body>
</html>
```

---

## Frontend: Live Prediction Page

### File: `templates/predict.html`

Key sections:

```html
<!-- Feature Input Form -->
<form id="predictForm">
    <div class="feature-grid">
        <!-- One input for each of the 18 features -->
        <div class="feature-input">
            <label>L4_tcp</label>
            <input type="number" name="L4_tcp" step="any" value="0">
        </div>
        <div class="feature-input">
            <label>pck_size</label>
            <input type="number" name="pck_size" step="any" value="0">
        </div>
        <!-- ... repeat for all 18 features -->
    </div>
    <button type="submit">▶ Predict</button>
    <button type="button" onclick="loadSample()">📋 Load Sample Data</button>
</form>

<!-- Result Display -->
<div id="result" class="result-card" style="display:none;">
    <div class="result-item">
        <span class="label">Category:</span>
        <span id="res-category" class="value"></span>
    </div>
    <div class="result-item">
        <span class="label">Device:</span>
        <span id="res-device" class="value"></span>
    </div>
    <div class="result-item">
        <span class="label">Status:</span>
        <span id="res-status" class="value"></span>
    </div>
    <div class="result-item">
        <span class="label">Anomaly Score:</span>
        <span id="res-score" class="value"></span>
    </div>
</div>

<script>
    document.getElementById('predictForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        const formData = new FormData(e.target);
        const data = Object.fromEntries(formData);

        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(data)
        });
        const result = await response.json();

        document.getElementById('res-category').textContent = result.category;
        document.getElementById('res-device').textContent = result.device;
        document.getElementById('res-status').textContent = result.status;
        document.getElementById('res-score').textContent = result.anomaly_score;
        document.getElementById('result').style.display = 'block';
    });

    function loadSample() {
        // Pre-fill with sample values from a real device
        document.querySelector('[name="L4_tcp"]').value = 1;
        document.querySelector('[name="pck_size"]').value = 234.5;
        // ... fill remaining fields
    }
</script>
```

---

## Frontend: Plots Page

### File: `templates/plots.html`

```html
<!-- Tab navigation for plots -->
<div class="plot-tabs">
    <button onclick="showPlot('scatter_pca')" class="active">PCA Scatter</button>
    <button onclick="showPlot('score_distribution')">Score Distribution</button>
    <button onclick="showPlot('confusion_matrix')">Confusion Matrix</button>
    <button onclick="showPlot('roc_curve')">ROC Curve</button>
    <button onclick="showPlot('attack_detection_rates')">Attack Rates</button>
    <button onclick="showPlot('scatter_per_category')">Per Category</button>
</div>

<!-- Plot display area -->
<div class="plot-container">
    <img id="plotImage" src="/static/plots/scatter_pca.png" alt="Plot">
</div>

<!-- Plot description -->
<div id="plotDescription" class="description-card">
    <p>PCA scatter plot showing all test samples in 2D...</p>
</div>

<script>
    const descriptions = {
        'scatter_pca': 'PCA scatter plot showing ground truth vs model predictions. Blue = normal, Red = anomaly.',
        'score_distribution': 'Histogram comparing anomaly scores of normal vs anomaly samples.',
        'confusion_matrix': 'Confusion matrix showing TP, TN, FP, FN counts.',
        'roc_curve': 'ROC curve with AUC = 0.694. Higher curve = better model.',
        'attack_detection_rates': 'Detection rate for each of the 5 injected attack types.',
        'scatter_per_category': 'Separate scatter plots for audio, camera, and home automation.'
    };

    function showPlot(name) {
        document.getElementById('plotImage').src = '/static/plots/' + name + '.png';
        document.getElementById('plotDescription').textContent = descriptions[name];
    }
</script>
```

---

## How to Serve Plot Images

Flask serves static files from a `static/` folder. Either:

**Option A**: Create a symlink or copy plots
```bash
# Copy generated plots to Flask's static folder
mkdir templates
mkdir static
mkdir static\plots
copy plots\*.png static\plots\
```

**Option B**: Serve plots directory directly in Flask
```python
from flask import send_from_directory

@app.route('/plots/<filename>')
def serve_plot(filename):
    return send_from_directory('plots', filename)
```

---

## File Structure After Adding Dashboard

```
minorproject/
├── dashboard.py              # Flask backend (NEW)
├── templates/                # HTML templates (NEW)
│   ├── index.html            # Main dashboard
│   ├── predict.html          # Live prediction page
│   └── plots.html            # Visualization page
├── static/                   # Static assets (NEW)
│   └── plots/                # Copy of generated plots
├── iot_ml_system.py          # Training pipeline
├── evaluate_anomaly.py       # Accuracy verification
├── visualize_results.py      # Plot generation
├── inference.py              # Prediction module
├── explain_scores.py         # Anomaly explanation
├── models/                   # Saved ML models
├── plots/                    # Generated plot images
└── data/                     # CICIoT2022 dataset
```

---

## How to Run the Dashboard

```bash
# Step 1: Activate virtual environment
venv\Scripts\activate

# Step 2: Install Flask
pip install flask

# Step 3: Generate plots first (if not already done)
python visualize_results.py

# Step 4: Copy plots to static folder
mkdir static\plots
copy plots\*.png static\plots\

# Step 5: Run dashboard
python dashboard.py

# Step 6: Open browser
# Go to http://localhost:5000
```

---

## Design Recommendations

### Color Palette (Dark Theme)
| Element | Color | Hex |
|---------|-------|-----|
| Background | Dark Navy | #0f0f23 |
| Card Background | Dark Blue | #1a1a2e |
| Primary Text | Light Gray | #e0e0e0 |
| Accent (links, highlights) | Sky Blue | #4fc3f7 |
| Success / Normal | Green | #66bb6a |
| Danger / Anomaly | Red | #ef5350 |
| Warning | Orange | #ffa726 |
| Info / Category | Purple | #ab47bc |

### UI Effects
- **Glassmorphism cards**: Semi-transparent backgrounds with backdrop blur
- **Hover animations**: Cards lift slightly on hover (translateY -4px)
- **Gradient text**: Large metric numbers use gradient color fill
- **Smooth transitions**: All interactive elements have 0.3s transitions
- **Responsive grid**: CSS Grid with auto-fit for metric cards

### Typography
```css
font-family: 'Segoe UI', 'Inter', -apple-system, sans-serif;
```
- Metric values: 2.5rem, bold
- Card titles: 1rem, semi-bold
- Body text: 0.9rem, regular

---

## Summary

| Step | What to Do |
|------|-----------|
| 1 | `pip install flask` |
| 2 | Create `dashboard.py` with the API routes shown above |
| 3 | Create `templates/index.html` with the dashboard layout |
| 4 | Create `templates/predict.html` with the prediction form |
| 5 | Create `templates/plots.html` with the plot viewer |
| 6 | Copy plots to `static/plots/` |
| 7 | Run `python dashboard.py` and open `http://localhost:5000` |
