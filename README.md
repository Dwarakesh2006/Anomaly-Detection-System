# IoT Device Identification and Anomaly Detection System

## Requirements
- Python 3.8+
- scikit-learn
- pandas
- numpy

## Installation

```bash
pip install scikit-learn pandas numpy
```

## Project Structure

```
minorproject/
├── iot_ml_system.py    # Main training pipeline
├── inference.py        # Prediction module
├── data/               # Extracted CSV files
└── models/             # Saved model files
    ├── stage1_model.pkl
    ├── stage2_model.pkl
    ├── stage3_model.pkl
    ├── scaler.pkl
    ├── category_encoder.pkl
    ├── device_encoder.pkl
    └── feature_list.pkl
```

## Usage

### 1. Train the Models

```bash
python iot_ml_system.py
```

This will:
- Extract the dataset from `CSV files.tar.gz`
- Load and merge all device CSV files
- Preprocess and engineer features
- Train 3-stage ML pipeline
- Evaluate on test set
- Save models to `models/` directory

### 2. Make Predictions

```bash
python inference.py
```

Or use in your code:

```python
from iot_ml_system import IoTPredictor

predictor = IoTPredictor("models/")
result = predictor.predict(features)
# Returns: {'category': [...], 'device': [...], 'status': [...]}
```

## System Architecture

```
Input Features
     ↓
Stage 1 → Category Classification (Random Forest)
     ↓    Output: camera / audio / home_automation
Stage 2 → Device Identification (Random Forest)
     ↓    Output: NestCam, EchoDot, AmazonPlug, etc.
Stage 3 → Anomaly Detection (Isolation Forest)
     ↓    Output: Genuine / Anomaly
Final Output
```

## Features Used

### Base Features (16)
- L4_tcp, L4_udp, L7_http, L7_https
- pck_size, total_length, cnt, ethernet_frame_size
- DNS_count, NTP_count, ARP_count, L3_ip_dst_count
- inter_arrival_time, sum_et, average_et, var

### Engineered Features (3)
- Traffic_Intensity = total_length / inter_arrival_time
- Protocol_Score = L4_tcp + L4_udp + L7_http + L7_https
- Network_Interaction = DNS_count + NTP_count + ARP_count

## Example Output

```
Sample 1: camera → nest_cam → Genuine
Sample 2: audio → echo_dot → Genuine
Sample 3: home_automation → amazon_plug → Anomaly
```

## Evaluation Metrics

- **Stage 1 & 2**: Accuracy, Precision, Recall, F1 Score, Confusion Matrix
- **Stage 3**: Anomaly count, Anomaly score distribution
