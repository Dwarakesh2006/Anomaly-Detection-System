"""
IoT System - Inference Module
Use this to make predictions with trained models
"""

import numpy as np
import pandas as pd
from pathlib import Path
from iot_ml_system import IoTPredictor, MODEL_DIR


def demo_inference():
    """Demonstrate the inference pipeline."""
    print("🔍 IoT Device Identification & Anomaly Detection - Inference Demo")
    print("="*60)
    
    # Load the predictor
    try:
        predictor = IoTPredictor(MODEL_DIR)
        print("✅ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("   Please run iot_ml_system.py first to train the models.")
        return
    
    # Show expected features
    print(f"\n📋 Expected features ({len(predictor.feature_list)}):")
    for i, feat in enumerate(predictor.feature_list):
        print(f"   {i+1}. {feat}")
    
    # Example: Create synthetic test data
    print("\n🧪 Creating synthetic test samples...")
    
    # Simulate different device types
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
    
    print("\n📊 Predictions:")
    print("-"*60)
    
    for test in test_cases:
        # Create feature array matching exact feature list from model
        features = []
        for feat_name in predictor.feature_list:
            if feat_name in test['features']:
                features.append(test['features'][feat_name])
            elif feat_name == 'Traffic_Intensity':
                # total_length / inter_arrival_time
                features.append(test['features']['total_length'] / (test['features']['inter_arrival_time'] + 1e-6))
            elif feat_name == 'Protocol_Score':
                # L4_tcp + L4_udp + L7_http + L7_https
                features.append(test['features']['L4_tcp'] + test['features']['L4_udp'] + 
                               test['features']['L7_http'] + test['features']['L7_https'])
            elif feat_name == 'Network_Interaction':
                # DNS_count + NTP_count + ARP_count
                features.append(test['features']['DNS_count'] + test['features']['NTP_count'] + 
                               test['features']['ARP_count'])
            else:
                features.append(0)  # Default for missing features
        
        features = np.array(features)
        result = predictor.predict(features)
        
        print(f"\n  Test Case: {test['name']}")
        print(f"    Category: {result['category'][0]}")
        print(f"    Device:   {result['device'][0]}")
        print(f"    Status:   {result['status'][0]}")
        print(f"    Anomaly Score: {result['anomaly_score'][0]:.4f}")
    
    print("\n" + "="*60)
    print("✅ Inference demo complete!")


def predict_from_csv(csv_path):
    """Make predictions on a CSV file."""
    print(f"📁 Loading data from: {csv_path}")
    
    predictor = IoTPredictor(MODEL_DIR)
    df = pd.read_csv(csv_path)
    
    # Ensure required features exist
    missing = [f for f in predictor.feature_list if f not in df.columns]
    if missing:
        print(f"⚠️ Missing features: {missing}")
        return None
    
    results = predictor.predict(df)
    
    output_df = pd.DataFrame({
        'Category': results['category'],
        'Device': results['device'],
        'Status': results['status'],
        'Anomaly_Score': results['anomaly_score']
    })
    
    print(f"\n📊 Results summary:")
    print(f"   Total samples: {len(output_df)}")
    print(f"\n   Categories:\n{output_df['Category'].value_counts()}")
    print(f"\n   Anomaly Status:\n{output_df['Status'].value_counts()}")
    
    return output_df


if __name__ == "__main__":
    demo_inference()
