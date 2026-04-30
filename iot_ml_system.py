"""
IoT Device Identification and Anomaly Detection System
Using CICIoT2022 Dataset

3-Stage ML Pipeline:
  Stage 1: Category Classification (Random Forest)
  Stage 2: Device Identification (Random Forest)
  Stage 3: Anomaly Detection (Isolation Forest)
"""

import os
import tarfile
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Define paths
BASE_DIR = Path(r"c:\Users\HP\OneDrive\Documents\minorproject")
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ARCHIVE_PATH = Path(r"c:\Users\HP\Downloads\CSV files.tar.gz")

# Feature columns (behavioral numeric features only)
FEATURE_COLUMNS = [
    'L4_tcp', 'L4_udp', 'L7_http', 'L7_https',
    'pck_size', 'total_length', 'cnt', 'ethernet_frame_size',
    'DNS_count', 'NTP_count', 'ARP_count', 'L3_ip_dst_count',
    'inter_arrival_time', 'sum_et', 'average_et', 'var'
]

# Category mapping (based on CICIoT2022 dataset - 28 devices)
CATEGORY_MAPPING = {
    # Cameras (11 devices)
    'amcrest': 'camera',
    'arlobasecam': 'camera',
    'arloqcam': 'camera',
    'boruncam': 'camera',
    'dlinkcam': 'camera',
    'heimvisioncam': 'camera',
    'homeeyecam': 'camera',
    'luohecam': 'camera',
    'nestcam': 'camera',
    'netatmocam': 'camera',
    'simcam': 'camera',
    
    # Audio devices (6 devices)
    'echodot': 'audio',
    'echospot': 'audio',
    'echostudio': 'audio',
    'nestmini': 'audio',
    'sonos': 'audio',
    'sonosone': 'audio',
    
    # Home automation (13 devices)
    'amazonplug': 'home_automation',
    'atomicoffeemaker': 'home_automation',
    'eufyhomebase': 'home_automation',
    'globelamp': 'home_automation',
    'gosundcenter': 'home_automation',
    'heimvisionlamp': 'home_automation',
    'philipshue': 'home_automation',
    'roomba': 'home_automation',
    'smartboard': 'home_automation',
    'teckin1': 'home_automation',
    'teckin2': 'home_automation',
    'yutron1': 'home_automation',
    'yutron2': 'home_automation',
}


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

def extract_dataset():
    """Extract the tar.gz archive to data directory."""
    print("📦 Extracting dataset...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    with tarfile.open(ARCHIVE_PATH, 'r:gz') as tar:
        tar.extractall(DATA_DIR)
    
    print(f"✅ Dataset extracted to {DATA_DIR}")
    return DATA_DIR


def discover_csv_files(data_dir):
    """Find all CSV files in the data directory."""
    csv_files = list(Path(data_dir).rglob("*.csv"))
    print(f"📁 Found {len(csv_files)} CSV files")
    return csv_files


def infer_device_from_path(filepath):
    """Infer device name from file path or filename."""
    path_str = str(filepath).lower()
    filename = filepath.stem.lower()
    
    # Try to match known device patterns
    for device_key in CATEGORY_MAPPING.keys():
        device_pattern = device_key.replace('_', '')
        if device_pattern in path_str.replace('_', '').replace('-', ''):
            return device_key
    
    # Use filename as device name if no match
    return filename


def load_and_merge_data(csv_files):
    """Load all CSV files and merge into single DataFrame."""
    print("📊 Loading and merging data...")
    
    all_data = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, low_memory=False)
            
            # Infer device name from path
            device_name = infer_device_from_path(csv_file)
            df['device'] = device_name
            
            # Assign category
            df['global_category'] = df['device'].map(
                lambda x: CATEGORY_MAPPING.get(x, 'unknown')
            )
            
            all_data.append(df)
            print(f"  ✓ Loaded {csv_file.name}: {len(df)} rows, device={device_name}")
            
        except Exception as e:
            print(f"  ✗ Error loading {csv_file.name}: {e}")
    
    if not all_data:
        raise ValueError("No data loaded! Check CSV files.")
    
    merged_df = pd.concat(all_data, ignore_index=True)
    print(f"\n📈 Total merged data: {len(merged_df)} rows")
    
    return merged_df


def preprocess_data(df):
    """Clean and preprocess the data."""
    print("\n🔧 Preprocessing data...")
    
    # Check available columns
    print(f"  Available columns: {list(df.columns)[:20]}...")
    
    # Find matching feature columns
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    
    if missing_features:
        print(f"  ⚠️ Missing features: {missing_features}")
    
    print(f"  ✓ Using {len(available_features)} features: {available_features}")
    
    # If too few features available, try alternative column names
    if len(available_features) < 5:
        print("  🔍 Looking for alternative numeric columns...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['device', 'global_category', 'label', 'attack', 'Unnamed']
        available_features = [c for c in numeric_cols 
                             if not any(ex in c for ex in exclude_cols)][:16]
        print(f"  ✓ Using alternative features: {available_features}")
    
    # Create working dataframe
    work_df = df[available_features + ['device', 'global_category']].copy()
    
    # Handle missing values
    initial_rows = len(work_df)
    work_df = work_df.dropna(subset=available_features)
    work_df = work_df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"  ✓ Removed {initial_rows - len(work_df)} rows with missing/inf values")
    
    # Filter unknown categories
    work_df = work_df[work_df['global_category'] != 'unknown']
    print(f"  ✓ Data after filtering: {len(work_df)} rows")
    
    return work_df, available_features


def engineer_features(df, feature_cols):
    """Create derived features for better classification."""
    print("\n⚙️ Engineering features...")
    
    df = df.copy()
    
    # Traffic Intensity
    if 'total_length' in df.columns and 'inter_arrival_time' in df.columns:
        df['Traffic_Intensity'] = df['total_length'] / (df['inter_arrival_time'] + 1e-6)
        feature_cols.append('Traffic_Intensity')
        print("  ✓ Created Traffic_Intensity")
    
    # Protocol Score
    protocol_cols = ['L4_tcp', 'L4_udp', 'L7_http', 'L7_https']
    available_protocol = [c for c in protocol_cols if c in df.columns]
    if available_protocol:
        df['Protocol_Score'] = df[available_protocol].sum(axis=1)
        feature_cols.append('Protocol_Score')
        print("  ✓ Created Protocol_Score")
    
    # Network Interaction
    interaction_cols = ['DNS_count', 'NTP_count', 'ARP_count']
    available_interaction = [c for c in interaction_cols if c in df.columns]
    if available_interaction:
        df['Network_Interaction'] = df[available_interaction].sum(axis=1)
        feature_cols.append('Network_Interaction')
        print("  ✓ Created Network_Interaction")
    
    # Handle any infinities created during feature engineering
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    return df, feature_cols


# =============================================================================
# MODEL TRAINING
# =============================================================================

def prepare_data_splits(df, feature_cols, test_size=0.15, val_size=0.15):
    """Split data into train/validation/test sets (70/15/15)."""
    print("\n📊 Splitting data...")
    
    X = df[feature_cols].values
    y_category = df['global_category'].values
    y_device = df['device'].values
    
    # Encode labels
    category_encoder = LabelEncoder()
    device_encoder = LabelEncoder()
    
    y_cat_encoded = category_encoder.fit_transform(y_category)
    y_dev_encoded = device_encoder.fit_transform(y_device)
    
    # First split: train+val vs test (85% vs 15%)
    X_temp, X_test, y_cat_temp, y_cat_test, y_dev_temp, y_dev_test = train_test_split(
        X, y_cat_encoded, y_dev_encoded,
        test_size=test_size,
        random_state=42,
        stratify=y_cat_encoded
    )
    
    # Second split: train vs val (70% vs 15% of original = ~82% vs ~18% of temp)
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_cat_train, y_cat_val, y_dev_train, y_dev_val = train_test_split(
        X_temp, y_cat_temp, y_dev_temp,
        test_size=val_ratio,
        random_state=42,
        stratify=y_cat_temp
    )
    
    print(f"  ✓ Training set:   {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  ✓ Validation set: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  ✓ Test set:       {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return {
        'X_train': X_train_scaled, 'X_val': X_val_scaled, 'X_test': X_test_scaled,
        'y_cat_train': y_cat_train, 'y_cat_val': y_cat_val, 'y_cat_test': y_cat_test,
        'y_dev_train': y_dev_train, 'y_dev_val': y_dev_val, 'y_dev_test': y_dev_test,
        'scaler': scaler,
        'category_encoder': category_encoder,
        'device_encoder': device_encoder
    }


def train_stage1_category_classifier(X_train, y_train, X_val, y_val):
    """Train Stage 1: Category Classification using Random Forest with GridSearchCV."""
    print("\n" + "="*60)
    print("🔹 STAGE 1: Category Classification")
    print("="*60)
    
    start_time = time.time()
    
    # Define hyperparameter grid (lean for speed, covers sweet-spot ranges)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [20, 30],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )
    
    # GridSearchCV with 5-fold cross-validation
    print("  🔍 Running GridSearchCV with 3-fold cross-validation...")
    print(f"     Parameter grid: {len(param_grid['n_estimators'])} x {len(param_grid['max_depth'])} x {len(param_grid['min_samples_split'])} x {len(param_grid['min_samples_leaf'])} = {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])} combinations")
    print(f"     Total fits: {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * 3} (combinations × 3 folds)")
    print("     This should be quick...")
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1_weighted',
        verbose=1,
        n_jobs=-1,
        return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model from GridSearchCV
    model = grid_search.best_estimator_
    
    elapsed = time.time() - start_time
    print(f"\n  ⏱️ Training time: {elapsed/60:.1f} minutes")
    print(f"  🏆 Best Parameters: {grid_search.best_params_}")
    print(f"  🏆 Best CV Score (F1): {grid_search.best_score_:.4f}")
    
    # Cross-validation results (from GridSearchCV — no extra computation needed)
    print(f"\n  📊 3-Fold Cross-Validation Results:")
    best_idx = grid_search.best_index_
    cv_mean = grid_search.cv_results_['mean_test_score'][best_idx]
    cv_std = grid_search.cv_results_['std_test_score'][best_idx]
    print(f"     Best CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
    
    # Validation performance
    y_val_pred = model.predict(X_val)
    
    print(f"\n  📊 Validation Results:")
    print(f"     Accuracy:  {accuracy_score(y_val, y_val_pred):.4f}")
    print(f"     Precision: {precision_score(y_val, y_val_pred, average='weighted'):.4f}")
    print(f"     Recall:    {recall_score(y_val, y_val_pred, average='weighted'):.4f}")
    print(f"     F1 Score:  {f1_score(y_val, y_val_pred, average='weighted'):.4f}")
    
    return model


def train_stage2_device_identifier(X_train, y_train, X_val, y_val):
    """Train Stage 2: Device Identification using Random Forest with GridSearchCV."""
    print("\n" + "="*60)
    print("🔹 STAGE 2: Device Identification")
    print("="*60)
    
    start_time = time.time()
    
    # Define hyperparameter grid (lean for speed, still captures best ranges)
    param_grid = {
        'n_estimators': [200, 400],
        'max_depth': [25, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )
    
    # GridSearchCV with 5-fold cross-validation
    print("  🔍 Running GridSearchCV with 3-fold cross-validation...")
    print(f"     Parameter grid: {len(param_grid['n_estimators'])} x {len(param_grid['max_depth'])} x {len(param_grid['min_samples_split'])} x {len(param_grid['min_samples_leaf'])} = {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])} combinations")
    print(f"     Total fits: {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * 3} (combinations × 3 folds)")
    print("     This should be quick...")
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1_weighted',
        verbose=1,
        n_jobs=-1,
        return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model from GridSearchCV
    model = grid_search.best_estimator_
    
    elapsed = time.time() - start_time
    print(f"\n  ⏱️ Training time: {elapsed/60:.1f} minutes")
    print(f"  🏆 Best Parameters: {grid_search.best_params_}")
    print(f"  🏆 Best CV Score (F1): {grid_search.best_score_:.4f}")
    
    # Cross-validation results (from GridSearchCV — no extra computation needed)
    print(f"\n  📊 3-Fold Cross-Validation Results:")
    best_idx = grid_search.best_index_
    cv_mean = grid_search.cv_results_['mean_test_score'][best_idx]
    cv_std = grid_search.cv_results_['std_test_score'][best_idx]
    print(f"     Best CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
    
    # Validation performance
    y_val_pred = model.predict(X_val)
    
    print(f"\n  📊 Validation Results:")
    print(f"     Accuracy:  {accuracy_score(y_val, y_val_pred):.4f}")
    print(f"     Precision: {precision_score(y_val, y_val_pred, average='weighted', zero_division=0):.4f}")
    print(f"     Recall:    {recall_score(y_val, y_val_pred, average='weighted', zero_division=0):.4f}")
    print(f"     F1 Score:  {f1_score(y_val, y_val_pred, average='weighted', zero_division=0):.4f}")
    
    return model


def train_stage3_anomaly_detector(X_train, y_cat_train, category_encoder):
    """Train Stage 3: Per-Category Anomaly Detection using Isolation Forest.
    
    Trains a SEPARATE Isolation Forest for each device category (camera, audio,
    home_automation). Each model only sees its own category's traffic, so it
    learns what 'normal' means for that specific device type.
    """
    print("\n" + "="*60)
    print("🔹 STAGE 3: Per-Category Anomaly Detection")
    print("="*60)
    
    start_time = time.time()
    
    categories = category_encoder.classes_
    contamination_values = [0.05, 0.1, 0.15]
    n_estimator_values = [100, 200]
    
    print(f"  📌 Training separate models for {len(categories)} categories: {list(categories)}")
    print(f"     Configs per category: {len(contamination_values) * len(n_estimator_values)}")
    
    category_models = {}
    
    for cat_idx, cat_name in enumerate(categories):
        print(f"\n  {'─'*50}")
        print(f"  📌 Category: {cat_name.upper()}")
        print(f"  {'─'*50}")
        
        # Filter training data for this category only
        cat_mask = (y_cat_train == cat_idx)
        X_cat = X_train[cat_mask]
        print(f"     Training samples for {cat_name}: {len(X_cat)}")
        
        best_model = None
        best_score = float('-inf')
        best_params = {}
        
        for n_est in n_estimator_values:
            for contam in contamination_values:
                model = IsolationForest(
                    n_estimators=n_est,
                    contamination=contam,
                    max_samples='auto',
                    random_state=42,
                    n_jobs=-1
                )
                model.fit(X_cat)
                
                scores = model.decision_function(X_cat)
                predictions = model.predict(X_cat)
                anomaly_pct = (predictions == -1).sum() / len(predictions) * 100
                score_std = scores.std()
                
                # Select model with highest score std (best separation)
                if score_std > best_score:
                    best_score = score_std
                    best_model = model
                    best_params = {'n_estimators': n_est, 'contamination': contam}
        
        category_models[cat_name] = best_model
        
        # Report best model stats
        train_preds = best_model.predict(X_cat)
        train_scores = best_model.decision_function(X_cat)
        anomaly_count = (train_preds == -1).sum()
        normal_count = (train_preds == 1).sum()
        
        print(f"     🏆 Best Config: {best_params}")
        print(f"     Normal: {normal_count} ({normal_count/len(train_preds)*100:.1f}%) | Anomaly: {anomaly_count} ({anomaly_count/len(train_preds)*100:.1f}%)")
        print(f"     Score std: {train_scores.std():.4f}")
    
    elapsed = time.time() - start_time
    print(f"\n  ⏱️ Total Stage 3 training time: {elapsed/60:.1f} minutes")
    print(f"  ✅ Trained {len(category_models)} category-specific anomaly models")
    
    return category_models


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_model(model, X_test, y_test, encoder, stage_name):
    """Evaluate classification model on test set."""
    print(f"\n📈 {stage_name} - Test Set Evaluation:")
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=encoder.classes_,
                                zero_division=0))
    
    print(f"   Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"   Labels: {encoder.classes_}")
    print(cm)
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}


def evaluate_anomaly_detector(category_models, X_test, y_cat_test, category_encoder):
    """Evaluate per-category anomaly detectors on test set."""
    print(f"\n📈 Stage 3 (Per-Category Anomaly Detection) - Test Set Evaluation:")
    
    categories = category_encoder.classes_
    total_normal = 0
    total_anomaly = 0
    
    for cat_idx, cat_name in enumerate(categories):
        cat_mask = (y_cat_test == cat_idx)
        if cat_mask.sum() == 0:
            continue
        
        X_cat = X_test[cat_mask]
        model = category_models[cat_name]
        
        predictions = model.predict(X_cat)
        scores = model.decision_function(X_cat)
        
        anomaly_count = (predictions == -1).sum()
        normal_count = (predictions == 1).sum()
        total_normal += normal_count
        total_anomaly += anomaly_count
        
        print(f"\n   {cat_name}:")
        print(f"     Samples: {len(X_cat)}")
        print(f"     Normal: {normal_count} ({normal_count/len(predictions)*100:.1f}%) | Anomaly: {anomaly_count} ({anomaly_count/len(predictions)*100:.1f}%)")
        print(f"     Score mean={np.mean(scores):.4f}, std={np.std(scores):.4f}")
    
    print(f"\n   Overall: Normal={total_normal}, Anomaly={total_anomaly}")
    return {'anomaly_count': total_anomaly, 'normal_count': total_normal}


# =============================================================================
# MODEL SAVING AND PREDICTION PIPELINE
# =============================================================================

def save_models(models_dict, model_dir):
    """Save all models, scalers, and encoders to disk."""
    print(f"\n💾 Saving models to {model_dir}...")
    
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    for name, obj in models_dict.items():
        filepath = model_dir / f"{name}.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(obj, f)
        print(f"  ✓ Saved {name}.pkl")
    
    print("✅ All models saved successfully!")


def load_models(model_dir):
    """Load all models from disk."""
    model_dir = Path(model_dir)
    models = {}
    
    for pkl_file in model_dir.glob("*.pkl"):
        with open(pkl_file, 'rb') as f:
            models[pkl_file.stem] = pickle.load(f)
    
    return models


class IoTPredictor:
    """Unified prediction pipeline for IoT device identification and anomaly detection."""
    
    def __init__(self, model_dir):
        """Load all models from directory."""
        self.models = load_models(model_dir)
        self.scaler = self.models['scaler']
        self.category_encoder = self.models['category_encoder']
        self.device_encoder = self.models['device_encoder']
        self.stage1_model = self.models['stage1_model']
        self.stage2_model = self.models['stage2_model']
        self.feature_list = self.models['feature_list']
        
        # Support both per-category models (new) and single global model (old)
        if 'stage3_models' in self.models:
            self.stage3_models = self.models['stage3_models']  # dict: category_name → model
            self.per_category = True
        else:
            self.stage3_model = self.models['stage3_model']
            self.per_category = False
    
    def predict(self, features):
        """
        Make predictions for new data.
        
        Args:
            features: numpy array or pandas DataFrame with feature values
        
        Returns:
            Dictionary with category, device, and anomaly status
        """
        if isinstance(features, pd.DataFrame):
            features = features[self.feature_list].values
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Stage 1: Category prediction
        category_encoded = self.stage1_model.predict(features_scaled)
        category = self.category_encoder.inverse_transform(category_encoded)
        
        # Stage 2: Device prediction
        device_encoded = self.stage2_model.predict(features_scaled)
        device = self.device_encoder.inverse_transform(device_encoded)
        
        # Stage 3: Per-category anomaly detection
        if self.per_category:
            anomaly_status = []
            anomaly_scores = []
            for i, cat in enumerate(category):
                sample = features_scaled[i:i+1]
                model = self.stage3_models.get(cat, list(self.stage3_models.values())[0])
                pred = model.predict(sample)[0]
                score = model.decision_function(sample)[0]
                anomaly_status.append('Genuine' if pred == 1 else 'Anomaly')
                anomaly_scores.append(score)
            anomaly_scores = np.array(anomaly_scores)
        else:
            # Fallback: single global model (backward compatibility)
            anomaly_pred = self.stage3_model.predict(features_scaled)
            anomaly_status = ['Genuine' if p == 1 else 'Anomaly' for p in anomaly_pred]
            anomaly_scores = self.stage3_model.decision_function(features_scaled)
        
        return {
            'category': category,
            'device': device,
            'status': anomaly_status,
            'anomaly_score': anomaly_scores
        }
    
    def predict_single(self, features):
        """Predict for a single sample and return formatted string."""
        result = self.predict(features)
        return f"{result['category'][0]} → {result['device'][0]} → {result['status'][0]}"


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution pipeline."""
    total_start_time = time.time()
    
    print("="*60)
    print("🌐 IoT Device Identification and Anomaly Detection System")
    print("   Using CICIoT2022 Dataset")
    print("="*60)
    
    # Step 1: Extract dataset if needed
    if not DATA_DIR.exists() or not any(DATA_DIR.rglob("*.csv")):
        extract_dataset()
    
    # Step 2: Discover and load CSV files
    csv_files = discover_csv_files(DATA_DIR)
    
    if not csv_files:
        print("❌ No CSV files found! Please check the dataset path.")
        return
    
    # Step 3: Load and merge data
    merged_data = load_and_merge_data(csv_files)
    
    # Step 4: Preprocess data
    processed_data, feature_cols = preprocess_data(merged_data)
    
    # Step 5: Feature engineering
    processed_data, feature_cols = engineer_features(processed_data, feature_cols)
    
    print(f"\n📋 Final dataset: {len(processed_data)} samples, {len(feature_cols)} features")
    print(f"   Categories: {processed_data['global_category'].unique()}")
    print(f"   Devices: {processed_data['device'].unique()}")
    
    # Step 6: Split data
    data_splits = prepare_data_splits(processed_data, feature_cols)
    
    # Step 7: Train Stage 1
    stage1_model = train_stage1_category_classifier(
        data_splits['X_train'], data_splits['y_cat_train'],
        data_splits['X_val'], data_splits['y_cat_val']
    )
    
    # Step 8: Train Stage 2
    stage2_model = train_stage2_device_identifier(
        data_splits['X_train'], data_splits['y_dev_train'],
        data_splits['X_val'], data_splits['y_dev_val']
    )
    
    # Step 9: Train Stage 3 (per-category anomaly models)
    stage3_models = train_stage3_anomaly_detector(
        data_splits['X_train'],
        data_splits['y_cat_train'],
        data_splits['category_encoder']
    )
    
    # Step 10: Evaluate on test set
    print("\n" + "="*60)
    print("📊 FINAL TEST SET EVALUATION")
    print("="*60)
    
    evaluate_model(
        stage1_model, 
        data_splits['X_test'], 
        data_splits['y_cat_test'],
        data_splits['category_encoder'],
        "Stage 1 (Category Classification)"
    )
    
    evaluate_model(
        stage2_model, 
        data_splits['X_test'], 
        data_splits['y_dev_test'],
        data_splits['device_encoder'],
        "Stage 2 (Device Identification)"
    )
    
    evaluate_anomaly_detector(
        stage3_models,
        data_splits['X_test'],
        data_splits['y_cat_test'],
        data_splits['category_encoder']
    )
    
    # Step 11: Save models
    models_to_save = {
        'stage1_model': stage1_model,
        'stage2_model': stage2_model,
        'stage3_models': stage3_models,
        'scaler': data_splits['scaler'],
        'category_encoder': data_splits['category_encoder'],
        'device_encoder': data_splits['device_encoder'],
        'feature_list': feature_cols
    }
    
    save_models(models_to_save, MODEL_DIR)
    
    # Step 12: Demo prediction
    print("\n" + "="*60)
    print("🔍 DEMO: Testing Prediction Pipeline")
    print("="*60)
    
    predictor = IoTPredictor(MODEL_DIR)
    
    # Test with a few samples from test set
    test_samples = data_splits['X_test'][:5]
    
    print("\nSample Predictions:")
    for i, sample in enumerate(test_samples):
        result = predictor.predict_single(sample)
        print(f"  Sample {i+1}: {result}")
    
    print("\n✅ System ready for deployment!")
    print(f"   Models saved in: {MODEL_DIR}")
    
    total_elapsed = time.time() - total_start_time
    print(f"\n⏱️  TOTAL TRAINING TIME: {total_elapsed/60:.1f} minutes ({total_elapsed:.0f} seconds)")
    
    return predictor


if __name__ == "__main__":
    predictor = main()
