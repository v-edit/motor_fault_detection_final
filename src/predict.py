import os
import pandas as pd
import numpy as np
import joblib
from feature_extraction import FeatureExtractor

# Get project root (motor_fault_detection/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, 'data', 'models', 'best_model.pkl')
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')


def predict(file_name):
    # -------------------------------
    # 1. CHECK MODEL EXISTS
    # -------------------------------
    if not os.path.exists(MODEL_PATH):
        print("\nERROR: Model file not found.")
        print("Expected at:", MODEL_PATH)
        print("\nRun this first:")
        print("python src/train_model.py\n")
        return

    # -------------------------------
    # 2. LOAD MODEL
    # -------------------------------
    data = joblib.load(MODEL_PATH)
    model = data['model']
    scaler = data['scaler']
    label_encoder = data['label_encoder']

    # -------------------------------
    # 3. LOAD INPUT FILE
    # -------------------------------
    file_path = os.path.join(RAW_DATA_DIR, file_name)

    if not os.path.exists(file_path):
        print("\nERROR: Data file not found:", file_path)
        return

    df = pd.read_csv(file_path)

    # -------------------------------
    # 4. CHECK COLUMNS
    # -------------------------------
    required_cols = ['accX', 'accY', 'accZ']
    for col in required_cols:
        if col not in df.columns:
            print(f"\nERROR: Column '{col}' missing in CSV")
            return

    # -------------------------------
    # 5. EXTRACT SIGNAL
    # -------------------------------
    ax = df['accX'].values
    ay = df['accY'].values
    az = df['accZ'].values

    # Ensure enough samples
    if len(ax) < 200:
        print("\nERROR: Not enough data (need at least 200 samples)")
        return

    # Use first 200 samples (same as training window)
    ax = ax[:200]
    ay = ay[:200]
    az = az[:200]

    # -------------------------------
    # 6. FEATURE EXTRACTION
    # -------------------------------
    extractor = FeatureExtractor()
    features = extractor.extract_features(ax, ay, az)

    X = pd.DataFrame([features])

    # -------------------------------
    # 7. SCALE + PREDICT
    # -------------------------------
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)
    label = label_encoder.inverse_transform(prediction)

    print("\n==============================")
    print("PREDICTION RESULT")
    print("==============================")
    print("File:", file_name)
    print("Prediction:", label[0])
    print("==============================\n")


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    predict("healthy.csv")   # change to test other files