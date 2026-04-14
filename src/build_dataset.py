import os
import pandas as pd
import numpy as np
from preprocessing import SignalPreprocessor
from feature_extraction import FeatureExtractor
from glob import glob


# Get project root directory (motor_fault_detection/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define paths robustly
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')


def build_feature_dataset(data_dir=RAW_DATA_DIR, window_size=1000):
    """Build complete feature dataset from all CSV files"""

    print("Working directory:", os.getcwd())
    print("Reading from:", data_dir)

    preprocessor = SignalPreprocessor()
    extractor = FeatureExtractor()

    all_features = []

    # Ensure processed folder exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Get all CSV files
    csv_files = glob(os.path.join(data_dir, '*.csv'))

    if not csv_files:
        print("No CSV files found in:", data_dir)
        return None

    print(f"Found {len(csv_files)} CSV files")

    for csv_file in csv_files:
        print(f"\nProcessing {csv_file}...")

        try:
            df = pd.read_csv(csv_file)

            # Check required columns
            required_cols = ['accX', 'accY', 'accZ', 'label']
            if not all(col in df.columns for col in required_cols):
                print("Skipping file (missing required columns)")
                continue

            label = df['label'].iloc[0]

            # Rename columns
            df = df.rename(columns={
                'accX': 'ax',
                'accY': 'ay',
                'accZ': 'az'
            })

            ax = df['ax'].values
            ay = df['ay'].values
            az = df['az'].values

            # Check minimum data length
            if len(ax) < window_size:
                print("Skipping file (not enough data)")
                continue

            # Preprocessing
            ax_filtered = preprocessor.filter_signal(ax)
            ay_filtered = preprocessor.filter_signal(ay)
            az_filtered = preprocessor.filter_signal(az)

            ax_norm = preprocessor.normalize(ax_filtered)
            ay_norm = preprocessor.normalize(ay_filtered)
            az_norm = preprocessor.normalize(az_filtered)

            # Windowing
            n_windows = len(ax_norm) // window_size

            for i in range(n_windows):
                start = i * window_size
                end = start + window_size

                features = extractor.extract_features(
                    ax_norm[start:end],
                    ay_norm[start:end],
                    az_norm[start:end]
                )

                features['label'] = label
                all_features.append(features)

            print(f"Extracted {n_windows} windows")

        except Exception as e:
            print(f"Error processing file: {e}")

    # Final dataset check
    if not all_features:
        print("No features extracted. Check your data.")
        return None

    # Create DataFrame
    feature_df = pd.DataFrame(all_features)

    # Save dataset
    output_path = os.path.join(PROCESSED_DATA_DIR, 'feature_dataset.csv')
    feature_df.to_csv(output_path, index=False)

    print("\nDataset created successfully")
    print("Saved to:", output_path)
    print("Total samples:", len(feature_df))
    print("Features per sample:", len(feature_df.columns) - 1)

    print("\nClass distribution:")
    print(feature_df['label'].value_counts())

    return feature_df


if __name__ == "__main__":
    dataset = build_feature_dataset()