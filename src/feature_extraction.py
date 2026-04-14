import os
import numpy as np
import pandas as pd
from scipy import stats

# Get project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')


class FeatureExtractor:

    @staticmethod
    def time_domain_features(signal):
        """Extract time-domain features"""
        features = {}

        features['mean'] = np.mean(signal)
        features['std'] = np.std(signal)
        features['rms'] = np.sqrt(np.mean(signal**2))
        features['peak'] = np.max(np.abs(signal))
        features['peak_to_peak'] = np.ptp(signal)
        features['crest_factor'] = features['peak'] / (features['rms'] + 1e-8)
        features['skewness'] = stats.skew(signal)
        features['kurtosis'] = stats.kurtosis(signal)
        features['variance'] = np.var(signal)

        return features

    @staticmethod
    def frequency_domain_features(signal, fs=1000):
        """Extract frequency-domain features using FFT"""
        features = {}

        N = len(signal)
        fft_vals = np.fft.fft(signal)
        fft_freq = np.fft.fftfreq(N, 1/fs)

        pos_mask = fft_freq > 0
        fft_freq = fft_freq[pos_mask]
        fft_mag = np.abs(fft_vals[pos_mask])

        # Avoid division errors
        if np.sum(fft_mag) == 0:
            fft_mag = fft_mag + 1e-8

        features['spectral_energy'] = np.sum(fft_mag**2)
        features['spectral_entropy'] = stats.entropy(fft_mag + 1e-12)
        features['peak_frequency'] = fft_freq[np.argmax(fft_mag)]
        features['mean_frequency'] = np.sum(fft_freq * fft_mag) / np.sum(fft_mag)

        # Frequency bands
        freq_bands = [(0, 50), (50, 100), (100, 200)]
        for (low, high) in freq_bands:
            mask = (fft_freq >= low) & (fft_freq < high)
            features[f'band_{low}_{high}_energy'] = np.sum(fft_mag[mask]**2)

        return features

    def extract_features(self, signal_x, signal_y, signal_z, fs=1000):
        """Extract all features from 3-axis data"""
        all_features = {}

        for axis, signal in zip(['x', 'y', 'z'], [signal_x, signal_y, signal_z]):

            time_feats = self.time_domain_features(signal)
            for key, val in time_feats.items():
                all_features[f'{axis}_{key}'] = val

            freq_feats = self.frequency_domain_features(signal, fs)
            for key, val in freq_feats.items():
                all_features[f'{axis}_{key}'] = val

        # Magnitude features
        magnitude = np.sqrt(signal_x**2 + signal_y**2 + signal_z**2)

        mag_time = self.time_domain_features(magnitude)
        mag_freq = self.frequency_domain_features(magnitude, fs)

        for key, val in mag_time.items():
            all_features[f'mag_{key}'] = val
        for key, val in mag_freq.items():
            all_features[f'mag_{key}'] = val

        return all_features


# ✅ TEST BLOCK (FIXED)
if __name__ == "__main__":

    extractor = FeatureExtractor()

    # Get first CSV file from raw folder
    files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.csv')]

    if not files:
        print("No CSV files found in data/raw/")
        exit()

    test_file = os.path.join(RAW_DATA_DIR, files[0])
    print("Using file:", test_file)

    df = pd.read_csv(test_file)

    # Check required columns
    required_cols = ['accX', 'accY', 'accZ']
    if not all(col in df.columns for col in required_cols):
        print("CSV missing required columns")
        exit()

    # Use first 1000 samples
    features = extractor.extract_features(
        df['accX'].values[:1000],
        df['accY'].values[:1000],
        df['accZ'].values[:1000]
    )

    print(f"Extracted {len(features)} features")
    print(features)