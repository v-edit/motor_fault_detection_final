import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# PATHS
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PLOT_DIR = os.path.join(BASE_DIR, 'data', 'plots')

os.makedirs(PLOT_DIR, exist_ok=True)

# -------------------------------
# PARAMETERS
# -------------------------------
FS = 100  # Sampling frequency (Hz) — adjust if needed

# -------------------------------
# PROCESSING FUNCTIONS
# -------------------------------
def moving_average(signal, window=10):
    return np.convolve(signal, np.ones(window)/window, mode='same')

def normalize(signal):
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

# -------------------------------
# FFT FUNCTION
# -------------------------------
def compute_fft(signal):
    N = len(signal)
    fft_vals = np.fft.fft(signal)
    fft_vals = np.abs(fft_vals) / N

    freqs = np.fft.fftfreq(N, d=1/FS)

    # keep only positive frequencies
    mask = freqs >= 0
    return freqs[mask], fft_vals[mask]

# -------------------------------
# PLOT FUNCTION
# -------------------------------
def plot_signals(file_path):
    print(f"\nProcessing: {file_path}")

    if os.path.getsize(file_path) == 0:
        print("Skipped (empty file)")
        return

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print("Skipped:", e)
        return

    if not all(col in df.columns for col in ['accX', 'accY', 'accZ']):
        print("Skipped (missing columns)")
        return

    if len(df) < 50:
        print("Skipped (not enough data)")
        return

    ax = df['accX'].values
    ay = df['accY'].values
    az = df['accZ'].values

    samples = np.arange(len(ax))
    time = samples / FS

    # -------------------------------
    # PROCESS
    # -------------------------------
    ax_f = moving_average(ax)
    ay_f = moving_average(ay)
    az_f = moving_average(az)

    ax_n = normalize(ax_f)
    ay_n = normalize(ay_f)
    az_n = normalize(az_f)

    # -------------------------------
    # FFT (use magnitude of 3 axes)
    # -------------------------------
    magnitude = np.sqrt(ax_n**2 + ay_n**2 + az_n**2)
    freqs, fft_vals = compute_fft(magnitude)

    # -------------------------------
    # RAW PLOT
    # -------------------------------
    plt.figure()
    plt.plot(time, ax, label='accX')
    plt.plot(time, ay, label='accY')
    plt.plot(time, az, label='accZ')

    plt.title(f'RAW SIGNAL - {os.path.basename(file_path)}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Acceleration (Raw Units)')
    plt.legend()

    plt.savefig(os.path.join(PLOT_DIR, os.path.basename(file_path).replace('.csv', '_raw.png')))
    plt.close()

    # -------------------------------
    # PROCESSED PLOT
    # -------------------------------
    plt.figure()
    plt.plot(time, ax_n, label='ax_norm')
    plt.plot(time, ay_n, label='ay_norm')
    plt.plot(time, az_n, label='az_norm')

    plt.title(f'PROCESSED SIGNAL - {os.path.basename(file_path)}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Normalized Acceleration')
    plt.legend()

    plt.savefig(os.path.join(PLOT_DIR, os.path.basename(file_path).replace('.csv', '_processed.png')))
    plt.close()

    # -------------------------------
    # FFT PLOT
    # -------------------------------
    plt.figure()
    plt.plot(freqs, fft_vals)

    plt.title(f'FFT (Frequency Spectrum) - {os.path.basename(file_path)}')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')

    plt.xlim(0, 50)  # focus on useful range

    plt.savefig(os.path.join(PLOT_DIR, os.path.basename(file_path).replace('.csv', '_fft.png')))
    plt.close()

    print("Saved plots (raw, processed, FFT)")


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    files = [f for f in os.listdir(RAW_DIR) if f.endswith('.csv')]

    if not files:
        print("No CSV files found")
        exit()

    for file in files:
        plot_signals(os.path.join(RAW_DIR, file))