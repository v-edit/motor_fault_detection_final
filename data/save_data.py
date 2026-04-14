import serial
import csv
import os
import numpy as np
import time

# -------------------------------
# SYNTHETIC GENERATOR
# -------------------------------
def generate_synthetic_data(writer, label, num_samples=2000):
    print(f"\nGenerating synthetic {label} data...\n")

    for i in range(num_samples):
        if label == "healthy":
            ax = int(np.random.normal(0, 300))
            ay = int(np.random.normal(0, 300))
            az = int(np.random.normal(16000, 300))

        elif label == "rotor_imbalance":
            t = i / 50.0
            ax = int(np.random.normal(0, 800) + 1500 * np.sin(t))
            ay = int(np.random.normal(0, 800) + 1500 * np.cos(t))
            az = int(np.random.normal(16000, 800))

        writer.writerow([ax, ay, az, label])


# -------------------------------
# USER MENU
# -------------------------------
print("\n" + "="*50)
print("MOTOR FAULT DATA COLLECTION")
print("="*50)
print("\nChoose mode:")
print("1. Real Data (ESP32)")
print("2. Synthetic Data")

mode = input("\nEnter 1 or 2: ")

if mode == "1":
    # REAL MODE
    try:
        ser = serial.Serial('COM7', 115200, timeout=1)
        time.sleep(2)
        print("\nConnected to ESP32 on COM7\n")
    except Exception as e:
        print("\nERROR: Could not connect to ESP32")
        print(e)
        exit()

    print("Choose label:")
    print("1. Healthy")
    print("2. Rotor Imbalance")

    choice = input("\nEnter 1 or 2: ")

    if choice == "1":
        label = "healthy"
    elif choice == "2":
        label = "rotor_imbalance"
    else:
        print("Invalid choice")
        exit()

    filename = f"data/raw/{label}.csv"

    os.makedirs("data/raw", exist_ok=True)

    print(f"\nCollecting REAL {label} data...")
    print("Press Ctrl+C to stop\n")

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["accX", "accY", "accZ", "label"])

        try:
            while True:
                line = ser.readline().decode(errors='ignore').strip()
                print("RAW:", line)

                values = line.split(",")

                if len(values) >= 3:
                    try:
                        ax = int(values[0])
                        ay = int(values[1])
                        az = int(values[2])

                        if ax == 0 and ay == 0 and az == 0:
                            continue

                        row = [ax, ay, az, label]
                        writer.writerow(row)
                        f.flush()

                        print("Saved:", row)

                    except:
                        continue

        except KeyboardInterrupt:
            print("\nStopped")
            ser.close()


elif mode == "2":
    # SYNTHETIC MODE
    os.makedirs("data/raw", exist_ok=True)

    for lbl in ["healthy", "rotor_imbalance"]:
        filename = f"data/raw/{lbl}.csv"

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["accX", "accY", "accZ", "label"])

            generate_synthetic_data(writer, lbl, 3000)

    print("\nSynthetic dataset created.")

else:
    print("Invalid input")