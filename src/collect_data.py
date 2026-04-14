import serial
import pandas as pd
from datetime import datetime
import time

def collect_data(port='COM3', duration=120, label='healthy'):
    ser = serial.Serial(port, 115200, timeout=1)
    time.sleep(2)
    
    print(f"\nCollecting {label} data for {duration}s...")
    
    data = []
    start = time.time()
    
    while (time.time() - start) < duration:
        if ser.in_waiting:
            try:
                line = ser.readline().decode('utf-8').strip()
                vals = line.split(',')
                
                if len(vals) == 3:
                    data.append({
                        'ax': float(vals[0]),
                        'ay': float(vals[1]),
                        'az': float(vals[2]),
                        'label': label
                    })
                    
                    if len(data) % 1000 == 0:
                        print(f"Samples: {len(data)}")
            except:
                continue
    
    ser.close()
    
    df = pd.DataFrame(data)
    filename = f"data/raw/{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(filename, index=False)
    
    print(f"Saved {len(df)} samples\n")
    return df

if __name__ == "__main__":
    PORT = 'COM3'  # Change for your system
    
    input("1. HEALTHY motor ready? Press Enter...")
    collect_data(PORT, 120, 'healthy')
    
    input("2. Add WEIGHT to shaft? Press Enter...")
    collect_data(PORT, 120, 'rotor_imbalance')
    
    print("Done! Next: python build_dataset.py")