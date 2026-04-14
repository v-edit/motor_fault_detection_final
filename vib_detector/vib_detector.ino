#include <Wire.h>

const int MPU_ADDR = 0x68;

int16_t accX, accY, accZ;
float vibration;
float baseline = 0;
String status;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);

  Serial.println("Calibrating... Keep motor OFF");

  // Take multiple readings to get baseline
  for (int i = 0; i < 100; i++) {
    readMPU();
    float raw = sqrt(accX * accX + accY * accY + accZ * accZ);
    baseline += raw;
    delay(20);
  }

  baseline = baseline / 100.0;

  Serial.print("Baseline: ");
  Serial.println(baseline);
  Serial.println("System Started");
}

void loop() {

  readMPU();

  float raw = sqrt(accX * accX + accY * accY + accZ * accZ);

  // Subtract baseline
  vibration = abs(raw - baseline);

  // Improved thresholds
  if (vibration < 200)
    status = "LOW";
  else if (vibration < 1000)
    status = "MED";
  else
    status = "HIGH";

  Serial.print("Vibration: ");
  Serial.print((int)vibration);
  Serial.print("  Status: ");
  Serial.println(status);

  delay(200);
}

// Function to read MPU6050
void readMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 6, true);

  accX = Wire.read() << 8 | Wire.read();
  accY = Wire.read() << 8 | Wire.read();
  accZ = Wire.read() << 8 | Wire.read();
}