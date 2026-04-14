#include <Wire.h>

const int MPU_ADDR = 0x68;

int16_t accX, accY, accZ;

// Filter variables
float ax = 0, ay = 0, az = 0;
float prev_ax = 0, prev_ay = 0, prev_az = 0;
float hp_ax = 0, hp_ay = 0, hp_az = 0;

float alpha = 0.9;   // high-pass filter factor (0.8–0.98 works well)

float vibration;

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

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);
}

void loop() {

  readMPU();

  // Convert to float
  ax = accX;
  ay = accY;
  az = accZ;

  // High-pass filter (removes gravity)
  hp_ax = alpha * (hp_ax + ax - prev_ax);
  hp_ay = alpha * (hp_ay + ay - prev_ay);
  hp_az = alpha * (hp_az + az - prev_az);

  // Store previous values
  prev_ax = ax;
  prev_ay = ay;
  prev_az = az;

  // Calculate vibration magnitude (only dynamic motion)
  vibration = sqrt(hp_ax * hp_ax + hp_ay * hp_ay + hp_az * hp_az);

  // Send clean ML-ready data
  Serial.print((int)hp_ax);
  Serial.print(",");
  Serial.print((int)hp_ay);
  Serial.print(",");
  Serial.print((int)hp_az);
  Serial.print(",");
  Serial.println((int)vibration);

  delay(50);
}
