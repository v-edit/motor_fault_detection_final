import serial

ser = serial.Serial('COM7', 115200)

while True:
    line = ser.readline().decode().strip()
    print(line)