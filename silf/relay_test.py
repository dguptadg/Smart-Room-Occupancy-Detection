import serial
import time

esp32 = serial.Serial("COM3", 115200, timeout=2)

time.sleep(2)
esp32.reset_input_buffer()

print("Connected to ESP32")
print("Enter ON, OFF or EXIT")

try:
    while True:
        command = input("Enter command: ").strip().upper()

        if command == "EXIT":
            break

        if command not in ["ON", "OFF"]:
            print("Invalid command")
            continue

        esp32.write((command + "\n").encode())

        response = esp32.readline().decode().strip()

        if response:
            print("ESP32:", response)
        else:
            print("No acknowledgement received")

finally:
    esp32.close()
    print("Serial connection closed")