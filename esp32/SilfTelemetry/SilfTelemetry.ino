// Sensor-only USB telemetry for the project's ESP32 DevKit V1 / WROOM-32.
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_AHTX0.h>
#include <Adafruit_SGP30.h>

constexpr int SDA_PIN = 21;
constexpr int SCL_PIN = 22;
constexpr int CO2_RX = 16;  // ESP32 RX <- MH-Z19B TX
constexpr int CO2_TX = 17;  // ESP32 TX -> MH-Z19B RX
constexpr int PIR_PIN = 27;
constexpr uint32_t IAQ_PERIOD_MS = 1000;

Adafruit_AHTX0 aht;
Adafruit_SGP30 sgp;
HardwareSerial co2Serial(2);
uint32_t lastIAQ = 0;
unsigned int sampleNumber = 0;
bool i2cReady = false;

int readCO2() {
  constexpr uint8_t command[9] = {0xFF, 0x01, 0x86, 0, 0, 0, 0, 0, 0x79};
  uint8_t reply[9];
  while (co2Serial.available()) co2Serial.read();
  co2Serial.write(command, sizeof(command));
  if (co2Serial.readBytes(reinterpret_cast<char *>(reply), sizeof(reply)) != sizeof(reply)) {
    return -1;
  }
  if (reply[0] != 0xFF || reply[1] != 0x86) return -1;
  uint8_t sum = 0;
  for (int i = 1; i < 9; ++i) sum += reply[i];
  return sum == 0 ? 256 * reply[2] + reply[3] : -1;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIR_PIN, INPUT);
  Wire.begin(SDA_PIN, SCL_PIN);
  co2Serial.begin(9600, SERIAL_8N1, CO2_RX, CO2_TX);
  co2Serial.setTimeout(400);
  bool ahtReady = aht.begin(&Wire);
  bool sgpReady = sgp.begin(&Wire);
  i2cReady = ahtReady && sgpReady;
  if (!i2cReady) Serial.println("# Check AHT20/SGP30 wiring, then reset ESP32");
  lastIAQ = millis();
}

void loop() {
  if (!i2cReady) {
    delay(1000);
    return;
  }
  uint32_t now = millis();
  if (now - lastIAQ < IAQ_PERIOD_MS) {
    delay(2);
    return;
  }
  lastIAQ = now;
  // Run the SGP30 IAQ algorithm each second, emit combined readings every 3 s.
  bool airQualityReady = sgp.IAQmeasure();
  sampleNumber = (sampleNumber + 1) % 3;
  if (sampleNumber != 0 || !airQualityReady) return;

  sensors_event_t humidityEvent, tempEvent;
  if (!aht.getEvent(&humidityEvent, &tempEvent)) return;
  int co2 = readCO2();
  if (co2 < 300 || co2 > 10000) return;
  Serial.printf("SILF,%lu,%.2f,%u,%u,%d,%d\n",
                static_cast<unsigned long>(millis()), tempEvent.temperature,
                static_cast<unsigned int>(sgp.TVOC), static_cast<unsigned int>(sgp.eCO2),
                digitalRead(PIR_PIN) ? 1 : 0, co2);
}
