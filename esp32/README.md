# ESP32 telemetry setup

Use the existing logger for CSV replay if it already records the five inputs. For live USB mode, either add the telemetry line to the existing firmware or upload the included `SilfTelemetry/SilfTelemetry.ino` to a dedicated sensor-test ESP32. Uploading the sketch replaces the firmware on that board. It reads sensors and emits serial data only. The ML model runs on the separate Python host.

## Pin map

The sketch follows the project's ESP32 DevKit V1 / WROOM-32 UART wiring. Verify your physical assembly. If your logger already gets MH-Z19B readings over PWM, keep that acquisition path and use the same USB line format or CSV export below.

| Signal | ESP32 GPIO |
|---|---|
| AHT20 and SGP30 I²C SDA | 21 |
| AHT20 and SGP30 I²C SCL | 22 |
| MH-Z19B TX → ESP32 RX | 16 |
| MH-Z19B RX ← ESP32 TX | 17 |
| PIR output | 27 |

Use the existing sensor power and common ground arrangement from the project schematic. Test with the sensor assembly and USB only, with appliance and relay loads disconnected.

## Arduino IDE

1. Select the installed Espressif ESP32 board package and the matching DevKit board, commonly **DOIT ESP32 DEVKIT V1**.
2. Install **Adafruit AHTX0** and **Adafruit SGP30** via Library Manager and let it install their dependencies. Upload the included sketch.
3. The USB baud rate is 115200. The sketch calls the SGP30 IAQ command every second and emits a combined sample roughly every three seconds. The MH-Z19B UART uses 9600 baud and the read-only concentration command.
4. You can check that one or more `SILF` lines appear in Serial Monitor. Close Serial Monitor, then launch the Python serial command from the main README.

The optional sketch is provided as source for the documented pin map. Verify its library versions and your board in Arduino IDE. This package's host software was tested with sensor-shaped data and the archived recordings. Physical sensor, USB driver and enclosure behavior require the bench test.

## Line format for existing firmware

Emit one ASCII line per combined sample at approximately three-second intervals.

```text
SILF,<uptime_ms>,<temperature_C>,<TVOC_ppb>,<eCO2_ppm>,<PIR_0_or_1>,<direct_CO2_ppm>
SILF,198000,25.97,83,400,0,839
```

Terminate each line with a newline. An Arduino logger can emit it with this call after checking that all sensors read successfully.

```cpp
Serial.printf("SILF,%lu,%.2f,%u,%u,%d,%d\n",
              static_cast<unsigned long>(millis()), temperatureC,
              static_cast<unsigned>(tvocPpb), static_cast<unsigned>(eco2Ppm),
              pir ? 1 : 0, directCo2Ppm);
```

Host arrival time drives the model clock. Increasing ESP32 uptime helps the host discard duplicate lines and detects a board restart. After a restart the host starts a fresh session and warm-up. Avoid USB buffering or batch transmission for live timing. If existing firmware already captures sample-level timestamps reliably, CSV replay retains those acquisition times.

Hardware references: [Espressif Serial API](https://docs.espressif.com/projects/arduino-esp32/en/latest/api/serial.html), [Adafruit AHTX0](https://github.com/adafruit/Adafruit_AHTX0), [Adafruit SGP30](https://github.com/adafruit/Adafruit_SGP30), [Winsen MH-Z19B manual](https://www.winsen-sensor.com/d/files/infrared-gas-sensor/mh-z19b-co2-ver1_0.pdf).
