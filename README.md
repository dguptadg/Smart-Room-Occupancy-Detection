# Project Silf TCN–MLP hardware test kit

The ESP32 acquires the sensor readings. A separate computer runs the trained occupancy model on its CPU. Start with the included synthetic CSV, then run an existing sensor recording or connect the ESP32 over USB.

## 1. Set up the receiving computer

Extract the full ZIP. Open a terminal in the extracted `Project_Silf_TCN_MLP` folder. Use 64-bit Python 3.12. Setup downloads the pinned packages into a local virtual environment and runs a self-test.

**Windows PowerShell**

```powershell
py -3.12 setup_env.py
.\.venv\Scripts\python.exe -m silf self-test
```

**macOS or Linux**

```bash
python3.12 setup_env.py
./.venv/bin/python -m silf self-test
```

The tested host was Windows x64. Other hosts need compatible Python, PyTorch and USB serial support. For a different device architecture, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to check wheel availability. After installation, inference can run offline.

## 2. Run a sample or recorded CSV

```powershell
.\.venv\Scripts\python.exe -m silf csv --input examples/synthetic_sensor_log.csv --output output/sample_predictions.csv
```

On macOS or Linux, substitute `./.venv/bin/python` for the Windows executable. The example is synthetic and exercises readiness and a gap reset. It should produce nine ready predictions. It provides no accuracy measurement.

For your team's logger export, replace the input path with your CSV. The package accepts the following logger and canonical headers, with surrounding spaces and case ignored.

| Logger header | Canonical header | Meaning |
|---|---|---|
| Timestamp | timestamp | Local room time with seconds, e.g. `2026-11-25 14:00:03` |
| Temperature | temp | AHT20 temperature in °C |
| TVOC | tvoc | SGP30 total VOC in ppb |
| eCO2 | eco2 | SGP30 equivalent CO₂ in ppm |
| PIR | motion | PIR reading, 0 or 1 |
| CO2 | co2 | MH-Z19B direct CO₂ in ppm |

Use a `session` column for multiple recordings in one file or `--session` to assign a name to a single recording. Extra fields, including `Target`, are ignored. Older day-first date formats can be read with `--day-first`. Use original sample-resolution timestamps. The portable test runner rejects predominantly repeated timestamps instead of inventing within-minute arrival times. Provide `--through "2026-11-25 15:00:00"` only when you independently know collection remained open until that local time. Otherwise the last open frame is held back. Choose a new output path for each run.

## 3. Test the sensor hardware over USB

Use the [ESP32 setup and pin map](esp32/README.md) for either the existing firmware or the included sensor-only sketch. Close Arduino Serial Monitor before opening the port from Python. Synchronize the receiving computer to the local room clock because time of day is a feature.

```powershell
.\.venv\Scripts\python.exe -m silf ports
.\.venv\Scripts\python.exe -m silf serial --port COM5 --session room1 --raw-output output/room1-readings.csv --output output/room1-predictions.csv
```

Replace `COM5` with the listed port. Linux and macOS commonly use a `/dev/ttyUSB…`, `/dev/ttyACM…` or `/dev/cu.…` name. The serial command logs samples using host reception time and prints a status for each completed interval after the first valid message. Press Ctrl+C to close the connection. The raw log can be replayed using the CSV command.

Plan for about **40 minutes** from the first valid reading to the first ready prediction. The runner excludes the first ten minutes, bins readings into nominal 30-second frames, requires at least three valid samples per frame and waits for 60 contiguous valid frames. A gap resets feature history. An unavailable row has blank probability and class. On a ready row, a probability of 0.5 or greater means occupied, and a lower probability means vacant. The model publishes classification for inspection during the test. Live scores depend on actual sensor setup and collection conditions.

## Model files and verification

| CLI model | Included weights | Source |
|---|---|---|
| `forward_4` (default) | Three fixed-seed TCN–MLP members | Earlier recordings 1–23. The project's frozen candidate for a new hardware test. |
| `forward_1`, `forward_2`, `forward_3` | Three members per chronological fold | Earlier sources for each benchmark fold. |
| `all26_single` | One TCN–MLP member | Separate checkpoint refitted on all 26 recordings. Its new-device accuracy is unmeasured. |

Each member contains 22,721 learned parameters and its own frozen normalization arrays. The runtime loads the included NumPy tensor files with pickling disabled. The model uses 20 frames with 12 channels and a 36-feature endpoint snapshot. The ensembles average the three sigmoid probabilities in float64. The feature and model source are in `silf/`. Select a different model by adding `--model` to either inference command.

The paper's **91.70% balanced accuracy** comes from pooling held-out predictions from all four folds on 9,631 common windows. The package was compared with archived predictions across those folds. See `verification.json` for the counts and probability error. The USB hardware instructions describe a test path. The bench run on an actual target device remains to be done.
