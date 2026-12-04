import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .preprocessing import FIELDS, read_csv
from .runtime import DEFAULT, OUTPUT_COLUMNS, ROOT, Predictor, predict_recordings
from .telemetry import run_serial


MODELS = ["forward_1", "forward_2", "forward_3", "forward_4", "all26_single"]


def smoke_test():
    raw, dropped = read_csv(ROOT / "examples" / "synthetic_sensor_log.csv", "synthetic")
    assert dropped == 0
    result = predict_recordings(raw, Predictor())
    expected = pd.read_csv(ROOT / "examples" / "expected_predictions.csv")
    np.testing.assert_array_equal(result.status.to_numpy(), expected.status.to_numpy())
    np.testing.assert_allclose(result.occupied_probability, expected.occupied_probability,
                               rtol=0, atol=3e-6, equal_nan=True)
    np.testing.assert_allclose(result.occupied, expected.occupied, rtol=0, atol=0, equal_nan=True)
    ready = result.status.eq("ready").sum()
    print(f"Self-test passed with {ready} ready endpoints and {len(result) - ready} unavailable endpoints.")


def main():
    parser = argparse.ArgumentParser(description="Project Silf TCN–MLP occupancy inference")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test", help="Run the bundled synthetic sensor example")
    csv_mode = commands.add_parser("csv", help="Score sensor recordings without occupancy labels")
    csv_mode.add_argument("--input", type=Path, required=True)
    csv_mode.add_argument("--output", type=Path, required=True)
    csv_mode.add_argument("--session", help="Name to use when the CSV has no session column")
    csv_mode.add_argument("--day-first", action="store_true", help="Read older dates as day-month-year")
    csv_mode.add_argument("--through", help="Optional known local collection cutoff (ISO timestamp)")
    serial_mode = commands.add_parser("serial", help="Read SILF telemetry from a USB serial port")
    serial_mode.add_argument("--port", required=True)
    serial_mode.add_argument("--baud", type=int, default=115200)
    serial_mode.add_argument("--session", default="room-test")
    serial_mode.add_argument("--raw-output", type=Path, required=True)
    serial_mode.add_argument("--output", type=Path, required=True)
    commands.add_parser("ports", help="List USB serial ports")
    for command in (csv_mode, serial_mode):
        command.add_argument("--model", choices=MODELS, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(4)

    if args.command == "ports":
        try:
            from serial.tools.list_ports import comports
        except ImportError:
            parser.error("USB mode needs pyserial. Install requirements.txt.")
        for port in comports():
            print(f"{port.device}\t{port.description}")
        return
    if args.command == "self-test":
        smoke_test()
        return

    try:
        if args.command == "csv":
            raw, dropped = read_csv(args.input, args.session or args.input.stem,
                                    day_first=args.day_first)
            through = pd.Timestamp(args.through) if args.through is not None else None
            if through is not None and (pd.isna(through) or through.tzinfo is not None
                                        or through < raw.timestamp.max()):
                raise ValueError("--through must be a local-room timestamp at or after the last sample")
            out = predict_recordings(raw, Predictor(args.model), through=through)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            out.to_csv(args.output, index=False, mode="x")
            print(f"Model {args.model}. Ready: {out.status.eq('ready').sum()}/{len(out)} "
                  f"closed post-warm-up bins with samples. Dropped input rows: {dropped}.")
            if not out.status.eq("ready").any():
                print("No occupancy decision yet. The model needs ten minutes of warm-up and "
                      "60 contiguous valid frames.")
            return

        if args.output.resolve() == args.raw_output.resolve():
            raise ValueError("Choose separate files for raw readings and predictions")
        for path in (args.output, args.raw_output):
            if path.exists():
                raise FileExistsError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        model = Predictor(args.model)
        with args.raw_output.open("x", encoding="utf-8", newline="") as raw_file, \
                args.output.open("x", encoding="utf-8", newline="") as out_file:
            raw_writer = csv.DictWriter(raw_file, ["session", "timestamp", *FIELDS])
            out_writer = csv.DictWriter(out_file, OUTPUT_COLUMNS)
            raw_writer.writeheader()
            out_writer.writeheader()

            def flush():
                raw_file.flush()
                out_file.flush()

            flush()
            run_serial(model, args.port, args.baud, args.session, raw_writer, out_writer, flush)
    except KeyboardInterrupt:
        print("\nRecording stopped. Output files are saved.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
