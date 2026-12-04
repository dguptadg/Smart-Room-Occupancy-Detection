"""USB telemetry parsing and completed-frame scoring."""
from datetime import datetime

import numpy as np
import pandas as pd

from .preprocessing import FIELDS, FRAME, HISTORY, WARMUP, aggregate, valid_values
from .runtime import output_row


def parse_line(line):
    fields = line.decode("ascii", errors="replace").strip().split(",")
    if fields[0] != "SILF" or len(fields) != 7:
        return None
    try:
        uptime = int(fields[1])
        temp, tvoc, eco2, motion, co2 = map(float, fields[2:])
    except ValueError:
        return None
    values = (co2, temp, tvoc, motion, eco2)
    if not 0 <= uptime <= 0xFFFFFFFF or not valid_values(values):
        return None
    return uptime, dict(zip(FIELDS, values))


class FrameStream:
    """A room-clock stream with the same features as CSV replay."""
    def __init__(self, model, session):
        self.model = model
        self.session = session
        self.pending = []
        self.segment = []
        self.first = None
        self.bin = None

    def advance(self, timestamp):
        if self.bin is None or timestamp < self.bin + FRAME:
            return []
        closed = self.bin
        self.bin = timestamp.floor("30s")
        samples, self.pending = self.pending, []
        result = []
        if closed + FRAME <= self.first + WARMUP:
            status, count = "warmup", 0
        elif len(samples) < 3:
            self.segment.clear()
            status, count = "insufficient_samples", len(samples)
        else:
            frame = aggregate(pd.DataFrame(samples)).iloc[0].to_dict()
            if self.segment and self.segment[-1]["frame_start"] + FRAME != closed:
                self.segment.clear()
            self.segment.append(frame)
            status, count = "building_history", len(samples)
            if len(self.segment) >= HISTORY:
                score = self.model.scores(pd.DataFrame(self.segment), np.array([len(self.segment) - 1]))[0]
                status = "ready" if np.isfinite(score) else "invalid_features"
                if status == "ready":
                    result.append(output_row(self.session, closed, count, len(self.segment),
                                             status, self.model, float(score)))
        if not result:
            result.append(output_row(self.session, closed, count, len(self.segment), status, self.model))
        if self.bin > closed + FRAME:
            self.segment.clear()
            result.append(output_row(self.session, self.bin - FRAME, 0, 0,
                                     "stream_gap", self.model))
        return result

    def receive(self, timestamp, sample):
        if self.first is None:
            self.first = timestamp
            self.bin = timestamp.floor("30s")
        output = self.advance(timestamp)
        if timestamp >= self.first + WARMUP:
            self.pending.append({"timestamp": timestamp, **sample})
        return output


def run_serial(model, port, baud, session, raw_writer, prediction_writer, flush):
    try:
        import serial
    except ImportError as exc:
        raise ValueError("USB mode needs pyserial. Install requirements.txt.") from exc

    def write_predictions(records):
        for row in records:
            prediction_writer.writerow(row)
            value = row["occupied_probability"]
            if value is None:
                print(f'{row["available_at"]}  {row["status"]} ({row["contiguous_frames"]}/60)', flush=True)
            else:
                label = "occupied" if row["occupied"] else "vacant"
                print(f'{row["available_at"]}  {label}  p={value:.4f}', flush=True)
        if records:
            flush()

    boot = 1
    processor = FrameStream(model, f"{session}-{boot}")
    previous_tick = previous_time = None
    line_buffer = b""
    with serial.Serial(port, baud, timeout=.25) as connection:
        print(f"Listening on {port} at {baud} baud. Waiting for SILF telemetry.", flush=True)
        while True:
            chunk = connection.read_until(b"\n", 512)
            now = pd.Timestamp(datetime.now())
            if previous_time is not None and now < previous_time:
                boot += 1
                processor = FrameStream(model, f"{session}-{boot}")
                previous_tick = None
                print("Host clock moved backwards. Restarting warm-up.", flush=True)
            previous_time = now
            write_predictions(processor.advance(now))
            if not chunk:
                continue
            line_buffer += chunk
            if not chunk.endswith(b"\n"):
                if len(line_buffer) >= 512:
                    line_buffer = b""
                continue
            packet, line_buffer = parse_line(line_buffer), b""
            if packet is None:
                continue
            ticks, sample = packet
            if previous_tick is not None and ticks < previous_tick:
                boot += 1
                processor = FrameStream(model, f"{session}-{boot}")
                print("ESP32 uptime restarted. Restarting warm-up.", flush=True)
            if ticks == previous_tick:
                continue
            previous_tick = ticks
            raw_writer.writerow({"session": processor.session, "timestamp": now, **sample})
            write_predictions(processor.receive(now, sample))
            flush()
