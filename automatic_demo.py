"""Automatic LED demo using the existing trained ensemble and serial protocol.
Put this file beside live_ml_relay.py. Fast start is experimental, not the
validated research inference protocol. Use --strict for original warm-up.
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from live_ml_relay import LiveSession, BAUD
from silf.preprocessing import FIELDS, FRAME, HISTORY, aggregate
from silf.runtime import DEFAULT, OUTPUT_COLUMNS, Predictor, output_row
from silf.telemetry import FrameStream, parse_line


class FastFrameStream:
    """Use actual 30 s bins; explicitly pad missing initial history."""
    def __init__(self, model, session):
        self.model, self.session = model, session
        self.bin = None
        self.pending, self.segment = [], []

    def receive(self, timestamp, sample):
        if self.bin is None:
            self.bin = timestamp.floor('30s')
        rows = self.advance(timestamp)
        self.pending.append({'timestamp': timestamp, **sample})
        return rows

    def advance(self, timestamp):
        if self.bin is None or timestamp < self.bin + FRAME:
            return []
        closed = self.bin
        self.bin = timestamp.floor('30s')
        samples, self.pending = self.pending, []
        if self.bin > closed + FRAME or len(samples) < 3:
            self.segment.clear()
            status = 'stream_gap' if self.bin > closed + FRAME else 'insufficient_samples'
            return [output_row(self.session, closed, len(samples), 0, status, self.model)]
        frame = aggregate(pd.DataFrame(samples)).iloc[0].to_dict()
        if self.segment and self.segment[-1]['frame_start'] + FRAME != closed:
            self.segment.clear()
        self.segment.append(frame)
        n = len(self.segment)
        # The missing past is NOT measured: assume constant initial gas and
        # temperature, and no preceding motion. Keep actual data unchanged.
        pad = max(0, HISTORY - n)
        first = self.segment[0]
        prefix = [dict(first, frame_start=first['frame_start'] - k * FRAME,
                       motion_frac=0.0, motion_any=0.0)
                  for k in range(pad, 0, -1)]
        table = pd.DataFrame(prefix + self.segment)
        p = self.model.scores(table, np.array([len(table) - 1]))[0]
        status = ('fast_start_padded' if pad else 'fast_start_live_history')
        if not np.isfinite(p):
            return [output_row(self.session, closed, len(samples), n, 'invalid_features', self.model)]
        return [output_row(self.session, closed, len(samples), n, status, self.model, float(p))]


class AutoSession(LiveSession):
    def __init__(self, model, session, raw, predictions, events, flush, strict, vacancy_seconds):
        super().__init__(model, session, raw, predictions, events, flush)
        self.strict = strict
        self.vacancy_seconds = vacancy_seconds
        self.stream = self.new_stream()
        self.last_motion = None
        self.last_prediction = None
        self.probability = None
        self.vacant_since = None
        self.last_command = float('-inf')

    def new_stream(self):
        cls = FrameStream if self.strict else FastFrameStream
        return cls(self.model, f'{self.session}-{self.boot}')

    def reset(self, reason):
        self.boot += 1
        self.stream = self.new_stream()
        self.previous_tick = None
        self.pending = None
        self.relay_state = 'UNKNOWN'
        self.last_motion = self.last_prediction = self.probability = self.vacant_since = None
        self.last_command = float('-inf')
        self.event('RESET', reason + '. History and decision timer reset.')

    def write_predictions(self, records):
        for row in records:
            self.predictions.writerow(row)
            p = row['occupied_probability']
            now = time.monotonic()
            if p is None:
                self.probability = self.last_prediction = self.vacant_since = None
                print(f'[ML] {row["status"]} ({row["contiguous_frames"]}/60)', flush=True)
                continue
            if self.last_prediction is not None and now - self.last_prediction > 45:
                self.vacant_since = None
            self.probability, self.last_prediction = float(p), now
            label = 'OCCUPIED' if p >= self.model.threshold else 'VACANT'
            if label == 'OCCUPIED' or (self.last_motion is not None and now - self.last_motion < self.vacancy_seconds):
                self.vacant_since = None
            elif self.vacant_since is None:
                self.vacant_since = now
            pad = max(0, HISTORY - row['contiguous_frames']) if not self.strict else 0
            print(f'[ML {row["available_at"]}] {label} p={p:.4f} | '
                  f'{row["status"]} | real_frames={row["contiguous_frames"]} padded={pad}', flush=True)
        if records:
            self.flush()

    def process_line(self, raw, now):
        packet = parse_line(raw)
        old_tick, old_boot = self.previous_tick, self.boot
        super().process_line(raw, now)
        if packet is not None and (packet[0] != old_tick or self.boot != old_boot):
            if packet[1]['motion'] == 1:
                self.last_motion = time.monotonic()
                self.vacant_since = None

    def decision(self, now):
        # Hold last acknowledged state on missing telemetry or unknown predictions.
        if self.previous_tick is None or now - self.last_valid > 15:
            self.vacant_since = None
            return None
        if self.last_motion is not None and now - self.last_motion < self.vacancy_seconds:
            self.vacant_since = None
            return 'ON', 'recent live PIR motion'
        if self.last_prediction is None or now - self.last_prediction > 45:
            self.vacant_since = None
            return None
        if self.probability >= self.model.threshold:
            self.vacant_since = None
            return 'ON', 'ML predicts occupied'
        if self.vacant_since is not None and now - self.vacant_since >= self.vacancy_seconds:
            return 'OFF', 'sustained ML vacancy and no recent motion'
        return None


def run(connection, live):
    print('Automatic mode. No ON/OFF typing required. Press Ctrl+C to stop.', flush=True)
    try:
        while True:
            live.read_once(connection)
            now = time.monotonic()
            decision = live.decision(now)
            if decision and live.pending is None and now - live.last_command >= 4:
                command, reason = decision
                if command != live.relay_state:
                    live.event('AUTO_DECISION', f'{command}: {reason}')
                    live.send(connection, command)
                    live.last_command = now
    except KeyboardInterrupt:
        print('\nStopping automatic mode.', flush=True)
    finally:
        try:
            while live.pending is not None:
                live.read_once(connection)
            live.send(connection, 'OFF')
            while live.pending is not None:
                live.read_once(connection)
            if live.relay_state != 'OFF':
                print('[WARNING] Shutdown OFF not confirmed; check physical LED.', flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            print(f'[WARNING] Shutdown OFF not confirmed: {exc}. Check physical LED.', flush=True)


def main():
    import serial
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM3')
    parser.add_argument('--vacancy-seconds', type=int, default=60)
    parser.add_argument('--strict', action='store_true', help='Use original 10 min warm-up and 60 real frames')
    args = parser.parse_args()
    if args.vacancy_seconds < 30:
        parser.error('vacancy delay must be at least 30 seconds')
    torch.set_num_threads(4)
    model = Predictor(DEFAULT)
    print(f'Model: {model.name} | threshold={model.threshold} | vacancy delay={args.vacancy_seconds}s', flush=True)
    print('STRICT: original inference history' if args.strict else
          'FAST START DEMO: artificial initial history; early predictions unvalidated. Sensors must be stabilized.', flush=True)
    output = Path(__file__).resolve().parent / 'output'
    output.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    paths = [output / f'{name}_{stamp}.csv' for name in ('demo_readings', 'demo_predictions', 'demo_relay_events')]
    with paths[0].open('x', newline='', encoding='utf-8') as raw_file, \
         paths[1].open('x', newline='', encoding='utf-8') as pred_file, \
         paths[2].open('x', newline='', encoding='utf-8') as event_file:
        raw = csv.DictWriter(raw_file, ['session', 'timestamp', *FIELDS])
        pred = csv.DictWriter(pred_file, OUTPUT_COLUMNS)
        events = csv.DictWriter(event_file, ['timestamp', 'session', 'event', 'detail', 'acknowledged_state'])
        for writer in (raw, pred, events):
            writer.writeheader()
        def flush():
            for file in (raw_file, pred_file, event_file):
                file.flush()
        flush()
        live = AutoSession(model, 'room1', raw, pred, events, flush, args.strict, args.vacancy_seconds)
        try:
            with serial.Serial(args.port, BAUD, timeout=.25, write_timeout=2) as connection:
                run(connection, live)
        except (serial.SerialException, OSError) as exc:
            print(f'[ERROR] {exc}. Check physical LED.', flush=True)
        finally:
            print('CSV logs saved:', *paths, sep='\n', flush=True)


if __name__ == '__main__':
    main()
