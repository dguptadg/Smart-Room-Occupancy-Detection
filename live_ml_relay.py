"""Phase 3: live occupancy inference and manual relay control (no automation)."""
import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from silf.preprocessing import FIELDS
from silf.runtime import DEFAULT, OUTPUT_COLUMNS, Predictor
from silf.telemetry import FrameStream, parse_line

PORT = 'COM3'
BAUD = 115200
MAX_LINE = 512
ACK_TIMEOUT = 3.0


def keyboard(commands):
    while True:
        try:
            command = input('> ').strip().upper()
        except (EOFError, KeyboardInterrupt):
            command = 'EXIT'
        if command in ('ON', 'OFF', 'EXIT'):
            commands.put(command)
            if command == 'EXIT':
                return
        else:
            print('Enter ON, OFF or EXIT.', flush=True)


class LiveSession:
    def __init__(self, model, session, raw, predictions, events, flush):
        self.model = model
        self.session = session
        self.raw = raw
        self.predictions = predictions
        self.events = events
        self.flush = flush
        self.boot = 1
        self.stream = FrameStream(model, f'{session}-{self.boot}')
        self.previous_tick = None
        self.previous_time = None
        self.buffer = b''
        self.discard = False
        self.pending = None
        self.relay_state = 'UNKNOWN'
        self.last_valid = time.monotonic()
        self.last_warning = self.last_valid

    def event(self, event, detail):
        self.events.writerow({'timestamp': datetime.now(), 'session': self.stream.session,
                              'event': event, 'detail': detail,
                              'acknowledged_state': self.relay_state})
        self.flush()
        print(f'[{event}] {detail}', flush=True)

    def reset(self, reason):
        self.boot += 1
        self.stream = FrameStream(self.model, f'{self.session}-{self.boot}')
        self.previous_tick = None
        self.relay_state = 'UNKNOWN'
        if self.pending is not None:
            self.pending = None
        self.event('RESET', reason + '. Starting a new warm-up.')

    def write_predictions(self, records):
        for row in records:
            self.predictions.writerow(row)
            p = row['occupied_probability']
            if p is None:
                msg = f'{row["status"]} ({row["contiguous_frames"]}/60)'
            else:
                label = 'OCCUPIED' if row['occupied'] else 'VACANT'
                msg = f'{label} p={p:.4f}'
            print(f'[ML {row["available_at"]}] {msg}', flush=True)
        if records:
            self.flush()

    def send(self, connection, command):
        if self.pending is not None:
            raise RuntimeError('Only one command may be outstanding')
        connection.write((command + '\n').encode('ascii'))
        self.pending = (command, time.monotonic() + ACK_TIMEOUT)
        self.event('COMMAND', command)

    def check_timeout(self):
        if self.pending and time.monotonic() >= self.pending[1]:
            command = self.pending[0]
            self.pending = None
            self.relay_state = 'UNKNOWN'
            self.event('TIMEOUT', f'No matching acknowledgement for {command}; check physical LED')

    def read_once(self, connection):
        chunk = connection.read_until(b'\n', MAX_LINE)
        now = pd.Timestamp(datetime.now())
        if self.previous_time is not None and now < self.previous_time:
            self.reset('Host clock moved backwards')
        self.previous_time = now
        self.check_timeout()
        if chunk:
            ended = chunk.endswith(b'\n')
            if self.discard:
                self.discard = not ended
            else:
                self.buffer += chunk
                if len(self.buffer) > MAX_LINE or (len(self.buffer) == MAX_LINE and not ended):
                    self.buffer = b''
                    self.discard = not ended
                    self.event('WARNING', 'Oversized serial message discarded')
                elif ended:
                    raw, self.buffer = self.buffer, b''
                    self.process_line(raw, now)
        self.write_predictions(self.stream.advance(now))
        current = time.monotonic()
        if current - self.last_valid >= 15 and current - self.last_warning >= 15:
            self.last_warning = current
            self.event('WARNING', 'No valid sensor reading for at least 15 seconds')

    def process_line(self, raw, now):
        line = raw.decode('ascii', errors='replace').strip()
        if line in ('LED ON', 'LED OFF'):
            state = line.split()[1]
            if self.pending and self.pending[0] == state:
                self.pending = None
                self.relay_state = state
                self.event('ACK', line)
            else:
                self.event('UNMATCHED_ACK', line)
            return
        if line == 'System Ready':
            if self.previous_tick is not None or self.pending is not None:
                self.reset('ESP32 reported startup')
            else:
                self.relay_state = 'UNKNOWN'
            self.event('SYSTEM', line)
            return
        packet = parse_line(raw)
        if packet is None:
            if line:
                self.event('WARNING' if line.startswith('SILF,') else 'SYSTEM', line)
            return
        tick, sample = packet
        if self.previous_tick is not None and tick < self.previous_tick:
            self.reset('ESP32 uptime restarted or wrapped')
        if tick == self.previous_tick:
            return
        self.previous_tick = tick
        self.last_valid = time.monotonic()
        self.raw.writerow({'session': self.stream.session, 'timestamp': now, **sample})
        self.write_predictions(self.stream.receive(now, sample))
        self.flush()
        print(f'[SENSOR {now:%H:%M:%S}] Temp={sample["temp"]:.2f} C | '
              f'TVOC={sample["tvoc"]:g} ppb | eCO2={sample["eco2"]:g} ppm | '
              f'PIR={sample["motion"]:g} | CO2={sample["co2"]:g} ppm', flush=True)


def run(connection, live, commands):
    print('Connected. Type ON, OFF or EXIT and press Enter.', flush=True)
    try:
        while True:
            live.read_once(connection)
            if live.pending is None:
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    continue
                if command == 'EXIT':
                    break
                live.send(connection, command)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            # Finish any outstanding request before sending shutdown OFF.
            while live.pending is not None:
                live.read_once(connection)
            live.send(connection, 'OFF')
            while live.pending is not None:
                live.read_once(connection)
            if live.relay_state != 'OFF':
                print('[WARNING] Shutdown OFF not confirmed. Check physical LED.', flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            print(f'[WARNING] Shutdown OFF not confirmed: {exc}. Check physical LED.', flush=True)


def main():
    import serial
    torch.set_num_threads(4)
    model = Predictor(DEFAULT)
    output = Path(__file__).resolve().parent / 'output'
    output.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    paths = [output / f'{name}_{stamp}.csv' for name in ('integrated_readings', 'integrated_predictions', 'relay_events')]
    print('\n'.join(str(p) for p in paths), flush=True)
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
        live = LiveSession(model, 'room1', raw, pred, events, flush)
        commands = queue.Queue()
        try:
            with serial.Serial(PORT, BAUD, timeout=.25, write_timeout=2) as connection:
                threading.Thread(target=keyboard, args=(commands,), daemon=True).start()
                run(connection, live, commands)
        except (serial.SerialException, OSError) as exc:
            print(f'[ERROR] {exc}. Check physical LED.', flush=True)
        finally:
            print('Serial program ended. CSV files saved.', flush=True)


if __name__ == '__main__':
    main()
