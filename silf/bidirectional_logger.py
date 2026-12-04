"""Phase 3B: single-port sensor recording and manual relay control."""
import csv
from pathlib import Path
import math
import queue
import threading
import time
from datetime import datetime

import serial

PORT = 'COM3'
BAUD = 115200
MAX_LINE = 512


def parse_sensor(line):
    fields = line.split(',')
    if len(fields) != 7 or fields[0] != 'SILF':
        return None
    try:
        uptime = int(fields[1])
        temp, tvoc, eco2, motion, co2 = map(float, fields[2:])
    except ValueError:
        return None
    if not (0 <= uptime <= 0xFFFFFFFF
            and all(math.isfinite(v) for v in (temp, tvoc, eco2, motion, co2))
            and 0 <= temp <= 60 and tvoc >= 0 and eco2 >= 0
            and motion in (0, 1) and 300 <= co2 <= 10000):
        return None
    return uptime, temp, tvoc, eco2, int(motion), co2


def read_serial(connection, stop, acknowledgements, writer, log_file):
    buffer = b''
    discard = False
    previous_tick = None
    previous_time = None
    session = 1
    try:
        while not stop.is_set():
            chunk = connection.read_until(b'\n', MAX_LINE)
            if not chunk:
                continue
            ended = chunk.endswith(b'\n')
            if discard:
                discard = not ended
                continue
            buffer += chunk
            if len(buffer) > MAX_LINE:
                buffer = b''
                discard = not ended
                continue
            if not ended:
                continue
            raw, buffer = buffer, b''
            try:
                line = raw.decode('ascii').strip()
            except UnicodeDecodeError:
                print('[WARNING] Invalid serial bytes', flush=True)
                continue
            if line.startswith('SILF,'):
                data = parse_sensor(line)
                if data is None:
                    print('[WARNING] Invalid sensor packet', flush=True)
                    continue
                tick, temp, tvoc, eco2, motion, co2 = data
                now = datetime.now()
                if (previous_tick is not None and tick < previous_tick) or (
                    previous_time is not None and now < previous_time
                ):
                    session += 1
                    previous_tick = None
                    print('[SYSTEM] Uptime or host clock reset; new recording session', flush=True)
                if tick == previous_tick:
                    continue
                previous_tick = tick
                previous_time = now
                writer.writerow([f'room-{session}', now.isoformat(sep=' ', timespec='microseconds'),
                                 tick, temp, tvoc, eco2, motion, co2])
                log_file.flush()
                stamp = now.strftime('%H:%M:%S')
                print(f'[SENSOR {stamp}] Temp={temp:.2f} C | TVOC={tvoc:g} ppb | '
                      f'eCO2={eco2:g} ppm | PIR={motion} | CO2={co2:g} ppm', flush=True)
            elif line in ('LED ON', 'LED OFF'):
                print(f'[ACK] {line}', flush=True)
                acknowledgements.put(line)
            elif line:
                if line == 'System Ready' and previous_tick is not None:
                    session += 1
                    previous_tick = None
                    previous_time = None
                    print('[SYSTEM] ESP32 boot; new recording session', flush=True)
                print(f'[SYSTEM] {line}', flush=True)
    except (serial.SerialException, OSError) as exc:
        print(f'[ERROR] Serial read or CSV write failed: {exc}', flush=True)
        stop.set()


def send_command(connection, command, acknowledgements, stop):
    while True:
        try:
            acknowledgements.get_nowait()
        except queue.Empty:
            break
    if stop.is_set():
        return False
    connection.write((command + '\n').encode('ascii'))
    deadline = time.monotonic() + 2
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            reply = acknowledgements.get(timeout=0.1)
        except queue.Empty:
            continue
        if reply == 'LED ' + command:
            return True
    print(f'[WARNING] No matching acknowledgement for {command}', flush=True)
    return False


def main():
    stop = threading.Event()
    acknowledgements = queue.Queue()
    try:
        path = Path('output') / datetime.now().strftime('sensor_%Y%m%d_%H%M%S_%f.csv')
        path.parent.mkdir(parents=True, exist_ok=True)
        with serial.Serial(PORT, BAUD, timeout=0.25, write_timeout=2) as connection, \
                path.open('x', newline='', encoding='utf-8') as log_file:
            writer = csv.writer(log_file)
            writer.writerow(['session', 'timestamp', 'uptime_ms', 'temp',
                             'tvoc', 'eco2', 'motion', 'co2'])
            log_file.flush()
            print(f'Recording to: {path.resolve()}', flush=True)
            time.sleep(2)
            reader = threading.Thread(target=read_serial,
                                      args=(connection, stop, acknowledgements, writer, log_file), daemon=True)
            reader.start()
            print('Connected. Type ON, OFF or EXIT and press Enter.', flush=True)
            try:
                while not stop.is_set():
                    command = input('> ').strip().upper()
                    if command == 'EXIT':
                        break
                    if command in ('ON', 'OFF'):
                        send_command(connection, command, acknowledgements, stop)
                    else:
                        print('Enter ON, OFF or EXIT.')
            except (KeyboardInterrupt, EOFError):
                pass
            finally:
                try:
                    # A logger failure can stop the reader; try OFF even then.
                    if stop.is_set():
                        connection.write(b'OFF\n')
                        print('[WARNING] OFF sent without confirmation. Check the physical LED.')
                    elif not send_command(connection, 'OFF', acknowledgements, stop):
                        print('[WARNING] OFF not confirmed. Check the physical LED.')
                except (serial.SerialException, OSError):
                    print('[WARNING] Could not send OFF. Check the physical LED.')
                finally:
                    stop.set()
                    reader.join()
    except (serial.SerialException, OSError) as exc:
        print(f'[ERROR] {exc}')
    finally:
        print('Serial program ended.')


if __name__ == '__main__':
    main()
