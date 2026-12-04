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


def read_serial(connection, stop, acknowledgements):
    buffer = b''
    discard = False
    previous_tick = None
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
                if previous_tick is not None and tick < previous_tick:
                    print('[SYSTEM] ESP32 uptime restarted or wrapped', flush=True)
                if tick == previous_tick:
                    continue
                previous_tick = tick
                stamp = datetime.now().strftime('%H:%M:%S')
                print(f'[SENSOR {stamp}] Temp={temp:.2f} C | TVOC={tvoc:g} ppb | '
                      f'eCO2={eco2:g} ppm | PIR={motion} | CO2={co2:g} ppm', flush=True)
            elif line in ('LED ON', 'LED OFF'):
                print(f'[ACK] {line}', flush=True)
                acknowledgements.put(line)
            elif line:
                print(f'[SYSTEM] {line}', flush=True)
    except (serial.SerialException, OSError) as exc:
        print(f'[ERROR] Serial read failed: {exc}', flush=True)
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
        with serial.Serial(PORT, BAUD, timeout=0.25, write_timeout=2) as connection:
            time.sleep(2)
            reader = threading.Thread(target=read_serial,
                                      args=(connection, stop, acknowledgements), daemon=True)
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
                    if not send_command(connection, 'OFF', acknowledgements, stop):
                        print('[WARNING] OFF not confirmed. Check the physical LED.')
                except (serial.SerialException, OSError):
                    print('[WARNING] Could not send OFF. Check the physical LED.')
                finally:
                    stop.set()
                    reader.join(timeout=1)
    except (serial.SerialException, OSError) as exc:
        print(f'[ERROR] {exc}')
    finally:
        print('Serial program ended.')


if __name__ == '__main__':
    main()
