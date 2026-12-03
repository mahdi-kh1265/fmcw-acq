"""Four-channel STEMlab 125-14 SCPI capture, for Red Pitaya OS >= 2.05-37.
Run SCPI TCP server on board; close oscilloscope and other acquisition apps.
Install: python -m pip install numpy scipy matplotlib
Example: python fmcw_rp.py 192.168.1.100 --decimation 8
Before connection, check analog voltage limits and physical input attenuation.
ASCII transfers are for initial verification, not gapless streaming.
"""
import argparse
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


class RedPitaya:
    def __init__(self, host, port=5000, timeout=10):
        self.host = host
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.reader = self.sock.makefile('rb')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.reader.close()
        self.sock.close()

    def write(self, command):
        self.sock.sendall((command + '\r\n').encode('ascii'))

    def query(self, command):
        self.write(command)
        line = self.reader.readline()
        if not line:
            raise ConnectionError('Red Pitaya closed the connection')
        return line.decode('ascii').strip()

    def wait_for(self, command, expected, deadline):
        while time.monotonic() < deadline:
            if self.query(command) == expected:
                return
            time.sleep(0.005)
        raise TimeoutError(f'{command} did not return {expected}; check trigger and OS')

    def capture(self, decimation=8, trigger='NOW', level=0.1,
                delay=0, gains=('LV',)*4, timeout=10):
        """Return dict with voltage array shape (samples, 4), time and settings.
        delay=0 centers trigger; positive delay shifts it earlier in record.
        Time zero is nominal trigger position; verify alignment on hardware.
        All gains must match physical attenuation settings. No gain changes
        should be made to hardware with live signals connected.
        """
        if decimation not in [2**i for i in range(17)]:
            raise ValueError('Use a power-of-two decimation from 1 through 65536')
        trigger = trigger.upper()
        if trigger not in ('NOW','EXT_PE','EXT_NE', *(f'CH{i}_{edge}' for i in range(1,5) for edge in ('PE','NE'))):
            raise ValueError('Invalid trigger source')
        if len(gains) != 4 or any(g not in ('LV','HV') for g in gains):
            raise ValueError('Specify four LV/HV gain settings')
        self.write('ACQ:RST')
        self.write('ACQ:SPLIT:TRIG OFF')
        self.write(f'ACQ:DEC {decimation}')
        if int(self.query('ACQ:DEC?')) != decimation:
            raise RuntimeError('Decimation readback mismatch')
        n = int(self.query('ACQ:BUF:SIZE?'))
        if not -n//2 < delay < n//2:
            raise ValueError('Trigger delay must lie inside the buffer')
        for i, gain in enumerate(gains, 1):
            self.write(f'ACQ:SOUR{i}:GAIN {gain}')
            if self.query(f'ACQ:SOUR{i}:GAIN?').upper() != gain:
                raise RuntimeError(f'CH{i} gain readback mismatch')
        self.write('ACQ:DATA:FORMAT ASCII')
        self.write('ACQ:DATA:UNITS VOLTS')
        self.write(f'ACQ:TRIG:DLY {delay}')
        if trigger.startswith('CH'):
            self.write(f'ACQ:TRIG:LEV {level}')
        fs = 125e6 / decimation
        self.write('ACQ:START')
        try:
            # Fill circular buffer before arming, preserving valid pretrigger data.
            time.sleep(n / fs + 0.02)
            self.write(f'ACQ:TRIG {trigger}')
            deadline = time.monotonic() + timeout
            self.wait_for('ACQ:TRIG:STAT?', 'TD', deadline)
            self.wait_for('ACQ:TRIG:FILL?', '1', deadline)
        finally:
            self.write('ACQ:STOP')
        channels = []
        for i in range(1,5):
            raw = self.query(f'ACQ:SOUR{i}:DATA?')
            if not (raw.startswith('{') and raw.endswith('}')):
                raise RuntimeError(f'Unexpected CH{i} response: {raw[:100]}')
            x = np.fromstring(raw[1:-1], sep=',', dtype=np.float64)
            if len(x) != n or not np.isfinite(x).all():
                raise RuntimeError(f'Invalid CH{i} sample array; expected {n}, got {len(x)}')
            channels.append(x)
        volts = np.column_stack(channels)
        return dict(volts=volts, t=(np.arange(n)-(n//2-delay))/fs,
                    fs=fs, decimation=decimation, trigger=trigger,
                    trigger_level=level, trigger_delay=delay,
                    gains=np.array(gains), host=self.host,
                    saved_utc=datetime.now(timezone.utc).isoformat())


def save_capture(data, stem):
    from scipy.io import savemat
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(stem)+'.npz', **data)
    savemat(str(stem)+'.mat', data, oned_as='column')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('host')
    p.add_argument('--decimation', type=int, default=8)
    p.add_argument('--trigger', default='NOW')
    p.add_argument('--level', type=float, default=0.1)
    p.add_argument('--delay', type=int, default=0)
    p.add_argument('--gains', nargs=4, choices=['LV','HV'], default=['LV']*4)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    with RedPitaya(a.host) as rp:
        print(rp.query('*IDN?'))
        d = rp.capture(a.decimation, a.trigger, a.level, a.delay, a.gains)
    stem = a.out or 'capture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    save_capture(d, stem)
    print(f"Saved {d['volts'].shape} samples at {d['fs']/1e6:g} MS/s to {stem}.npz and .mat")
    import matplotlib.pyplot as plt
    plt.plot(d['t']*1e6, d['volts'])
    plt.xlabel('Nominal time relative to trigger (us)')
    plt.ylabel('Voltage (V)')
    plt.legend(['CH1','CH2','CH3','CH4'])
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    main()
