# FMCW acquisition

Python tools for collecting and processing data from the Red Pitaya STEMlab 125-14 4-Input. Intended for FMCW chip testing. Supports short SCPI captures, longer triggered DMA captures, and continuous Ethernet streaming.

## Setup

Use Python 3.10+ (check compatibility with the streaming SDK).

```sh
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux), then:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m jupyterlab
```

Open `FMCW_lab.ipynb`. The notebook runs offline by default. Set the board address, channel assignments, maximum IF bandwidth and capture duration before enabling hardware cells.

## Red Pitaya

Connect the board and PC over wired Ethernet. Start **Development > SCPI Server > RUN (TCP)** for SCPI and DMA captures. For streaming, stop SCPI, open **Data Stream Control** and install the Python SDK (`rp_stream`) matching the board's OS. The SDK is not included in the pip requirements.

Check the input voltage ranges, termination and anti-alias filtering before connecting the chip. External triggering uses the E1 digital input, not a spare SMA connector. See [bench notes](docs/bench-notes.md) for the wiring and qualification procedure.

## Python

```python
from fmcw import Config, Channel, plan, acquire

cfg = Config(
    host="rp-XXXXXX.local",
    max_if_hz=500e3,
    duration_s=1e-3,
    channels=(Channel("I", role="I"), Channel("Q", role="Q"),
              Channel("ref"), Channel("sync", role="sync")),
)
print(plan(cfg))
```

The channel names are examples. After checking the physical anti-alias filter, set `analog_filter_verified=True` in the configuration, then run:

```python
from dataclasses import replace

cfg = replace(cfg, analog_filter_verified=True)
cap = acquire(cfg)
cap.save("runs/test_001")
```

Set `mode="scpi"` for isolated short captures or `mode="dma"` for longer finite captures. Use `trigger="EXT_PE"` for a rising external trigger. `decimation=None` selects the rate from the IF bandwidth; set an integer to override it.

For continuous recording, after starting the streaming application:

```python
from fmcw import stream_to_h5

stream_cfg = replace(cfg, mode="stream", duration_s=10, trigger="NOW", pretrigger_s=0)
stream_to_h5(stream_cfg, "runs/stream_001.h5")
```

Set `duration_s=None` to record until interrupted. Stock streaming is free-running; record a sync signal on an ADC channel if chirp alignment is needed. Do not treat separate SCPI or DMA records as contiguous.

## Data and MATLAB

Finite captures export `.npz`, `.mat` and `.h5`. Continuous captures go straight to HDF5. Data arrays are samples by channels. SCPI/DMA request volts from the board; streaming retains raw transport counts until calibrated.

```matlab
out = read_fmcw('runs/stream_001.h5', 1, 10000);
plot(out.t, out.data)
xlabel('Time (s)'); ylabel(out.units);
```

See `FMCW_lab.ipynb` and `example_fmcw.m` for processing examples.

## Status

Initial prototype. Offline tests use mock hardware; SCPI commands, DMA memory layout, trigger timing, streaming SDK, throughput and voltage calibration still need to be verified on the lab board. MATLAB examples have not been run in MATLAB. See [bench notes](docs/bench-notes.md) for details and vendor references.
