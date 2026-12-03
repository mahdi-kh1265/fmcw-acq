# FMCW acquisition

Python acquisition and offline analysis for the Red Pitaya STEMlab 125-14 4-Input. SCPI handles short records, AXI DMA handles longer triggered records, and the vendor streaming SDK records continuously to HDF5.

```sh
python -m pip install -r requirements.txt
jupyter lab FMCW_lab.ipynb
```

The notebook runs a synthetic example offline. Hardware captures require a button click. Start the SCPI server for finite capture or Data Stream Control for streaming. For streaming, install the SDK distributed with the board application.

```python
from fmcw import Config, plan

config = Config("rp-your-board.local", max_if_hz=500e3, duration_s=0.01)
print(plan(config))
```

Confirm voltage ranges, termination, anti-alias filtering and firmware before acquiring. See [bench notes](docs/bench-notes.md) for configuration, triggering, calibration and commissioning. Use `read_fmcw.m` to load MAT or HDF5 data in MATLAB.

Run the offline tests with `python -m unittest -v`. These tests exercise software behavior with synthetic data and simulated instruments. Hardware timing and capture continuity require bench qualification.
