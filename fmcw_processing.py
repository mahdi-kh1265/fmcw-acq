"""Offline FMCW signal analysis. Frequencies are signed for complex I/Q."""

import numpy as np


def instantaneous_frequency(z, fs):
    """Phase increments in Hz at sample midpoints, for a complex analytic signal."""
    z = np.asarray(z)
    if (z.ndim != 1 or len(z) < 2 or not np.iscomplexobj(z)
            or not np.isfinite(z).all() or np.any(z == 0) or not 0 < fs < np.inf):
        raise ValueError("Expected a finite nonzero complex trace and positive sample rate")
    unit = z / np.abs(z)
    frequency = np.angle(unit[1:] * unit[:-1].conj()) * fs / (2 * np.pi)
    return (np.arange(len(frequency)) + .5) / fs, frequency


def chirp_linearity(z, fs):
    """Fit instantaneous frequency versus time over the supplied chirp interval."""
    t, frequency = instantaneous_frequency(z, fs)
    if len(t) < 3:
        raise ValueError("Chirp regression needs at least four complex samples")
    slope, intercept = np.polyfit(t, frequency, 1)
    residual = frequency - (slope * t + intercept)
    return dict(time_s=t, frequency_hz=frequency, slope_hz_s=slope,
                intercept_hz=intercept, residual_hz=residual,
                rms_error_hz=np.sqrt(np.mean(residual**2)))


def beat_frequency(x, fs):
    """Estimate an isolated tone by interpolating a Hann spectrum in log magnitude."""
    from fmcw import spectrum

    if not 0 < fs < np.inf or not np.isfinite(x).all():
        raise ValueError("Expected finite samples and a positive sample rate")
    frequency, amplitude = spectrum(x, fs)
    k = int(np.argmax(amplitude))
    if amplitude[k] == 0:
        raise ValueError("No spectral peak")
    if k == 0 or k == len(frequency) - 1:
        return float(frequency[k])
    left, center, right = np.log(np.maximum(amplitude[k-1:k+2], np.finfo(float).tiny))
    curvature = left - 2 * center + right
    delta = .5 * (left - right) / curvature if curvature < 0 else 0
    return float(frequency[k] + delta * fs / len(x))


def correct_iq(i, q, mixing, offset=(0., 0.)):
    """Undo measured real 2x2 I/Q mixing and DC offsets without modifying inputs."""
    measured = np.stack((i, q), axis=-1)
    mixing = np.asarray(mixing, dtype=float)
    offset = np.asarray(offset, dtype=float)
    if (measured.ndim != 2 or np.iscomplexobj(measured)
            or mixing.shape != (2, 2) or offset.shape != (2,)
            or not all(np.isfinite(a).all() for a in (measured, mixing, offset))
            or np.linalg.cond(mixing) > 1e6):
        raise ValueError("Expected real I/Q traces and a well-conditioned calibration matrix")
    corrected = np.linalg.solve(mixing, (measured - offset).T)
    return corrected[0] + 1j * corrected[1]


def segment_periodic_chirps(x, edges, width, period, tolerance=0):
    """Require a regular series of marker edges and complete nonoverlapping records."""
    signal = np.asarray(x)
    edges = np.asarray(edges)
    if (signal.ndim != 1 or edges.ndim != 1 or edges.dtype.kind not in "iu"
            or len(edges) < 2 or not 0 < width <= period or tolerance < 0
            or edges[0] < 0 or edges[-1] + width > len(signal)):
        raise ValueError("Expected at least two complete chirps")
    spacing = np.diff(edges.astype(np.int64))
    if np.any(spacing < width) or np.any(np.abs(spacing - period) > tolerance):
        raise ValueError("Missing, overlapping or irregular chirp markers")
    return signal[edges[:, None] + np.arange(width)]


def coherent_average(chirps, phase_rad=None):
    """Average aligned complex chirps, with optional measured phase removal per chirp."""
    chirps = np.asarray(chirps)
    if chirps.ndim != 2 or not chirps.size or not np.iscomplexobj(chirps) or not np.isfinite(chirps).all():
        raise ValueError("Expected a finite, nonempty matrix of complex chirps")
    if phase_rad is not None:
        phase_rad = np.asarray(phase_rad)
        if phase_rad.shape != (len(chirps),) or not np.isfinite(phase_rad).all():
            raise ValueError("Expected one finite phase correction per chirp")
        chirps = chirps * np.exp(-1j * phase_rad[:, None])
    return chirps.mean(axis=0)


def channel_phase(reference, measured, fs, frequency_hz):
    """Measure phase of a real sinusoid relative to a simultaneous reference."""
    a, b = np.asarray(reference), np.asarray(measured)
    if (a.ndim != 1 or a.shape != b.shape or len(a) < 4
            or np.iscomplexobj(a) or np.iscomplexobj(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not 0 < frequency_hz < fs / 2):
        raise ValueError("Expected two real simultaneous traces and a tone inside Nyquist")
    phase = 2 * np.pi * frequency_hz * np.arange(len(a)) / fs
    design = np.column_stack((np.cos(phase), -np.sin(phase), np.ones_like(phase)))
    coeff, _, rank, _ = np.linalg.lstsq(design, np.column_stack((a, b)), rcond=None)
    phasors = coeff[0] + 1j * coeff[1]
    if rank != 3 or np.any(np.abs(phasors) <= np.finfo(float).eps * np.max(np.abs([a, b]))):
        raise ValueError("Reference and measured traces must both contain a resolvable tone")
    if np.any(phasors == 0):
        raise ValueError("Tone amplitude is zero")
    return float(np.angle(phasors[1] * phasors[0].conj()))


def decimation_response(frequency_hz, input_rate_hz, factor, *, averaging=True):
    """Ideal linear component of the vendor block average, before quantization.

    Phase is relative to the first input sample in each block. Hardware pipeline
    and trigger delays are outside this model. Disabled averaging exposes aliases.
    """
    f = np.asarray(frequency_hz, dtype=float)
    if (not np.isfinite(f).all() or not 0 < input_rate_hz < np.inf
            or not isinstance(factor, (int, np.integer))
            or factor not in (1, 2, 4, 8) and not 16 <= factor <= 65536):
        raise ValueError("Expected finite frequencies and a supported decimation")
    if not averaging or factor == 1:
        return np.ones_like(f, dtype=complex)
    normalized = (f / input_rate_hz + .5) % 1 - .5
    mean_gain = np.sinc(factor * normalized) / np.sinc(normalized)
    return mean_gain * np.exp(-1j * np.pi * normalized * (factor - 1))
