"""Welch power spectral density of per-pixel signals, limited to the analysis band."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import get_window

from swayfreq.config import SpectraConfig
from swayfreq.results import Signals, Spectra
from swayfreq.spectra.engines import rfft_band_power

__all__ = ["auto_segment_s", "welch_spectra"]

_CHUNK_BYTES = 64_000_000  # working memory per block of pixel columns
_BIN_TOLERANCE = 1e-3      # band edges may miss a bin centre by this fraction of a bin


def auto_segment_s(duration_s: float) -> float:
    """Default Welch segment length for a record of ``duration_s`` seconds.

    ``min(clip(duration / 5, 40, 120), duration / 2)``, rounded down to a whole
    second when it is at least one second. A 5-minute record gets 60 s segments
    (9 segments at 50% overlap); 10 minutes or more gets 120 s.
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"duration must be positive and finite, got {duration_s}")
    segment = min(min(max(duration_s / 5.0, 40.0), 120.0), duration_s / 2.0)
    if segment >= 1.0:
        segment = float(math.floor(segment + 1e-4))
    return segment


def _detrend(block: np.ndarray, kind: str, ramp, ramp_norm) -> np.ndarray:
    """Float32 copy of a (nperseg, C) block with the mean or a fitted line removed."""
    if kind == "none":
        return block.astype(np.float32, copy=True)
    out = block - block.mean(axis=0, dtype=np.float64).astype(np.float32)
    if kind == "linear":
        slope = (ramp @ out) / np.float32(ramp_norm)
        out -= ramp[:, None] * slope
    return out


def welch_spectra(signals: Signals, config: SpectraConfig | None = None) -> Spectra:
    """Welch power spectral density of every pixel, for the band plus guard bands.

    The record is cut into overlapping segments on a fixed grid. Each segment is
    detrended, windowed, zero-padded and Fourier transformed, and the squared
    magnitudes are averaged over segments. Scaling is one-sided density, identical
    to ``scipy.signal.welch(..., scaling="density")``: the spectrum integrates to
    the variance.

    Segments that contain a row flagged invalid in ``signals.valid`` (a gap too
    long to fill) are dropped and counted; the remaining segments keep their
    positions.

    Parameters
    ----------
    signals : Signals
    config : SpectraConfig, optional
        Default: Hann window, linear detrend, 50% overlap, 2x zero-padding,
        automatic segment length, band 0.05-2 Hz with 0.3 Hz guard bands.

    Returns
    -------
    Spectra

    Raises
    ------
    ValueError
        If the band reaches above the Nyquist frequency, the record is shorter
        than one segment, or no segment is free of unfilled gaps.

    Notes
    -----
    Frequency resolution is set by the segment length (about 1 / segment seconds,
    times the window's bandwidth factor). Zero-padding only makes the frequency
    grid finer.
    """
    cfg = SpectraConfig() if config is None else config
    values = signals.values
    n, n_pixels = values.shape
    fs = signals.fs

    segment_s = auto_segment_s(n / fs) if cfg.segment_s == "auto" else float(cfg.segment_s)
    nperseg = int(round(segment_s * fs))
    if nperseg < 2:
        raise ValueError(f"spectra.segment_s: {segment_s:g} s is shorter than two samples")
    if nperseg > n:
        raise ValueError(
            f"the record ({n / fs:.1f} s) is shorter than one segment ({segment_s:g} s)"
        )
    noverlap = int(round(cfg.overlap * nperseg))
    step = nperseg - noverlap
    if step < 1:
        raise ValueError(f"spectra.overlap: {cfg.overlap} leaves no step between segments")
    nfft = cfg.pad * nperseg

    # Frequency bins to keep: the band plus guard bands, inside [0, Nyquist].
    freq_all = np.fft.rfftfreq(nfft, d=1.0 / fs)
    tol = _BIN_TOLERANCE * fs / nfft
    nyquist = fs / 2.0
    low, high = cfg.band_hz
    if high > nyquist + tol:
        raise ValueError(
            f"spectra.band_hz: the upper edge ({high:g} Hz) is above the Nyquist "
            f"frequency ({nyquist:g} Hz)"
        )
    f_lo = max(low - cfg.guard_hz, 0.0)
    f_hi = min(high + cfg.guard_hz, nyquist)
    lo = int(np.searchsorted(freq_all, f_lo - tol, side="left"))
    hi = int(np.searchsorted(freq_all, f_hi + tol, side="right"))
    if hi <= lo:
        raise ValueError(f"spectra.band_hz: no frequency bin between {f_lo:g} and {f_hi:g} Hz")
    n_freq = hi - lo

    # Window and one-sided density scaling (as scipy.signal.welch).
    window = get_window(cfg.window, nperseg)
    power_sum = float(np.sum(window**2))
    onesided = np.full(freq_all.size, 2.0)
    onesided[0] = 1.0
    if nfft % 2 == 0:
        onesided[-1] = 1.0
    scale = onesided[lo:hi] / (fs * power_sum)
    enbw = fs * power_sum / float(np.sum(window)) ** 2
    window32 = window.astype(np.float32)[:, None]

    # Segments on a fixed grid; those touching an unfilled gap are dropped.
    starts = np.arange(0, n - nperseg + 1, step)
    n_bad = np.concatenate(([0], np.cumsum(~signals.valid)))
    used = starts[n_bad[starts + nperseg] == n_bad[starts]]
    if used.size == 0:
        raise ValueError(
            f"no usable segment: all {starts.size} segments of {segment_s:g} s contain a gap "
            "too long to fill; use shorter segments or raise signals.timing.gap.max_missing"
        )

    ramp, ramp_norm = None, None
    if cfg.detrend == "linear":
        ramp64 = np.arange(nperseg, dtype=np.float64) - (nperseg - 1) / 2.0
        ramp_norm = float(ramp64 @ ramp64)
        ramp = ramp64.astype(np.float32)

    acc = np.zeros((n_freq, n_pixels), dtype=np.float32)
    segment_sum = np.zeros((used.size, n_freq), dtype=np.float64)
    bytes_per_column = 4 * (3 * nperseg + nfft + 2)
    columns = max(1, int(_CHUNK_BYTES // bytes_per_column))
    for c0 in range(0, n_pixels, columns):
        c1 = min(c0 + columns, n_pixels)
        for k, start in enumerate(used):
            block = _detrend(values[start : start + nperseg, c0:c1], cfg.detrend, ramp, ramp_norm)
            block *= window32
            power = rfft_band_power(block, nfft, lo, hi)
            acc[:, c0:c1] += power
            segment_sum[k] += power.sum(axis=1, dtype=np.float64)

    acc *= (scale / used.size).astype(np.float32)[:, None]
    return Spectra(
        freq=freq_all[lo:hi].copy(),
        psd=acc,
        fs=fs,
        nperseg=nperseg,
        nfft=nfft,
        n_segments=int(used.size),
        n_dropped=int(starts.size - used.size),
        overlap=cfg.overlap,
        window=cfg.window,
        detrend=cfg.detrend,
        band_hz=(low, high),
        guard_hz=cfg.guard_hz,
        enbw_hz=enbw,
        grid=signals.grid,
        segment_psd=segment_sum * (scale / n_pixels),
        segment_start=used,
        roi=signals.roi,
        timing=signals.timing,
        video=signals.video,
    )