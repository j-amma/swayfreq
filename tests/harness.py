"""Reference estimators and measurement helpers for the test suite.

Deliberately independent of swayfreq: package code is checked against these.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

FS = 20.0                     # Hz
DURATION_S = 300.0            # a 5-minute record
N = int(FS * DURATION_S)      # 6000 samples
SEG_S = 60.0                  # default Welch segment for a 5-minute record
BAND = (0.05, 2.0)            # default search band, Hz


def n_segments(n, fs, seg_s=SEG_S, overlap=0.5):
    """Number of Welch segments scipy uses for a record of n samples."""
    nperseg = int(round(seg_s * fs))
    noverlap = int(round(overlap * nperseg))
    return (n - noverlap) // (nperseg - noverlap)


def welch_psd(x, fs, seg_s=SEG_S, pad=2, overlap=0.5):
    """Reference one-sided PSD (density) along axis 0: Hann, linear detrend, zero-pad."""
    x = np.asarray(x, dtype=np.float64)
    nperseg = int(round(seg_s * fs))
    if nperseg > x.shape[0]:
        raise ValueError("record is shorter than one segment")
    return signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=int(round(overlap * nperseg)),
        nfft=pad * nperseg,
        detrend="linear",
        scaling="density",
        axis=0,
    )


def band_mask(f, band):
    return (f >= band[0]) & (f <= band[1])


def integrate_psd(f, pxx, band=None):
    """Power in a band (rectangle rule). With band=None this is the total variance."""
    df = f[1] - f[0]
    m = slice(None) if band is None else band_mask(f, band)
    return pxx[m].sum(axis=0) * df


def peak_bin(f, pxx, band=BAND):
    """Index into f of the largest value of a 1-D spectrum inside the band."""
    idx = np.flatnonzero(band_mask(f, band))
    return int(idx[np.argmax(pxx[idx])])


def parabolic_peak(f, pxx, k):
    """Peak frequency refined by a parabola through log power at bins k-1, k, k+1."""
    if k <= 0 or k >= len(f) - 1:
        return float(f[k])
    a, b, c = np.log(pxx[k - 1 : k + 2])
    curvature = a - 2.0 * b + c
    if curvature >= 0:  # not a local maximum
        return float(f[k])
    return float(f[k] + 0.5 * (a - c) / curvature * (f[1] - f[0]))


def loglog_slope(f, pxx, band):
    """Least-squares slope of log power against log frequency inside the band."""
    m = band_mask(f, band) & (f > 0)
    return float(np.polyfit(np.log(f[m]), np.log(pxx[m]), 1)[0])