"""Spectral engines: power of the discrete Fourier transform in a range of bins."""

from __future__ import annotations

import numpy as np
import scipy.fft

__all__ = ["rfft_band_power"]


def rfft_band_power(x: np.ndarray, nfft: int, lo: int, hi: int) -> np.ndarray:
    """Squared magnitude of the real FFT of each column, for bins ``lo:hi``.

    The whole transform is computed and then trimmed.

    Parameters
    ----------
    x : ndarray, shape (n, C)
        Windowed segments, one column per pixel. float32 input stays in single
        precision.
    nfft : int
        Transform length; ``x`` is zero-padded to it.
    lo, hi : int
        Half-open range of bins to keep.

    Returns
    -------
    ndarray, shape (hi - lo, C)
    """
    spectrum = scipy.fft.rfft(x, n=nfft, axis=0)[lo:hi]
    power = spectrum.real**2
    power += spectrum.imag**2
    return power