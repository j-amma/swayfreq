"""Synthetic signals with known spectra.

Used by the test suite and by documentation examples. The analysis pipeline
never imports this module.

Conventions: time runs along axis 0, frequencies are in Hz, and every power
spectral density is one-sided (it integrates over 0..fs/2 to the variance).
"""

from __future__ import annotations

import operator

import numpy as np
from scipy import signal

__all__ = [
    "ar2_oscillator",
    "ar2_peak_frequency",
    "ar2_poles",
    "ar2_psd",
    "ar2_variance",
    "brightness_drift",
    "mix",
    "power_law_noise",
    "power_law_psd",
    "quadratic_distortion",
    "sine",
    "timestamps",
]


def _count(name, value, minimum=1):
    try:
        n = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if n < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {n}")
    return n


def _positive(name, value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


# ----------------------------------------------------------------------- sine
def sine(n, fs, f0, amplitude=1.0, phase=0.0):
    """Sine wave ``amplitude * sin(2*pi*f0*t + phase)`` sampled at ``fs``.

    Returns
    -------
    ndarray, shape (n,), float64
    """
    n = _count("n", n)
    fs = _positive("fs", fs)
    t = np.arange(n) / fs
    return amplitude * np.sin(2.0 * np.pi * f0 * t + phase)


# ---------------------------------------------------------------------- AR(2)
def ar2_poles(fs, f0, zeta):
    """Pole radius and angle of a damped oscillator sampled at ``fs``.

    The continuous oscillator has poles ``-zeta*w0 +/- i*w0*sqrt(1 - zeta^2)``
    with ``w0 = 2*pi*f0``. Sampling maps them to ``z = r * exp(+/- i*theta)``.

    Parameters
    ----------
    fs : float
        Sampling rate in Hz.
    f0 : float
        Natural frequency in Hz, below ``fs / 2``.
    zeta : float
        Damping ratio, strictly between 0 and 1.

    Returns
    -------
    r : float
        Pole radius, ``exp(-zeta * 2*pi*f0 / fs)``.
    theta : float
        Pole angle in radians per sample.
    """
    fs = _positive("fs", fs)
    f0 = _positive("f0", f0)
    zeta = float(zeta)
    if not 0.0 < zeta < 1.0:
        raise ValueError(f"zeta must be strictly between 0 and 1, got {zeta}")
    if f0 >= fs / 2.0:
        raise ValueError(f"f0 must be below fs / 2 = {fs / 2.0}, got {f0}")
    w0 = 2.0 * np.pi * f0 / fs
    return float(np.exp(-zeta * w0)), float(w0 * np.sqrt(1.0 - zeta * zeta))


def _ar2_coefficients(fs, f0, zeta):
    """(a1, a2) of x[t] = a1*x[t-1] + a2*x[t-2] + e[t]."""
    r, theta = ar2_poles(fs, f0, zeta)
    return 2.0 * r * np.cos(theta), -r * r


def ar2_variance(fs, f0, zeta):
    """Variance of the AR(2) process when the innovation e[t] has unit variance."""
    r, theta = ar2_poles(fs, f0, zeta)
    r2 = r * r
    return float((1.0 + r2) / ((1.0 - r2) * ((1.0 - r2) ** 2 + 4.0 * r2 * np.sin(theta) ** 2)))


def ar2_peak_frequency(fs, f0, zeta):
    """Frequency (Hz) at which the AR(2) spectrum is largest.

    It lies slightly below ``f0``; compare estimated peaks with this value.
    """
    r, theta = ar2_poles(fs, f0, zeta)
    cosine = np.cos(theta) * (1.0 + r * r) / (2.0 * r)
    if cosine >= 1.0:
        return 0.0
    if cosine <= -1.0:
        return float(fs) / 2.0
    return float(np.arccos(cosine) * float(fs) / (2.0 * np.pi))


def ar2_psd(f, fs, f0, zeta, sigma=1.0):
    """One-sided PSD of the AR(2) oscillator whose standard deviation is ``sigma``.

    Parameters
    ----------
    f : array_like
        Frequencies in Hz.

    Returns
    -------
    ndarray, same shape as ``f``
        Density in (signal units)^2 / Hz.
    """
    a1, a2 = _ar2_coefficients(fs, f0, zeta)
    z = np.exp(-2j * np.pi * np.asarray(f, dtype=np.float64) / fs)
    gain = 1.0 / np.abs(1.0 - a1 * z - a2 * z * z) ** 2
    innovation_var = sigma**2 / ar2_variance(fs, f0, zeta)
    return 2.0 * innovation_var / fs * gain


def ar2_oscillator(n, fs, f0, zeta, rng, sigma=1.0):
    """Damped oscillator driven by white noise (an AR(2) process).

    The series is stationary from its first sample: the two samples before the
    record are drawn from the stationary distribution, so no burn-in is needed.

    Parameters
    ----------
    n : int
        Number of samples.
    fs, f0, zeta : float
        See `ar2_poles`.
    rng : numpy.random.Generator
    sigma : float
        Standard deviation of the process (not of the innovation).

    Returns
    -------
    ndarray, shape (n,), float64
    """
    n = _count("n", n)
    a1, a2 = _ar2_coefficients(fs, f0, zeta)
    z = rng.standard_normal(n + 2)

    rho1 = a1 / (1.0 - a2)  # lag-1 autocorrelation
    x_m2 = sigma * z[0]  # x[-2]
    x_m1 = sigma * (rho1 * z[0] + np.sqrt(1.0 - rho1 * rho1) * z[1])  # x[-1]
    innovation = sigma / np.sqrt(ar2_variance(fs, f0, zeta)) * z[2:]

    # Filter state (transposed direct form II) equivalent to the past outputs x[-1], x[-2].
    zi = np.array([a1 * x_m1 + a2 * x_m2, a2 * x_m1])
    x, _ = signal.lfilter([1.0], [1.0, -a1, -a2], innovation, zi=zi)
    return x


# ------------------------------------------------------------ power-law noise
def power_law_psd(f, fs, n, exponent, sigma=1.0):
    """Expected one-sided PSD of `power_law_noise` for a record of ``n`` samples.

    ``S(f) = sigma^2 * (f/df)^-exponent / (df * sum_{j=1..n//2} j^-exponent)``
    with ``df = fs / n``. Zero for ``f <= 0`` (the noise has no DC component).

    Notes
    -----
    For even ``n`` the Nyquist line carries the same variance rule as the other
    lines, so at exactly ``fs / 2`` a one-sided estimator that does not double
    the Nyquist bin (such as scipy's) reads twice this value.
    """
    n = _count("n", n, minimum=2)
    fs = _positive("fs", fs)
    exponent = float(exponent)
    df = fs / n
    j = np.arange(1, n // 2 + 1, dtype=np.float64)
    norm = df * np.sum(j**-exponent)
    f = np.asarray(f, dtype=np.float64)
    out = np.zeros(f.shape)
    positive = f > 0
    out[positive] = sigma**2 * (f[positive] / df) ** -exponent / norm
    return out


def power_law_noise(n, p, fs, exponent, rng, sigma=1.0):
    """Gaussian noise with PSD proportional to ``f^-exponent``, in independent columns.

    Built from random Fourier coefficients, so each column is one period of a
    periodic series with no DC component. The *expected* variance of a column is
    ``sigma^2``; columns are not rescaled individually, because that would
    distort the statistics of spectral estimates.

    Parameters
    ----------
    n, p : int
        Samples and columns.
    fs : float
        Sampling rate. It does not affect the samples (the spectral shape is set
        per Fourier line); it is accepted to mirror `power_law_psd`.
    exponent : float
        0 is white, 1 is pink, 2 is red.
    rng : numpy.random.Generator
    sigma : float

    Returns
    -------
    ndarray, shape (n, p), float64
    """
    n = _count("n", n, minimum=2)
    p = _count("p", p)
    _positive("fs", fs)
    m = n // 2
    j = np.arange(1, m + 1, dtype=np.float64)
    weight = j ** -float(exponent)
    line_var = sigma**2 * weight / weight.sum()  # variance carried by each Fourier line
    scale = 0.5 * n * np.sqrt(line_var)

    real = rng.standard_normal((m, p))
    imag = rng.standard_normal((m, p))
    if n % 2 == 0:  # the Nyquist coefficient is real and has no mirror image
        real[-1] *= 2.0
        imag[-1] = 0.0

    coef = np.zeros((m + 1, p), dtype=np.complex128)
    coef[1:] = scale[:, None] * (real + 1j * imag)
    return np.fft.irfft(coef, n=n, axis=0)


# ------------------------------------------------------ distortion and drift
def quadratic_distortion(x, epsilon):
    """Return ``x + epsilon * x**2``.

    A sine of amplitude A gains a second harmonic of amplitude ``epsilon*A^2/2``
    (and a constant offset), which mimics a nonlinear brightness response.
    """
    x = np.asarray(x, dtype=np.float64)
    return x + epsilon * x * x


def brightness_drift(n, fs, ramp=0.0, step=0.0, step_time=None):
    """Slow brightness change: a linear ramp plus an optional step.

    Parameters
    ----------
    ramp : float
        Total change from the first to the last sample.
    step : float
        Jump added to every sample at or after ``step_time``.
    step_time : float, optional
        Time of the jump in seconds from the first sample. Required with ``step``.

    Returns
    -------
    ndarray, shape (n,), float64
    """
    n = _count("n", n)
    fs = _positive("fs", fs)
    drift = np.linspace(0.0, float(ramp), n)
    if step_time is None:
        if step != 0:
            raise ValueError("a nonzero step needs a step_time")
        return drift
    k = int(np.ceil(float(step_time) * fs - 1e-9))  # first sample at or after the step
    if not 0 <= k < n:
        raise ValueError(f"step_time {step_time} s is outside the record of {n / fs} s")
    drift[k:] += step
    return drift


# ------------------------------------------------------------------------ mix
def mix(sources, gains, noise=None, offset=0.0):
    """Combine source signals into pixel signals: ``sources @ gains + noise + offset``.

    Parameters
    ----------
    sources : array_like, shape (T, C) or (T,)
        One column per source (trunk sway, branch sway, camera shake, drift...).
    gains : array_like, shape (C, P), or (P,) for a single source
        Gain of each source in each pixel. Negative gains give antiphase pixels.
    noise : array_like, shape (T, P), optional
    offset : float or array_like broadcastable to (T, P)
        Mean brightness.

    Returns
    -------
    ndarray, shape (T, P), float32
    """
    sources = np.asarray(sources, dtype=np.float64)
    gains = np.asarray(gains, dtype=np.float64)
    if sources.ndim == 1:
        sources = sources[:, None]
    if gains.ndim == 1:
        gains = gains[None, :]
    if sources.ndim != 2 or gains.ndim != 2 or sources.shape[1] != gains.shape[0]:
        raise ValueError(
            f"sources {sources.shape} and gains {gains.shape} do not match: "
            "expected (T, C) and (C, P)"
        )
    out = sources @ gains
    if noise is not None:
        noise = np.asarray(noise, dtype=np.float64)
        if noise.shape != out.shape:
            raise ValueError(f"noise has shape {noise.shape}, expected {out.shape}")
        out = out + noise
    shape = out.shape
    out = out + offset
    if out.shape != shape:
        raise ValueError(f"offset does not broadcast to {shape}")
    return out.astype(np.float32)


# ----------------------------------------------------------------- timestamps
def timestamps(n_slots, fs, missing=None, quantum=None, jitter=0.0, rng=None, t0=0.0):
    """Frame timestamps on a slot lattice, with optional gaps, jitter and rounding.

    Parameters
    ----------
    n_slots : int
        Number of lattice slots, including missing ones.
    fs : float
        True sampling rate; slots are ``1 / fs`` apart.
    missing : sequence of int, optional
        Slot indices with no frame (dropped frames).
    quantum : float, optional
        Timestamps are rounded to a multiple of this many seconds (1e-3 for
        millisecond stamps). Applied after jitter.
    jitter : float
        Standard deviation in seconds of Gaussian timing noise. Needs ``rng``.
    rng : numpy.random.Generator, optional
    t0 : float
        Time of slot 0.

    Returns
    -------
    t : ndarray, float64
        Timestamps of the frames that exist.
    slot : ndarray, int64
        Their slot indices.
    """
    n_slots = _count("n_slots", n_slots, minimum=2)
    fs = _positive("fs", fs)
    slot = np.arange(n_slots, dtype=np.int64)
    if missing is not None:
        missing = np.unique(np.asarray(missing, dtype=np.int64))
        if missing.size and (missing[0] < 0 or missing[-1] >= n_slots):
            raise ValueError(f"missing slots must lie in 0..{n_slots - 1}")
        slot = np.setdiff1d(slot, missing)
        if slot.size < 2:
            raise ValueError("fewer than two frames remain")
    t = t0 + slot / fs
    if jitter:
        if rng is None:
            raise ValueError("jitter needs an rng")
        t = t + jitter * rng.standard_normal(t.size)
    if quantum is not None:
        quantum = _positive("quantum", quantum)
        t = np.round(t / quantum) * quantum
    return t, slot