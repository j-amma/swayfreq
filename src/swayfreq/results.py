"""Data objects passed between pipeline stages."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

from swayfreq.io.roi import ROI
from swayfreq.io.timing import TimingReport
from swayfreq.io.video import VideoInfo

__all__ = ["Signals", "Spectra"]


def _flags(name: str, value, n: int) -> np.ndarray:
    if value is None:
        return np.ones(n, dtype=bool)
    value = np.asarray(value)
    if value.dtype != np.bool_ or value.shape != (n,):
        raise ValueError(
            f"{name} must be a boolean array of shape ({n},), got {value.dtype} {value.shape}"
        )
    return value


@dataclass(frozen=True, eq=False)
class Signals:
    """Time series on the slot lattice, one column per pixel (or per MBT level).

    Parameters
    ----------
    values : ndarray, shape (T, P)
        Stored as float32. Row k is at time ``t0 + k / fs``. Pixels are in row-major
        order: pixel (y, x) of the grid is column ``y * W + x``.
    fs : float
        Sampling rate in Hz, from the lattice fit.
    grid : (H, W), optional
        Spatial shape of the columns. None when the columns have no spatial layout.
    valid : ndarray of bool, shape (T,), optional
        False where a row is missing (a gap too long to fill). Default all True.
    observed : ndarray of bool, shape (T,), optional
        True where a row comes from a real frame, not interpolation. Default all True.
    t0 : float
        Time of the first row in seconds.
    roi, timing, video : optional
        Provenance: the region, the timing report and the video metadata.
    keyframe_slots : ndarray of int, optional
        Rows that correspond to keyframes.
    """

    values: np.ndarray
    fs: float
    grid: tuple[int, int] | None = None
    valid: np.ndarray | None = None
    observed: np.ndarray | None = None
    t0: float = 0.0
    roi: ROI | None = None
    timing: TimingReport | None = None
    video: VideoInfo | None = None
    keyframe_slots: np.ndarray | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError(f"values must have shape (T, P) with T >= 1, got {values.shape}")
        n = values.shape[0]

        fs = float(self.fs)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"fs must be positive and finite, got {self.fs}")

        grid = self.grid
        if grid is not None:
            if len(grid) != 2:
                raise ValueError(f"grid must be (H, W), got {grid!r}")
            grid = (operator.index(grid[0]), operator.index(grid[1]))
            if grid[0] * grid[1] != values.shape[1]:
                raise ValueError(f"grid {grid} does not match {values.shape[1]} columns")

        keyframe_slots = self.keyframe_slots
        if keyframe_slots is not None:
            keyframe_slots = np.asarray(keyframe_slots, dtype=np.int64)

        for name, value in (
            ("values", values),
            ("fs", fs),
            ("grid", grid),
            ("valid", _flags("valid", self.valid, n)),
            ("observed", _flags("observed", self.observed, n)),
            ("t0", float(self.t0)),
            ("keyframe_slots", keyframe_slots),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_samples(self) -> int:
        return self.values.shape[0]

    @property
    def n_pixels(self) -> int:
        return self.values.shape[1]

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def times(self) -> np.ndarray:
        """Time of each row in seconds."""
        return self.t0 + np.arange(self.n_samples) / self.fs

    def as_grid(self) -> np.ndarray:
        """View of the values with shape (T, H, W)."""
        if self.grid is None:
            raise ValueError("these signals have no spatial grid")
        return self.values.reshape(self.n_samples, *self.grid)


def _grid_shape(grid, n_columns: int):
    if grid is None:
        return None
    if len(grid) != 2:
        raise ValueError(f"grid must be (H, W), got {grid!r}")
    grid = (operator.index(grid[0]), operator.index(grid[1]))
    if grid[0] * grid[1] != n_columns:
        raise ValueError(f"grid {grid} does not match {n_columns} columns")
    return grid


@dataclass(frozen=True, eq=False)
class Spectra:
    """Power spectral densities, one column per pixel, for the band plus guard bands.

    Parameters
    ----------
    freq : ndarray, shape (F,)
        Frequencies in Hz, increasing.
    psd : ndarray, shape (F, P)
        One-sided power spectral density in (signal units)^2 / Hz, stored as float32.
        Pixels are in row-major order, as in `Signals`.
    fs : float
        Sampling rate in Hz.
    nperseg, nfft : int
        Samples per segment and transform length (zero-padded).
    n_segments, n_dropped : int
        Segments averaged (K) and segments dropped because of unfilled gaps.
    overlap, window, detrend
        Estimator settings.
    band_hz : (low, high), optional
        Search band. ``freq`` extends beyond it by ``guard_hz`` on each side.
        Default: the whole frequency range.
    enbw_hz : float, optional
        Equivalent noise bandwidth of the window: the width of a spectral line.
    grid : (H, W), optional
        Spatial shape of the columns.
    segment_psd : ndarray, shape (K, F), optional
        Pixel-mean PSD of each segment (for time-frequency views and bootstrap).
    segment_start : ndarray of int, shape (K,), optional
        First row of each segment.
    roi, timing, video : optional
        Provenance, carried over from the signals.
    """

    freq: np.ndarray
    psd: np.ndarray
    fs: float
    nperseg: int
    nfft: int
    n_segments: int
    n_dropped: int = 0
    overlap: float = 0.5
    window: str = "hann"
    detrend: str = "linear"
    band_hz: tuple[float, float] | None = None
    guard_hz: float = 0.0
    enbw_hz: float | None = None
    grid: tuple[int, int] | None = None
    segment_psd: np.ndarray | None = None
    segment_start: np.ndarray | None = None
    roi: ROI | None = None
    timing: TimingReport | None = None
    video: VideoInfo | None = None

    def __post_init__(self) -> None:
        freq = np.asarray(self.freq, dtype=np.float64)
        if freq.ndim != 1 or freq.size < 1 or np.any(np.diff(freq) <= 0):
            raise ValueError("freq must be a 1-D, strictly increasing array")
        psd = np.asarray(self.psd, dtype=np.float32)
        if psd.ndim != 2 or psd.shape[0] != freq.size:
            raise ValueError(f"psd must have shape (F, P) with F = {freq.size}, got {psd.shape}")

        fs = float(self.fs)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"fs must be positive and finite, got {self.fs}")
        nperseg = operator.index(self.nperseg)
        nfft = operator.index(self.nfft)
        n_segments = operator.index(self.n_segments)
        n_dropped = operator.index(self.n_dropped)
        if nperseg < 1 or nfft < nperseg:
            raise ValueError(f"need 1 <= nperseg <= nfft, got nperseg={nperseg}, nfft={nfft}")
        if n_segments < 1 or n_dropped < 0:
            raise ValueError(
                f"need n_segments >= 1 and n_dropped >= 0, got {n_segments} and {n_dropped}"
            )

        if self.band_hz is None:
            band = (float(freq[0]), float(freq[-1]))
        else:
            band = (float(self.band_hz[0]), float(self.band_hz[1]))

        segment_psd = self.segment_psd
        if segment_psd is not None:
            segment_psd = np.asarray(segment_psd, dtype=np.float64)
            if segment_psd.shape != (n_segments, freq.size):
                raise ValueError(
                    f"segment_psd must have shape ({n_segments}, {freq.size}), "
                    f"got {segment_psd.shape}"
                )
        segment_start = self.segment_start
        if segment_start is not None:
            segment_start = np.asarray(segment_start, dtype=np.int64)
            if segment_start.shape != (n_segments,):
                raise ValueError(
                    f"segment_start must have shape ({n_segments},), got {segment_start.shape}"
                )

        for name, value in (
            ("freq", freq),
            ("psd", psd),
            ("fs", fs),
            ("nperseg", nperseg),
            ("nfft", nfft),
            ("n_segments", n_segments),
            ("n_dropped", n_dropped),
            ("overlap", float(self.overlap)),
            ("band_hz", band),
            ("guard_hz", float(self.guard_hz)),
            ("enbw_hz", None if self.enbw_hz is None else float(self.enbw_hz)),
            ("grid", _grid_shape(self.grid, psd.shape[1])),
            ("segment_psd", segment_psd),
            ("segment_start", segment_start),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_freq(self) -> int:
        return self.freq.size

    @property
    def n_pixels(self) -> int:
        return self.psd.shape[1]

    @property
    def segment_s(self) -> float:
        """Segment length in seconds."""
        return self.nperseg / self.fs

    @property
    def df(self) -> float:
        """Spacing of the frequency grid in Hz (finer than the resolution when zero-padded)."""
        return self.fs / self.nfft

    @property
    def resolution_hz(self) -> float:
        """Nominal frequency resolution, 1 / segment length. See also ``enbw_hz``."""
        return self.fs / self.nperseg

    @property
    def band_mask(self) -> np.ndarray:
        """True for frequencies inside the search band (guard bands excluded)."""
        tol = 1e-3 * self.df
        return (self.freq >= self.band_hz[0] - tol) & (self.freq <= self.band_hz[1] + tol)

    def as_grid(self) -> np.ndarray:
        """View of the PSD with shape (F, H, W)."""
        if self.grid is None:
            raise ValueError("these spectra have no spatial grid")
        return self.psd.reshape(self.n_freq, *self.grid)