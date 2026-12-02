"""Data objects passed between pipeline stages."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

from swayfreq.io.roi import ROI
from swayfreq.io.timing import TimingReport
from swayfreq.io.video import VideoInfo

__all__ = ["Signals"]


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