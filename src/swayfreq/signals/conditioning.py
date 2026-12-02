"""Conditioning of time series: placing frames on the slot lattice and filling gaps."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

__all__ = ["GapFill", "fill_gaps"]


@dataclass(frozen=True, eq=False)
class GapFill:
    """Series on the slot lattice.

    Attributes
    ----------
    values : ndarray of float32, shape (n_slots, P)
        One row per slot. Rows of unfilled gaps are NaN.
    observed : ndarray of bool, shape (n_slots,)
        True where a real frame exists.
    valid : ndarray of bool, shape (n_slots,)
        True where the row is observed or interpolated.
    """

    values: np.ndarray
    observed: np.ndarray
    valid: np.ndarray

    @property
    def n_filled(self) -> int:
        """Number of interpolated slots."""
        return int(np.count_nonzero(self.valid & ~self.observed))

    @property
    def n_unfilled(self) -> int:
        """Number of slots left empty (gaps longer than the cap)."""
        return int(np.count_nonzero(~self.valid))


def fill_gaps(values, slot, max_missing: int = 3, method: str = "linear") -> GapFill:
    """Place frames on the slot lattice and interpolate short gaps.

    Parameters
    ----------
    values : array_like, shape (T, P)
        One row per decoded frame.
    slot : array_like of int, shape (T,)
        Slot index of each frame, strictly increasing.
    max_missing : int
        Longest gap, in missing frames, that is interpolated. Longer gaps are left
        as NaN and marked invalid.
    method : str
        Only ``"linear"`` is implemented.

    Notes
    -----
    Linear interpolation across a gap of duration g at frequency f has a worst-case
    error of about (2*pi*f*g)**2 / 8 of the signal amplitude.
    """
    if method != "linear":
        raise ValueError(f"gap method {method!r} is not supported; choose from linear")
    max_missing = operator.index(max_missing)
    if max_missing < 0:
        raise ValueError(f"max_missing must be 0 or more, got {max_missing}")

    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError(f"values must have shape (T, P) with T >= 1, got {values.shape}")
    slot = np.asarray(slot)
    if slot.dtype.kind not in "iu":
        raise TypeError(f"slot must be an integer array, got dtype {slot.dtype}")
    n_frames = values.shape[0]
    if slot.shape != (n_frames,):
        raise ValueError(f"slot has shape {slot.shape}, expected ({n_frames},)")
    steps = np.diff(slot)
    if np.any(steps <= 0):
        raise ValueError("slot must be strictly increasing")

    index = (slot - slot[0]).astype(np.int64)
    n_slots = int(index[-1]) + 1
    out = np.empty((n_slots, values.shape[1]), dtype=np.float32)
    observed = np.zeros(n_slots, dtype=bool)

    # Copy each run of consecutive frames with a slice assignment (no float copy of the input).
    breaks = np.flatnonzero(steps > 1)  # frame i is the last one before a gap
    run_starts = np.concatenate(([0], breaks + 1))
    run_stops = np.concatenate((breaks + 1, [n_frames]))
    for first, stop in zip(run_starts, run_stops):
        a = int(index[first])
        b = a + int(stop - first)
        out[a:b] = values[first:stop]
        observed[a:b] = True

    valid = observed.copy()
    for i in breaks:
        a, b = int(index[i]), int(index[i + 1])
        n_missing = b - a - 1
        if n_missing > max_missing:
            out[a + 1 : b] = np.nan
            continue
        weight = (np.arange(1, n_missing + 1, dtype=np.float32) / np.float32(n_missing + 1))[:, None]
        out[a + 1 : b] = (1.0 - weight) * out[a] + weight * out[b]
        valid[a + 1 : b] = True

    return GapFill(values=out, observed=observed, valid=valid)