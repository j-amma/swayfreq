"""Frame timing: fit the slot lattice and summarise gaps.

A camera clock ticks at a fixed rate; each tick is a *slot*. A frame occupies one
slot, and a dropped frame leaves a slot empty. Fitting a line through
(slot, timestamp) gives the sampling rate from the whole record.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LatticeFit", "TimingReport", "fit_lattice", "timing_report"]

_MAX_REFITS = 20


@dataclass(frozen=True, eq=False)
class LatticeFit:
    """Result of `fit_lattice`.

    Attributes
    ----------
    fs : float
        Sampling rate in Hz (1 / period).
    period : float
        Slot spacing in seconds.
    t0 : float
        Fitted time of slot 0 in seconds.
    slot : ndarray of int64, shape (n_frames,)
        Slot index of each frame. The first frame is slot 0.
    residual : ndarray of float64, shape (n_frames,)
        Timestamp minus fitted slot time, in seconds.
    """

    fs: float
    period: float
    t0: float
    slot: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class TimingReport:
    """Timing summary of one video.

    ``fs`` is the lattice rate. ``fs_frame_count`` is (frames - 1) / duration, which
    is what a container's average frame rate reflects; it reads low when frames are
    missing. ``gap_sizes`` maps the number of missing frames in a gap to the number
    of such gaps. The keyframe period is elapsed time, so it includes gaps.
    """

    n_frames: int
    n_slots: int
    duration_s: float
    fs: float
    fs_frame_count: float
    residual_std_s: float
    residual_max_s: float
    n_gaps: int
    n_missing: int
    max_missing: int
    gap_fraction: float
    gap_sizes: dict[int, int]
    n_keyframes: int = 0
    keyframe_period_s: float | None = None
    keyframe_line_hz: float | None = None


def _line_fit(slot: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    slot_mean = slot.mean()
    t_mean = t.mean()
    centred = slot - slot_mean
    period = float(centred @ (t - t_mean) / (centred @ centred))
    return period, float(t_mean - period * slot_mean)


def fit_lattice(t) -> LatticeFit:
    """Assign each frame to a clock slot and fit the sampling rate.

    Each frame-to-frame interval is rounded to a whole number of slots (per step,
    so errors do not accumulate), then ``t = t0 + period * slot`` is fitted by
    least squares. The rounding is repeated with the fitted period until the slot
    assignment stops changing, which corrects long gaps when the first estimate
    (the median interval) is biased by coarse timestamps.

    Assumes most consecutive frames are one slot apart and that timing jitter is
    well below half a slot.

    Parameters
    ----------
    t : array_like, shape (n_frames,)
        Frame timestamps in seconds, strictly increasing.

    Raises
    ------
    ValueError
        If there are fewer than two timestamps, or they are not finite and
        strictly increasing.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError(f"need a 1-D array of at least two timestamps, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("timestamps must be finite")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError(
            f"timestamps must be strictly increasing ({int(np.count_nonzero(dt <= 0))} steps are not)"
        )

    period = float(np.median(dt))
    steps = None
    for _ in range(_MAX_REFITS):
        new_steps = np.maximum(np.rint(dt / period), 1).astype(np.int64)
        if steps is not None and np.array_equal(new_steps, steps):
            break
        steps = new_steps
        slot = np.concatenate(([0], np.cumsum(steps)))
        period, t0 = _line_fit(slot, t)

    residual = t - (t0 + period * slot)
    return LatticeFit(fs=1.0 / period, period=period, t0=t0, slot=slot, residual=residual)


def timing_report(t, fit: LatticeFit, keyframe=None) -> TimingReport:
    """Summarise gaps, clock quality and keyframe spacing.

    Parameters
    ----------
    t : array_like, shape (n_frames,)
        The timestamps given to `fit_lattice`.
    fit : LatticeFit
    keyframe : array_like of bool, shape (n_frames,), optional
        True where a frame is a keyframe.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.shape != fit.slot.shape:
        raise ValueError(f"t has shape {t.shape} but the fit covers {fit.slot.shape}")

    missing = np.diff(fit.slot) - 1
    gaps = missing[missing > 0]
    sizes, counts = np.unique(gaps, return_counts=True)
    n_slots = int(fit.slot[-1]) + 1
    duration = float(t[-1] - t[0])

    n_keyframes = 0
    key_period = None
    if keyframe is not None:
        keyframe = np.asarray(keyframe, dtype=bool)
        if keyframe.shape != t.shape:
            raise ValueError(f"keyframe has shape {keyframe.shape}, expected {t.shape}")
        key_slots = fit.slot[keyframe]
        n_keyframes = int(key_slots.size)
        if n_keyframes > 1:
            key_period = float(np.diff(key_slots).mean() * fit.period)

    return TimingReport(
        n_frames=int(t.size),
        n_slots=n_slots,
        duration_s=duration,
        fs=fit.fs,
        fs_frame_count=(t.size - 1) / duration,
        residual_std_s=float(fit.residual.std()),
        residual_max_s=float(np.abs(fit.residual).max()),
        n_gaps=int(gaps.size),
        n_missing=int(gaps.sum()),
        max_missing=int(gaps.max()) if gaps.size else 0,
        gap_fraction=float(gaps.sum() / n_slots),
        gap_sizes={int(size): int(count) for size, count in zip(sizes, counts)},
        n_keyframes=n_keyframes,
        keyframe_period_s=key_period,
        keyframe_line_hz=None if key_period is None else 1.0 / key_period,
    )