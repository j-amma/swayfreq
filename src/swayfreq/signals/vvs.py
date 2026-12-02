"""Virtual vision sensor: every pixel's brightness over time is one signal."""

from __future__ import annotations

import os
from collections.abc import Sequence

from swayfreq.config import GapConfig
from swayfreq.io.roi import ROI
from swayfreq.io.timing import fit_lattice, timing_report
from swayfreq.io.video import VideoSource
from swayfreq.results import Signals
from swayfreq.signals.conditioning import fill_gaps

__all__ = ["extract_vvs"]


def extract_vvs(
    source: VideoSource | str | os.PathLike,
    roi: ROI | Sequence[int] | None = None,
    gap: GapConfig | None = None,
    max_frames: int | None = None,
) -> Signals:
    """Read one region of a video into per-pixel brightness signals.

    Frames are decoded, placed on the slot lattice fitted to their timestamps, and
    short gaps are interpolated. Rows of longer gaps are NaN and flagged in
    ``Signals.valid``.

    Parameters
    ----------
    source : VideoSource or path
    roi : ROI or [ymin, ymax, xmin, xmax], optional
        Default is the whole frame.
    gap : GapConfig, optional
        Gap handling. Default: linear interpolation of up to 3 missing frames.
    max_frames : int, optional
        Read only the first frames (for quick looks).

    Notes
    -----
    Everything is held in memory: about 5 bytes per pixel per frame at the peak
    (uint8 frames plus the float32 signals), 4 afterwards.
    """
    if not isinstance(source, VideoSource):
        source = VideoSource(source)
    gap = GapConfig() if gap is None else gap

    frames = source.read(roi, max_frames=max_frames)
    fit = fit_lattice(frames.time)
    report = timing_report(frames.time, fit, frames.keyframe)

    n_frames, height, width = frames.values.shape
    filled = fill_gaps(
        frames.values.reshape(n_frames, height * width),
        fit.slot,
        max_missing=gap.max_missing,
        method=gap.method,
    )
    return Signals(
        values=filled.values,
        fs=fit.fs,
        grid=(height, width),
        valid=filled.valid,
        observed=filled.observed,
        t0=fit.t0,
        roi=frames.roi,
        timing=report,
        video=source.info,
        keyframe_slots=fit.slot[frames.keyframe],
    )