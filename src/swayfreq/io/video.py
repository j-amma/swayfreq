"""Video reading with PyAV: metadata, timestamps and cropped luma frames."""

from __future__ import annotations

import operator
import os
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

from swayfreq.io.roi import ROI

__all__ = ["Frames", "VideoInfo", "VideoSource"]

# 8-bit planar formats whose first plane is luma at full resolution.
_RAW_Y_FORMATS = frozenset(
    {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p"}
)
_TAG_LIMIT = 200


@dataclass(frozen=True)
class VideoInfo:
    """Metadata of the first video stream.

    ``nominal_rate`` is the container's average frame rate and ``declared_frames``
    its frame count; neither is used for analysis. ``raw_luma`` is True when frames
    are read from the stored Y plane without conversion. Tags are truncated.
    """

    path: str
    codec: str
    pix_fmt: str | None
    width: int
    height: int
    nominal_rate: float | None
    declared_frames: int
    raw_luma: bool
    container_tags: dict[str, str] = field(default_factory=dict)
    stream_tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Frames:
    """Decoded frames of one region.

    Attributes
    ----------
    values : ndarray of uint8, shape (n_frames, H, W)
    time : ndarray of float64, shape (n_frames,)
        Presentation timestamps in seconds.
    keyframe : ndarray of bool, shape (n_frames,)
    roi : ROI
    """

    values: np.ndarray
    time: np.ndarray
    keyframe: np.ndarray
    roi: ROI


def _tags(metadata) -> dict[str, str]:
    return {str(key): str(value)[:_TAG_LIMIT] for key, value in dict(metadata).items()}


def _video_stream(container, path):
    if not container.streams.video:
        raise ValueError(f"{path}: no video stream")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    return stream


def _raw_luma(frame) -> np.ndarray:
    """View of the stored Y plane (valid only while the frame is alive)."""
    plane = frame.planes[0]
    rows = np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)
    return rows[:, : plane.width]


def _converted_luma(frame) -> np.ndarray:
    return frame.to_ndarray(format="gray")


class VideoSource:
    """A video file read with PyAV.

    Parameters
    ----------
    path : str or path-like

    Attributes
    ----------
    info : VideoInfo

    Notes
    -----
    Every read opens the file afresh and decodes from the start. Frames are luma
    (brightness), uint8. For 8-bit YUV video the stored Y plane is used as is; other
    pixel formats are converted to gray by PyAV, with a warning.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no such video file: {self.path}")
        with av.open(str(self.path)) as container:
            stream = _video_stream(container, self.path)
            context = stream.codec_context
            rate = stream.average_rate
            pix_fmt = context.pix_fmt
            self.info = VideoInfo(
                path=str(self.path),
                codec=str(context.name),
                pix_fmt=pix_fmt,
                width=int(context.width),
                height=int(context.height),
                nominal_rate=float(rate) if rate else None,
                declared_frames=int(stream.frames or 0),
                raw_luma=pix_fmt in _RAW_Y_FORMATS,
                container_tags=_tags(container.metadata),
                stream_tags=_tags(stream.metadata),
            )

    def __repr__(self) -> str:
        info = self.info
        return f"VideoSource({info.path!r}, {info.width}x{info.height}, {info.codec}, {info.pix_fmt})"

    def _prepare(self, roi) -> ROI:
        shape = (self.info.height, self.info.width)
        if roi is None:
            roi = ROI(0, shape[0], 0, shape[1])
        elif not isinstance(roi, ROI):
            roi = ROI.from_sequence(roi)
        roi.check_fits(shape)
        if not self.info.raw_luma:
            warnings.warn(
                f"{self.path.name}: pixel format {self.info.pix_fmt!r} is not read from the raw "
                "Y plane; frames are converted to gray, which may rescale or clip brightness",
                UserWarning,
                stacklevel=3,
            )
        return roi

    def _decode(self, roi: ROI) -> Iterator[tuple[float | None, bool, np.ndarray]]:
        get_luma = _raw_luma if self.info.raw_luma else _converted_luma
        with av.open(str(self.path)) as container:
            stream = _video_stream(container, self.path)
            for frame in container.decode(stream):
                image = get_luma(frame)[roi.slices].copy()
                if image.shape != roi.shape:
                    raise ValueError(
                        f"{self.path}: a frame of {frame.height} x {frame.width} does not "
                        f"contain ROI {roi.as_tuple()}"
                    )
                yield frame.time, bool(frame.key_frame), image

    def frames(
        self, roi: ROI | Sequence[int] | None = None
    ) -> Iterator[tuple[float | None, bool, np.ndarray]]:
        """Iterate over frames in display order.

        Yields ``(time_s, is_keyframe, image)`` where ``image`` is the cropped luma,
        uint8, shape ``roi.shape``, owned by the caller. The ROI is checked when this
        method is called, before any decoding.
        """
        return self._decode(self._prepare(roi))

    def read(self, roi: ROI | Sequence[int] | None = None, max_frames: int | None = None) -> Frames:
        """Decode the whole video (or its first ``max_frames`` frames) into memory.

        Memory use is one byte per pixel per frame of the region.
        """
        if max_frames is not None:
            max_frames = operator.index(max_frames)
            if max_frames < 1:
                raise ValueError(f"max_frames must be at least 1, got {max_frames}")
        roi = self._prepare(roi)
        times, keys, images = [], [], []
        frames = self._decode(roi)
        try:
            for i, (time, key, image) in enumerate(frames):
                if max_frames is not None and i >= max_frames:
                    break
                if time is None:
                    raise ValueError(f"{self.path}: frame {i} has no timestamp")
                times.append(time)
                keys.append(key)
                images.append(image)
        finally:
            frames.close()
        if not images:
            raise ValueError(f"{self.path}: no frames decoded")
        return Frames(
            values=np.stack(images),
            time=np.array(times, dtype=np.float64),
            keyframe=np.array(keys, dtype=bool),
            roi=roi,
        )