"""Tiny synthetic videos for the reader tests. Written with PyAV, never committed."""

from fractions import Fraction

import av
import numpy as np

FS = 20.0
TIME_BASE = Fraction(1, 1000)  # presentation timestamps in milliseconds


def luma_frames(slots, height=48, width=64, fs=FS, f0=1.0):
    """Smooth frames with a vertical edge that sways at f0. Returns (n, H, W) uint8."""
    slots = np.asarray(slots)
    t = slots[:, None, None] / fs
    y = np.arange(height)[None, :, None]
    x = np.arange(width)[None, None, :]
    edge = width / 2 + 6.0 * np.sin(2 * np.pi * f0 * t)
    image = 128.0 + 70.0 * np.tanh((x - edge) / 4.0) + 0.4 * (y - height / 2)
    return np.round(image).astype(np.uint8)


def write_video(path, luma, slots=None, fs=FS, gop=10, codec="mpeg4"):
    """Encode luma frames (n, H, W) as yuv420p. Missing slots become gaps in the timestamps.

    The Y plane is written directly (no range conversion); chroma is neutral.
    """
    luma = np.asarray(luma, dtype=np.uint8)
    n, height, width = luma.shape
    if height % 2 or width % 2:
        raise ValueError("height and width must be even")
    slots = np.arange(n) if slots is None else np.asarray(slots)
    pts = np.rint(slots * 1000.0 / fs).astype(int)
    chroma = np.full((height // 2, width), 128, dtype=np.uint8)

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=Fraction(fs).limit_denominator(1001))
        context = stream.codec_context
        context.width = width
        context.height = height
        context.pix_fmt = "yuv420p"
        context.time_base = TIME_BASE
        context.gop_size = gop
        for image, stamp in zip(luma, pts):
            frame = av.VideoFrame.from_ndarray(np.vstack([image, chroma]), format="yuv420p")
            frame.pts = int(stamp)
            frame.time_base = TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def decode_luma(path):
    """Reference decode, independent of swayfreq: the Y rows of PyAV's planar array.

    Returns (time, keyframe, luma) with luma of shape (n, H, W).
    """
    times, keys, images = [], [], []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            assert frame.format.name in ("yuv420p", "yuvj420p")
            images.append(frame.to_ndarray()[: frame.height].copy())
            times.append(frame.time)
            keys.append(bool(frame.key_frame))
    return np.array(times, dtype=np.float64), np.array(keys, dtype=bool), np.stack(images)