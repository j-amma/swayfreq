"""Region of interest in full-resolution pixel coordinates."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass

_FIELDS = ("ymin", "ymax", "xmin", "xmax")


def _as_int(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise TypeError(f"ROI {name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"ROI {name} must be an integer, got {value!r}") from None


@dataclass(frozen=True)
class ROI:
    """Rectangular region of a decoded frame.

    Coordinates are full-resolution pixels of the frame as stored, with the
    origin at the top-left corner. Ranges are half-open, like NumPy slices:
    rows ``ymin:ymax`` and columns ``xmin:xmax``.

    Parameters
    ----------
    ymin, ymax : int
        First row and one past the last row.
    xmin, xmax : int
        First column and one past the last column.

    Raises
    ------
    TypeError
        If a bound is not an integer (floats and bools are rejected).
    ValueError
        If a bound is negative or the region is empty.
    """

    ymin: int
    ymax: int
    xmin: int
    xmax: int

    def __post_init__(self) -> None:
        for name in _FIELDS:
            object.__setattr__(self, name, _as_int(name, getattr(self, name)))
        if self.ymin < 0 or self.xmin < 0:
            raise ValueError(f"ROI bounds must be non-negative, got {self.as_tuple()}")
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError(
                f"ROI must have ymax > ymin and xmax > xmin, got {self.as_tuple()}"
            )

    @classmethod
    def from_sequence(cls, values: Sequence[int]) -> ROI:
        """Build an ROI from ``[ymin, ymax, xmin, xmax]`` (for example from YAML)."""
        values = tuple(values)
        if len(values) != 4:
            raise ValueError(f"ROI needs 4 values (ymin, ymax, xmin, xmax), got {len(values)}")
        return cls(*values)

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the cropped region."""
        return (self.height, self.width)

    @property
    def n_pixels(self) -> int:
        return self.height * self.width

    @property
    def slices(self) -> tuple[slice, slice]:
        """Index tuple so that ``frame[roi.slices]`` crops the region."""
        return (slice(self.ymin, self.ymax), slice(self.xmin, self.xmax))

    def as_tuple(self) -> tuple[int, int, int, int]:
        """(ymin, ymax, xmin, xmax)."""
        return (self.ymin, self.ymax, self.xmin, self.xmax)

    def as_xywh(self) -> tuple[int, int, int, int]:
        """(x, y, width, height), the convention used by many plotting tools."""
        return (self.xmin, self.ymin, self.width, self.height)

    def check_fits(self, frame_shape: Sequence[int]) -> None:
        """Raise ValueError if the ROI extends past a frame of shape (H, W)."""
        height, width = frame_shape[0], frame_shape[1]
        if self.ymax > height or self.xmax > width:
            raise ValueError(
                f"ROI {self.as_tuple()} does not fit in a frame of {height} x {width}"
            )