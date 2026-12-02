"""Run configuration: frozen dataclasses, validation, YAML load and save.

Only the settings used by the walking skeleton exist so far. Unknown keys are
rejected, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import math
import numbers
import operator
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, ClassVar

import yaml
from scipy.signal import get_window

from swayfreq.io.roi import ROI

__all__ = [
    "AggregateConfig",
    "Config",
    "ConfigError",
    "GapConfig",
    "GateConfig",
    "OutputConfig",
    "SignalsConfig",
    "SourceConfig",
    "SpectraConfig",
    "TimingConfig",
    "load_config",
    "save_config",
]


class ConfigError(ValueError):
    """A configuration key or value is invalid. The message starts with its dotted path."""


# -------------------------------------------------------------------- helpers
def _mapping(data: Any, where: str, allowed: list[str]) -> dict:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    unknown = [repr(key) for key in data if key not in allowed]
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(unknown)}; allowed keys are {', '.join(allowed)}"
        )
    return dict(data)


def _number(value: Any, where: str) -> float:
    # PyYAML reads "1e-3" (no decimal point) as text, so numeric strings are accepted.
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, str)):
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    try:
        out = float(value)
    except ValueError:
        raise ConfigError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(out):
        raise ConfigError(f"{where}: expected a finite number, got {value!r}")
    return out


def _integer(value: Any, where: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise ConfigError(f"{where}: expected an integer, got {value!r}") from None


def _choice(value: Any, where: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ConfigError(f"{where}: {value!r} is not supported; choose from {', '.join(allowed)}")
    return value


def _require(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise ConfigError(f"{where}: {message}")


def _path_text(value: Any, where: str) -> str:
    if isinstance(value, (str, os.PathLike)):
        return str(os.fspath(value))
    raise ConfigError(f"{where}: expected a path, got {value!r}")


def _plain(value: Any) -> Any:
    """Convert to dicts, lists and scalars that YAML and JSON can store."""
    if isinstance(value, ROI):
        return list(value.as_tuple())
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class _Section:
    """Shared behaviour of config sections: child coercion, validation, from_dict."""

    _path: ClassVar[str] = ""
    _children: ClassVar[dict[str, type]] = {}

    def __post_init__(self) -> None:
        for name, child in self._children.items():
            value = getattr(self, name)
            if not isinstance(value, child):
                self._set(name, child.from_dict(value))
        self._validate()

    def _validate(self) -> None:
        pass

    def _set(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    def _key(self, name: str) -> str:
        return f"{self._path}.{name}" if self._path else name

    @classmethod
    def from_dict(cls, data: Mapping | None):
        """Build the section from a mapping. Missing keys take their defaults."""
        allowed = [f.name for f in fields(cls)]
        return cls(**_mapping(data, cls._path or "config", allowed))


# ------------------------------------------------------------------- sections
@dataclass(frozen=True)
class SourceConfig(_Section):
    """Video source. ``path`` may be left empty and given on the command line."""

    path: str | None = None

    _path = "source"

    def _validate(self) -> None:
        if self.path is not None:
            self._set("path", _path_text(self.path, self._key("path")))


@dataclass(frozen=True)
class GapConfig(_Section):
    """Handling of missing frames on the slot lattice."""

    method: str = "linear"
    max_missing: int = 3

    _path = "signals.timing.gap"

    def _validate(self) -> None:
        self._set("method", _choice(self.method, self._key("method"), ("linear",)))
        max_missing = _integer(self.max_missing, self._key("max_missing"))
        _require(max_missing >= 0, self._key("max_missing"), f"expected 0 or more, got {max_missing}")
        self._set("max_missing", max_missing)


@dataclass(frozen=True)
class TimingConfig(_Section):
    gap: GapConfig = field(default_factory=GapConfig)

    _path = "signals.timing"
    _children = {"gap": GapConfig}


@dataclass(frozen=True)
class SignalsConfig(_Section):
    timing: TimingConfig = field(default_factory=TimingConfig)

    _path = "signals"
    _children = {"timing": TimingConfig}


@dataclass(frozen=True)
class SpectraConfig(_Section):
    """Welch settings. ``segment_s`` is ``"auto"`` or a length in seconds."""

    segment_s: float | str = "auto"
    overlap: float = 0.5
    window: str = "hann"
    detrend: str = "linear"
    pad: int = 2
    band_hz: tuple[float, float] = (0.05, 2.0)
    guard_hz: float = 0.3

    _path = "spectra"

    def _validate(self) -> None:
        key = self._key

        if self.segment_s != "auto":
            message = f"expected 'auto' or a positive number of seconds, got {self.segment_s!r}"
            try:
                segment_s = _number(self.segment_s, key("segment_s"))
            except ConfigError:
                raise ConfigError(f"{key('segment_s')}: {message}") from None
            _require(segment_s > 0, key("segment_s"), message)
            self._set("segment_s", segment_s)

        overlap = _number(self.overlap, key("overlap"))
        _require(0.0 <= overlap < 1.0, key("overlap"), f"expected 0 <= overlap < 1, got {overlap}")
        self._set("overlap", overlap)

        _require(
            isinstance(self.window, str) and bool(self.window),
            key("window"),
            f"expected a window name, got {self.window!r}",
        )
        try:
            get_window(self.window, 8)
        except ValueError:
            raise ConfigError(
                f"{key('window')}: {self.window!r} is not a parameter-free window known to "
                "scipy.signal.get_window"
            ) from None

        self._set("detrend", _choice(self.detrend, key("detrend"), ("linear", "constant", "none")))

        pad = _integer(self.pad, key("pad"))
        _require(pad >= 1, key("pad"), f"expected 1 or more, got {pad}")
        self._set("pad", pad)

        band = self.band_hz
        _require(
            isinstance(band, (list, tuple)) and len(band) == 2,
            key("band_hz"),
            f"expected [low, high], got {band!r}",
        )
        low, high = (_number(value, key("band_hz")) for value in band)
        _require(0.0 <= low < high, key("band_hz"), f"expected 0 <= low < high, got [{low}, {high}]")
        self._set("band_hz", (low, high))

        guard_hz = _number(self.guard_hz, key("guard_hz"))
        _require(guard_hz >= 0.0, key("guard_hz"), f"expected 0 or more, got {guard_hz}")
        self._set("guard_hz", guard_hz)


@dataclass(frozen=True)
class GateConfig(_Section):
    """Pixel gate. ``alpha`` is the family-wise false-alarm probability per pixel."""

    alpha: float = 0.01

    _path = "aggregate.gate"

    def _validate(self) -> None:
        alpha = _number(self.alpha, self._key("alpha"))
        _require(0.0 < alpha < 1.0, self._key("alpha"), f"expected 0 < alpha < 1, got {alpha}")
        self._set("alpha", alpha)


@dataclass(frozen=True)
class AggregateConfig(_Section):
    gate: GateConfig = field(default_factory=GateConfig)
    policy: str = "strongest"

    _path = "aggregate"
    _children = {"gate": GateConfig}

    def _validate(self) -> None:
        self._set("policy", _choice(self.policy, self._key("policy"), ("strongest",)))


@dataclass(frozen=True)
class OutputConfig(_Section):
    dir: str = "out"
    level: str = "summary"

    _path = "output"

    def _validate(self) -> None:
        self._set("dir", _path_text(self.dir, self._key("dir")))
        self._set("level", _choice(self.level, self._key("level"), ("summary",)))


@dataclass(frozen=True)
class Config(_Section):
    """Complete run configuration.

    ``rois`` maps a name to an `ROI` (or to ``[ymin, ymax, xmin, xmax]``, which
    is converted). Instances are immutable; they are not hashable because
    ``rois`` is a dict.
    """

    source: SourceConfig = field(default_factory=SourceConfig)
    rois: dict[str, ROI] = field(default_factory=dict)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    spectra: SpectraConfig = field(default_factory=SpectraConfig)
    aggregate: AggregateConfig = field(default_factory=AggregateConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    _children = {
        "source": SourceConfig,
        "signals": SignalsConfig,
        "spectra": SpectraConfig,
        "aggregate": AggregateConfig,
        "output": OutputConfig,
    }

    def _validate(self) -> None:
        rois = {} if self.rois is None else self.rois
        if not isinstance(rois, Mapping):
            raise ConfigError(
                "rois: expected a mapping of name to [ymin, ymax, xmin, xmax], "
                f"got {type(rois).__name__}"
            )
        out: dict[str, ROI] = {}
        for name, value in rois.items():
            if not isinstance(name, str) or not name:
                raise ConfigError(f"rois: names must be non-empty text, got {name!r}")
            if isinstance(value, ROI):
                out[name] = value
                continue
            try:
                out[name] = ROI.from_sequence(value)
            except (TypeError, ValueError) as err:
                raise ConfigError(f"rois.{name}: {err}") from None
        self._set("rois", out)

    def to_dict(self) -> dict:
        """Nested dict of plain types, in field order, suitable for YAML or JSON."""
        return _plain(self)


# ----------------------------------------------------------------------- YAML
def load_config(path: str | os.PathLike) -> Config:
    """Read a YAML file into a validated `Config`. An empty file gives the defaults."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: not valid YAML: {err}") from err
    return Config.from_dict(data)


def save_config(config: Config, path: str | os.PathLike) -> None:
    """Write a `Config` as YAML, every setting spelled out."""
    text = yaml.safe_dump(config.to_dict(), sort_keys=False)
    Path(path).write_text(text, encoding="utf-8")