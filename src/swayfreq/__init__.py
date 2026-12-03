"""swayfreq: sway frequency of vibrating objects from video."""

from importlib.metadata import PackageNotFoundError, version
from swayfreq.config import Config, ConfigError, load_config, save_config
from swayfreq.io.roi import ROI
from swayfreq.io.video import VideoSource
from swayfreq.results import Signals, Spectra
from swayfreq.spectra.welch import welch_spectra
from swayfreq.signals.vvs import extract_vvs

try:
    __version__ = version("swayfreq")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "Config",
    "ConfigError",
    "ROI",
    "Signals",
    "Spectra",
    "VideoSource",
    "__version__",
    "extract_vvs",
    "load_config",
    "save_config",
    "welch_spectra",
]