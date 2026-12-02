"""swayfreq: sway frequency of vibrating objects from video."""

from importlib.metadata import PackageNotFoundError, version
from swayfreq.config import Config, ConfigError, load_config, save_config
from swayfreq.io.roi import ROI

try:
    __version__ = version("swayfreq")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

__all__ = ["Config", "ConfigError", "ROI", "__version__", "load_config", "save_config"]