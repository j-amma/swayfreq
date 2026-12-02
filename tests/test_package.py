import swayfreq
from swayfreq.io.roi import ROI


def test_version_is_a_nonempty_string():
    assert isinstance(swayfreq.__version__, str) and swayfreq.__version__


def test_roi_is_exported_at_top_level():
    assert swayfreq.ROI is ROI