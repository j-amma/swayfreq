"""Specification for swayfreq.config (W1, minimal). Written before the module."""

import pytest

from swayfreq import ROI
from swayfreq.config import Config, ConfigError, SpectraConfig, load_config, save_config

YAML_TEXT = """\
source: {path: cliff-test.MP4}
rois: {tree: [800, 1200, 1500, 1900]}
signals:
  timing: {gap: {method: linear, max_missing: 3}}
spectra:
  segment_s: auto
  overlap: 0.5
  window: hann
  detrend: linear
  pad: 2
  band_hz: [0.05, 2.0]
  guard_hz: 0.3
aggregate:
  gate: {alpha: 1e-3}
  policy: strongest
output: {level: summary, dir: out/}
"""


def test_defaults_follow_the_design():
    c = Config()
    assert c.source.path is None
    assert c.rois == {}
    assert (c.signals.timing.gap.method, c.signals.timing.gap.max_missing) == ("linear", 3)
    s = c.spectra
    assert (s.segment_s, s.overlap, s.window, s.detrend, s.pad) == ("auto", 0.5, "hann", "linear", 2)
    assert s.band_hz == (0.05, 2.0)
    assert s.guard_hz == 0.3
    assert c.aggregate.gate.alpha == 0.01
    assert c.aggregate.policy == "strongest"
    assert (c.output.dir, c.output.level) == ("out", "summary")


def test_from_dict_overrides_only_what_is_given():
    c = Config.from_dict(
        {
            "source": {"path": "clip.mp4"},
            "rois": {"tree": [800, 1200, 1500, 1900]},
            "spectra": {"segment_s": 90, "band_hz": [0.1, 1.5]},
        }
    )
    assert c.source.path == "clip.mp4"
    assert c.rois == {"tree": ROI(800, 1200, 1500, 1900)}
    assert c.spectra.segment_s == 90.0 and isinstance(c.spectra.segment_s, float)
    assert c.spectra.band_hz == (0.1, 1.5)
    assert c.spectra.pad == 2
    assert c.aggregate == Config().aggregate


@pytest.mark.parametrize("data", [None, {}, {"spectra": None}, {"signals": {"timing": None}}])
def test_empty_or_null_sections_give_defaults(data):
    assert Config.from_dict(data) == Config()


def test_to_dict_uses_plain_types_in_field_order():
    d = Config.from_dict({"rois": {"tree": (0, 4, 0, 4)}}).to_dict()
    assert list(d) == ["source", "rois", "signals", "spectra", "aggregate", "output"]
    assert d["rois"] == {"tree": [0, 4, 0, 4]} and isinstance(d["rois"]["tree"], list)
    assert d["spectra"]["band_hz"] == [0.05, 2.0] and isinstance(d["spectra"]["band_hz"], list)
    assert d["signals"] == {"timing": {"gap": {"method": "linear", "max_missing": 3}}}


def test_dict_round_trip():
    c = Config.from_dict(
        {"source": {"path": "a.mp4"}, "rois": {"a": [0, 4, 0, 4], "b": [10, 20, 30, 40]},
         "spectra": {"segment_s": 45.5}}
    )
    assert Config.from_dict(c.to_dict()) == c


def test_yaml_round_trip(tmp_path):
    c = Config.from_dict({"rois": {"tree": [800, 1200, 1500, 1900]}, "spectra": {"pad": 4}})
    path = tmp_path / "config.yaml"
    save_config(c, path)
    assert load_config(path) == c


def test_load_yaml_text(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(YAML_TEXT, encoding="utf-8")
    c = load_config(path)
    assert c.source.path == "cliff-test.MP4"
    assert c.rois["tree"] == ROI(800, 1200, 1500, 1900)
    assert c.spectra.segment_s == "auto"
    assert c.aggregate.gate.alpha == pytest.approx(1e-3)  # "1e-3" may arrive as text
    assert c.output.dir == "out/"


def test_empty_yaml_file_gives_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == Config()


def test_numeric_strings_are_accepted():
    c = Config.from_dict({"aggregate": {"gate": {"alpha": "1e-3"}}})
    assert c.aggregate.gate.alpha == 0.001


@pytest.mark.parametrize(
    "data, match",
    [
        ({"spectre": {}}, "config.*spectre"),
        ({"compute": {"preset": "laptop"}}, "config.*compute"),  # designed, not implemented yet
        ({"spectra": {"segmnt_s": 60}}, "spectra.*segmnt_s"),
        ({"signals": {"timing": {"gap": {"metod": "linear"}}}}, r"signals\.timing\.gap.*metod"),
    ],
)
def test_unknown_keys_are_rejected(data, match):
    with pytest.raises(ConfigError, match=match):
        Config.from_dict(data)


@pytest.mark.parametrize(
    "data, match",
    [
        ({"spectra": [1, 2]}, "spectra"),
        ({"spectra": {"overlap": 1.0}}, r"spectra\.overlap"),
        ({"spectra": {"overlap": -0.1}}, r"spectra\.overlap"),
        ({"spectra": {"overlap": True}}, r"spectra\.overlap"),
        ({"spectra": {"pad": 0}}, r"spectra\.pad"),
        ({"spectra": {"pad": 1.5}}, r"spectra\.pad"),
        ({"spectra": {"segment_s": 0}}, r"spectra\.segment_s"),
        ({"spectra": {"segment_s": "automatic"}}, r"spectra\.segment_s"),
        ({"spectra": {"band_hz": [2.0, 0.05]}}, r"spectra\.band_hz"),
        ({"spectra": {"band_hz": [0.05]}}, r"spectra\.band_hz"),
        ({"spectra": {"guard_hz": -1}}, r"spectra\.guard_hz"),
        ({"spectra": {"window": "bogus"}}, r"spectra\.window"),
        ({"spectra": {"detrend": "quadratic"}}, r"spectra\.detrend"),
        ({"signals": {"timing": {"gap": {"method": "spline"}}}}, r"signals\.timing\.gap\.method"),
        ({"signals": {"timing": {"gap": {"max_missing": -1}}}}, r"signals\.timing\.gap\.max_missing"),
        ({"aggregate": {"gate": {"alpha": 0}}}, r"aggregate\.gate\.alpha"),
        ({"aggregate": {"gate": {"alpha": 1.5}}}, r"aggregate\.gate\.alpha"),
        ({"aggregate": {"policy": "loudest"}}, r"aggregate\.policy"),
        ({"output": {"level": "everything"}}, r"output\.level"),
        ({"source": {"path": 5}}, r"source\.path"),
    ],
)
def test_bad_values_name_the_key(data, match):
    with pytest.raises(ConfigError, match=match):
        Config.from_dict(data)


@pytest.mark.parametrize(
    "rois, match",
    [
        ({"tree": [10, 5, 0, 4]}, r"rois\.tree"),
        ({"tree": [0, 5, 0]}, r"rois\.tree"),
        ({"tree": 7}, r"rois\.tree"),
        ([[0, 5, 0, 4]], "rois"),
        ({1: [0, 5, 0, 4]}, "rois"),
    ],
)
def test_bad_rois_are_rejected(rois, match):
    with pytest.raises(ConfigError, match=match):
        Config.from_dict({"rois": rois})


def test_top_level_must_be_a_mapping():
    with pytest.raises(ConfigError, match="config"):
        Config.from_dict([1, 2])


def test_invalid_yaml_raises_config_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("spectra: [1, 2", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_config_error_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


def test_direct_construction_validates_and_coerces():
    with pytest.raises(ConfigError, match=r"spectra\.pad"):
        SpectraConfig(pad=0)
    assert Config(spectra={"pad": 4}).spectra.pad == 4


def test_frozen():
    c = Config()
    with pytest.raises(AttributeError):
        c.spectra.pad = 4