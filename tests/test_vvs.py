import numpy as np
import pytest

import videogen as vg
from swayfreq import ROI, Signals, VideoSource, extract_vvs
from swayfreq.config import GapConfig

N_SLOTS = 60
MISSING = [7, 8, 20, 30, 31, 32, 33]  # gaps of 2, 1 and 4 missing frames
PRESENT = np.setdiff1d(np.arange(N_SLOTS), MISSING)
ROW = {int(s): i for i, s in enumerate(PRESENT)}  # slot -> decoded frame index
ROI_A = ROI(8, 40, 10, 50)


@pytest.fixture(scope="module")
def gappy(tmp_path_factory):
    path = tmp_path_factory.mktemp("vvs") / "gappy.mp4"
    vg.write_video(path, vg.luma_frames(PRESENT), slots=PRESENT)
    _, key, luma = vg.decode_luma(path)
    pixels = luma[(slice(None), *ROI_A.slices)].reshape(len(PRESENT), -1).astype(np.float32)
    return path, key, pixels


def test_signals_on_the_lattice(gappy):
    path, key, pixels = gappy
    s = extract_vvs(path, ROI_A)
    assert isinstance(s, Signals)
    assert s.values.shape == (N_SLOTS, ROI_A.n_pixels) and s.values.dtype == np.float32
    assert s.grid == ROI_A.shape
    assert s.roi == ROI_A
    assert s.fs == pytest.approx(20.0, abs=1e-6)

    expected_observed = np.zeros(N_SLOTS, dtype=bool)
    expected_observed[PRESENT] = True
    np.testing.assert_array_equal(s.observed, expected_observed)
    np.testing.assert_array_equal(s.values[PRESENT], pixels)

    expected_valid = np.ones(N_SLOTS, dtype=bool)
    expected_valid[30:34] = False
    np.testing.assert_array_equal(s.valid, expected_valid)
    assert np.isnan(s.values[30:34]).all()
    assert np.isfinite(s.values[expected_valid]).all()

    np.testing.assert_array_equal(s.keyframe_slots, PRESENT[key])
    assert s.keyframe_slots[0] == 0


def test_short_gaps_are_linearly_interpolated(gappy):
    path, _, pixels = gappy
    s = extract_vvs(path, ROI_A)
    before, after = pixels[ROW[6]], pixels[ROW[9]]
    np.testing.assert_allclose(s.values[7], (2 * before + after) / 3, atol=1e-3)
    np.testing.assert_allclose(s.values[8], (before + 2 * after) / 3, atol=1e-3)
    np.testing.assert_allclose(s.values[20], (pixels[ROW[19]] + pixels[ROW[21]]) / 2, atol=1e-3)


def test_timing_report_and_metadata(gappy):
    path, _, _ = gappy
    s = extract_vvs(path, ROI_A)
    report = s.timing
    assert (report.n_frames, report.n_slots) == (len(PRESENT), N_SLOTS)
    assert (report.n_gaps, report.n_missing, report.max_missing) == (3, 7, 4)
    assert report.gap_sizes == {1: 1, 2: 1, 4: 1}
    assert report.gap_fraction == pytest.approx(7 / 60)
    assert report.fs == s.fs
    assert s.video.codec == "mpeg4" and s.video.raw_luma is True


def test_gap_config_controls_the_cap(gappy):
    path, _, _ = gappy
    s = extract_vvs(path, ROI_A, gap=GapConfig(max_missing=4))
    assert s.valid.all() and np.isfinite(s.values).all()
    s = extract_vvs(path, ROI_A, gap=GapConfig(max_missing=0))
    np.testing.assert_array_equal(s.valid, s.observed)


def test_accepts_a_video_source_and_defaults_to_the_whole_frame(gappy):
    path, _, _ = gappy
    s = extract_vvs(VideoSource(path))
    assert s.grid == (48, 64) and s.roi == ROI(0, 48, 0, 64)


def test_max_frames(gappy):
    path, _, _ = gappy
    s = extract_vvs(path, ROI_A, max_frames=10)  # frames at slots 0-6 and 9-11
    assert s.n_samples == 12
    assert s.timing.n_frames == 10