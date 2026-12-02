import numpy as np
import pytest

from swayfreq import synthetic as syn
from swayfreq.io.timing import fit_lattice, timing_report


def cliff_missing():
    """66 gaps (37 of one frame, 21 of two, 8 of three): 103 missing slots out of 6004."""
    sizes = np.random.default_rng(0).permutation([1] * 37 + [2] * 21 + [3] * 8)
    starts = 50 + 90 * np.arange(66)
    return np.concatenate([np.arange(s, s + k) for s, k in zip(starts, sizes)])


def test_regular_clock():
    t, slot = syn.timestamps(200, 20.0, t0=3.0)
    fit = fit_lattice(t)
    np.testing.assert_array_equal(fit.slot, slot)
    assert fit.slot.dtype == np.int64
    assert fit.fs == pytest.approx(20.0, rel=1e-9)
    assert fit.period == pytest.approx(0.05, rel=1e-9)
    assert fit.t0 == pytest.approx(3.0, abs=1e-9)
    assert np.abs(fit.residual).max() < 1e-9


def test_two_frames_are_enough():
    fit = fit_lattice([1.0, 1.04])
    assert fit.fs == pytest.approx(25.0)
    np.testing.assert_array_equal(fit.slot, [0, 1])


def test_gappy_clock_like_cliff_test(rng):
    t, slot = syn.timestamps(6004, 20.0, missing=cliff_missing(), jitter=0.34e-3, rng=rng)
    fit = fit_lattice(t)
    np.testing.assert_array_equal(fit.slot, slot)
    assert fit.fs == pytest.approx(20.0, abs=1e-4)

    report = timing_report(t, fit)
    assert (report.n_frames, report.n_slots) == (5901, 6004)
    assert (report.n_gaps, report.n_missing, report.max_missing) == (66, 103, 3)
    assert report.gap_sizes == {1: 37, 2: 21, 3: 8}
    assert report.gap_fraction == pytest.approx(103 / 6004)
    assert report.fs == fit.fs
    assert report.fs_frame_count == pytest.approx(19.657, abs=2e-3)  # frames / duration misleads
    assert report.duration_s == pytest.approx(300.15, abs=0.01)
    assert report.residual_std_s == pytest.approx(0.34e-3, rel=0.1)
    assert report.residual_max_s < 3e-3


def test_millisecond_stamps_like_trout():
    fs = 30.007
    t, slot = syn.timestamps(1800, fs, quantum=1e-3)
    assert 1 / np.median(np.diff(t)) == pytest.approx(30.303, abs=0.01)
    fit = fit_lattice(t)
    np.testing.assert_array_equal(fit.slot, slot)
    assert fit.fs == pytest.approx(fs, abs=1e-3)
    assert np.abs(fit.residual).max() < 1e-3


def test_refit_corrects_a_long_gap_that_the_median_misjudges():
    fs = 30.007
    t, slot = syn.timestamps(1800, fs, missing=np.arange(600, 659), quantum=1e-3)
    dt = np.diff(t)
    assert round(dt[599] / np.median(dt)) == 61  # the first guess is one slot too many
    fit = fit_lattice(t)
    assert fit.slot[600] - fit.slot[599] == 60
    np.testing.assert_array_equal(fit.slot, slot)
    assert fit.fs == pytest.approx(fs, abs=1e-3)


@pytest.mark.parametrize(
    "bad",
    [
        [0.0],
        [0.0, 0.05, 0.05, 0.10],          # repeated stamp
        [0.0, 0.10, 0.05, 0.15],          # goes backwards
        [0.0, np.nan, 0.10],
        [[0.0, 0.05], [0.10, 0.15]],
    ],
)
def test_bad_timestamps_raise(bad):
    with pytest.raises(ValueError):
        fit_lattice(bad)


def test_report_keyframe_period_uses_elapsed_time():
    t, slot = syn.timestamps(6004, 20.0, missing=cliff_missing())
    fit = fit_lattice(t)
    key = np.zeros(t.size, dtype=bool)
    key[::80] = True  # a keyframe every 80 frames, as in cliff-test
    report = timing_report(t, fit, key)
    expected = np.diff(slot[::80]).mean() / 20.0
    assert report.n_keyframes == 74
    assert report.keyframe_period_s == pytest.approx(expected, rel=1e-6)
    assert report.keyframe_period_s > 4.0  # 80 frames plus the gaps between them
    assert report.keyframe_line_hz == pytest.approx(1 / expected, rel=1e-6)
    assert 0.24 < report.keyframe_line_hz < 0.25


def test_report_without_keyframes():
    t, _ = syn.timestamps(100, 20.0)
    report = timing_report(t, fit_lattice(t))
    assert report.n_keyframes == 0
    assert report.keyframe_period_s is None and report.keyframe_line_hz is None
    assert (report.n_gaps, report.n_missing, report.max_missing) == (0, 0, 0)
    assert report.gap_sizes == {}


def test_report_shape_mismatch_raises():
    t, _ = syn.timestamps(100, 20.0)
    fit = fit_lattice(t)
    with pytest.raises(ValueError):
        timing_report(t[:-1], fit)
    with pytest.raises(ValueError):
        timing_report(t, fit, np.zeros(5, dtype=bool))