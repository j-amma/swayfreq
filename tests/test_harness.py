import numpy as np
import pytest

import harness as h


def test_five_minute_record_gives_nine_segments():
    assert h.n_segments(h.N, h.FS) == 9


def test_welch_grid(rng):
    f, pxx = h.welch_psd(rng.standard_normal((h.N, 3)), h.FS)
    assert f[0] == 0.0
    assert f[-1] == pytest.approx(h.FS / 2)
    assert f[1] - f[0] == pytest.approx(1 / (2 * h.SEG_S))
    assert pxx.shape == (f.size, 3)


def test_record_shorter_than_segment_raises():
    with pytest.raises(ValueError):
        h.welch_psd(np.zeros(100), h.FS)


def test_white_noise_level(rng):
    # one-sided density of white noise is 2 * sigma^2 / fs
    sigma = 3.0
    f, pxx = h.welch_psd(sigma * rng.standard_normal((h.N, 50)), h.FS)
    interior = (f > 0.1) & (f < h.FS / 2 - 0.1)
    assert pxx[interior].mean() == pytest.approx(2 * sigma**2 / h.FS, rel=0.03)


def test_parseval(rng):
    sigma = 3.0
    f, pxx = h.welch_psd(sigma * rng.standard_normal((h.N, 50)), h.FS)
    assert h.integrate_psd(f, pxx).mean() == pytest.approx(sigma**2, rel=0.03)


def test_sine_power_peak_bin_and_parabolic_refinement():
    f0 = 0.6 + 0.37 / h.SEG_S  # off a bin centre
    amp = 2.0
    t = np.arange(h.N) / h.FS
    f, pxx = h.welch_psd(amp * np.sin(2 * np.pi * f0 * t), h.FS)
    df = f[1] - f[0]

    assert h.integrate_psd(f, pxx, (f0 - 0.05, f0 + 0.05)) == pytest.approx(amp**2 / 2, rel=0.02)

    k = h.peak_bin(f, pxx)
    assert abs(f[k] - f0) <= df / 2 + 1e-12
    f_par = h.parabolic_peak(f, pxx, k)
    assert abs(f_par - f0) < 0.1 * df
    assert abs(f_par - f0) < abs(f[k] - f0)


def test_parabolic_peak_is_exact_for_a_log_parabola():
    f = 0.1 * np.arange(11)
    pxx = np.exp(-50.0 * (f - 0.53) ** 2)
    k = int(np.argmax(pxx))
    assert h.parabolic_peak(f, pxx, k) == pytest.approx(0.53, abs=1e-12)
    assert h.parabolic_peak(f, pxx, 0) == f[0]


def test_peak_bin_ignores_power_outside_the_band():
    f = np.linspace(0.0, 5.0, 501)
    pxx = np.ones_like(f)
    pxx[1] = 100.0     # 0.01 Hz, below the band
    pxx[60] = 10.0     # 0.60 Hz
    assert h.peak_bin(f, pxx, band=(0.05, 2.0)) == 60


def test_loglog_slope_on_exact_power_law():
    f = np.linspace(0.01, 10.0, 500)
    assert h.loglog_slope(f, 3.0 * f**-2.0, (0.01, 10.0)) == pytest.approx(-2.0, abs=1e-9)