"""Specification for swayfreq.synthetic (W1). Written before the module exists."""

import numpy as np
import pytest
from scipy import signal
from scipy.integrate import trapezoid

import harness as h

FS = h.FS
AR2 = dict(fs=FS, f0=0.6, zeta=0.02)  # natural frequency (Hz), damping ratio


@pytest.fixture(scope="module")
def syn():
    import swayfreq.synthetic as module

    return module


# ----------------------------------------------------------------------- sine
def test_sine_values(syn):
    x = syn.sine(200, FS, 0.5, amplitude=2.0, phase=0.3)
    t = np.arange(200) / FS
    assert x.shape == (200,) and x.dtype == np.float64
    np.testing.assert_allclose(x, 2.0 * np.sin(2 * np.pi * 0.5 * t + 0.3), atol=1e-12)


# ---------------------------------------------------------------------- AR(2)
def test_ar2_poles_follow_the_damped_oscillator(syn):
    # poles of a damped oscillator sampled at fs: z = exp((-zeta*w0 +/- i*w0*sqrt(1-zeta^2)) / fs)
    r, theta = syn.ar2_poles(**AR2)
    w0 = 2 * np.pi * 0.6 / FS
    assert r == pytest.approx(np.exp(-0.02 * w0), rel=1e-12)
    assert theta == pytest.approx(w0 * np.sqrt(1 - 0.02**2), rel=1e-12)


def test_ar2_variance_matches_impulse_response(syn):
    # x[t] = a1 x[t-1] + a2 x[t-2] + e[t], a1 = 2 r cos(theta), a2 = -r^2, var(e) = 1
    r, theta = syn.ar2_poles(**AR2)
    impulse = np.zeros(20_000)
    impulse[0] = 1.0
    hresp = signal.lfilter([1.0], [1.0, -2 * r * np.cos(theta), r * r], impulse)
    assert syn.ar2_variance(**AR2) == pytest.approx(np.sum(hresp**2), rel=1e-8)


def test_ar2_psd_integrates_to_the_variance(syn):
    f = np.linspace(0.0, FS / 2, 200_001)
    s = syn.ar2_psd(f, sigma=2.0, **AR2)  # one-sided density, process std = sigma
    assert s.shape == f.shape and np.all(s > 0)
    assert trapezoid(s, f) == pytest.approx(4.0, rel=1e-6)


def test_ar2_peak_frequency_is_the_psd_maximum(syn):
    f = np.linspace(0.0, FS / 2, 200_001)
    f_pk = syn.ar2_peak_frequency(**AR2)
    assert abs(f[np.argmax(syn.ar2_psd(f, **AR2))] - f_pk) <= f[1] - f[0]
    assert 0.99 * 0.6 < f_pk < 0.6  # slightly below the natural frequency


def test_ar2_oscillator_is_reproducible(syn):
    a = syn.ar2_oscillator(1000, rng=np.random.default_rng(1), **AR2)
    b = syn.ar2_oscillator(1000, rng=np.random.default_rng(1), **AR2)
    c = syn.ar2_oscillator(1000, rng=np.random.default_rng(2), **AR2)
    assert a.shape == (1000,) and a.dtype == np.float64
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_ar2_oscillator_variance(syn, rng):
    x = syn.ar2_oscillator(1_000_000, rng=rng, sigma=2.0, **AR2)
    assert x.var() == pytest.approx(4.0, rel=0.10)


def test_ar2_oscillator_starts_stationary(syn, rng):
    # a zero initial state without burn-in would make the first sample far too small
    first = np.array([syn.ar2_oscillator(8, rng=rng, **AR2)[0] for _ in range(400)])
    assert first.var() == pytest.approx(1.0, rel=0.30)


def test_ar2_oscillator_spectrum_matches_theory(syn, rng):
    x = syn.ar2_oscillator(200_000, rng=rng, **AR2)
    f, pxx = h.welch_psd(x, FS)
    assert abs(f[h.peak_bin(f, pxx)] - syn.ar2_peak_frequency(**AR2)) < 0.02
    tail = (f >= 1.0) & (f <= 5.0)  # away from the peak, where Welch smoothing is negligible
    ratio = pxx[tail] / syn.ar2_psd(f[tail], **AR2)
    assert ratio.mean() == pytest.approx(1.0, abs=0.05)


# ------------------------------------------------------------ power-law noise
def test_power_law_psd_normalisation(syn):
    # S(f) = sigma^2 (f/df)^-a / (df * sum_{j=1..n//2} j^-a), df = fs/n
    n = 4096
    df = FS / n
    f = df * np.arange(1, n // 2 + 1)
    for exponent in (0.0, 1.0, 2.0):
        s = syn.power_law_psd(f, FS, n, exponent, sigma=1.5)
        assert np.sum(s) * df == pytest.approx(1.5**2, rel=1e-9)
        assert h.loglog_slope(f, s, (f[0], f[-1])) == pytest.approx(-exponent, abs=1e-9)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_power_law_noise_slope_and_level(syn, rng, exponent):
    x = syn.power_law_noise(h.N, 200, FS, exponent, rng)
    assert x.shape == (h.N, 200) and x.dtype == np.float64
    f, pxx = h.welch_psd(x, FS)
    mean = pxx.mean(axis=1)
    band = (0.2, 5.0)
    assert h.loglog_slope(f, mean, band) == pytest.approx(-exponent, abs=0.1)
    m = h.band_mask(f, band)
    ratio = mean[m] / syn.power_law_psd(f[m], FS, h.N, exponent)
    assert ratio.mean() == pytest.approx(1.0, abs=0.1)


def test_power_law_noise_mean_and_variance(syn, rng):
    sigma = 1.5
    x = syn.power_law_noise(4096, 1000, FS, 2.0, rng, sigma=sigma)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-9)  # no DC component
    var = x.var(axis=0)
    assert var.mean() == pytest.approx(sigma**2, rel=0.10)
    # the expected variance is sigma^2; columns must NOT be rescaled to it one by one
    assert var.std() > 0.2 * sigma**2


def test_power_law_noise_reproducible_with_independent_columns(syn):
    a = syn.power_law_noise(6000, 2, FS, 0.0, np.random.default_rng(3))
    b = syn.power_law_noise(6000, 2, FS, 0.0, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    assert abs(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) < 0.065


# ------------------------------------------------------ distortion and drift
def test_quadratic_distortion_adds_a_second_harmonic(syn):
    f0 = 0.4 + 0.37 / h.SEG_S
    amp, eps = 1.0, 0.4
    x = syn.sine(h.N, FS, f0, amplitude=amp)
    y = syn.quadratic_distortion(x, eps)
    np.testing.assert_allclose(y, x + eps * x**2)
    np.testing.assert_array_equal(syn.quadratic_distortion(x, 0.0), x)

    f, pxx = h.welch_psd(y, FS)
    p1 = h.integrate_psd(f, pxx, (f0 - 0.05, f0 + 0.05))
    p2 = h.integrate_psd(f, pxx, (2 * f0 - 0.05, 2 * f0 + 0.05))
    assert p1 == pytest.approx(amp**2 / 2, rel=0.02)
    assert p2 / p1 == pytest.approx((eps * amp / 2) ** 2, rel=0.05)


def test_brightness_drift_ramp_and_step(syn):
    n = 1000
    d = syn.brightness_drift(n, FS, ramp=5.0, step=-3.0, step_time=20.0)
    assert d.shape == (n,)
    assert d[0] == 0.0
    assert d[-1] == pytest.approx(5.0 - 3.0)
    k = int(round(20.0 * FS))  # first sample at or after the step
    assert d[k] - d[k - 1] == pytest.approx(-3.0 + 5.0 / (n - 1))
    np.testing.assert_allclose(np.delete(np.diff(d), k - 1), 5.0 / (n - 1), atol=1e-9)


def test_brightness_drift_defaults_to_zero(syn):
    np.testing.assert_array_equal(syn.brightness_drift(100, FS), np.zeros(100))


# ------------------------------------------------------------------------ mix
def test_mix_combines_sources_per_pixel(syn, rng):
    sources = rng.standard_normal((50, 2))                  # (T, C)
    gains = np.array([[1.0, 0.0, 0.5], [0.0, 2.0, -0.5]])   # (C, P)
    noise = 0.1 * rng.standard_normal((50, 3))              # (T, P)
    out = syn.mix(sources, gains, noise=noise, offset=100.0)
    assert out.shape == (50, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out, sources @ gains + noise + 100.0, rtol=1e-5, atol=1e-4)


def test_mix_accepts_a_single_source(syn, rng):
    source = rng.standard_normal(50)
    gains = np.array([1.0, -1.0, 0.0])
    out = syn.mix(source, gains)
    np.testing.assert_allclose(out, np.outer(source, gains), rtol=1e-5, atol=1e-6)


def test_mix_shape_mismatch_raises(syn):
    with pytest.raises(ValueError):
        syn.mix(np.zeros((50, 2)), np.zeros((3, 4)))


# ----------------------------------------------------------------- timestamps
def test_timestamps_regular(syn):
    t, slot = syn.timestamps(100, FS)
    np.testing.assert_array_equal(slot, np.arange(100))
    np.testing.assert_allclose(t, np.arange(100) / FS, atol=1e-12)


def test_timestamps_with_missing_slots(syn):
    t, slot = syn.timestamps(50, FS, missing=[5, 6, 20], t0=3.0)
    assert len(t) == len(slot) == 47
    assert not np.isin([5, 6, 20], slot).any()
    np.testing.assert_allclose(t, 3.0 + slot / FS, atol=1e-12)
    steps = np.round(np.diff(t) * FS).astype(int)
    assert sorted(steps[steps > 1].tolist()) == [2, 3]


def test_quantised_timestamps_mislead_the_median_but_not_a_line_fit(syn):
    fs = 30.007
    t, slot = syn.timestamps(1800, fs, quantum=1e-3)
    np.testing.assert_allclose(t / 1e-3, np.round(t / 1e-3), atol=1e-6)
    assert 1 / np.median(np.diff(t)) == pytest.approx(30.303, abs=0.01)
    assert 1 / np.polyfit(slot, t, 1)[0] == pytest.approx(fs, abs=1e-3)


def test_timestamps_jitter(syn, rng):
    t, slot = syn.timestamps(2000, FS, jitter=0.5e-3, rng=rng)
    assert (t - slot / FS).std() == pytest.approx(0.5e-3, rel=0.15)
    with pytest.raises(ValueError):
        syn.timestamps(10, FS, jitter=1e-3)  # jitter needs an rng


# ----------------------------------------------------------- input validation
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(fs=FS, f0=0.6, zeta=0.0),
        dict(fs=FS, f0=0.6, zeta=1.0),
        dict(fs=FS, f0=10.0, zeta=0.02),   # at Nyquist
        dict(fs=FS, f0=-0.6, zeta=0.02),
        dict(fs=0.0, f0=0.6, zeta=0.02),
    ],
)
def test_ar2_rejects_parameters_outside_the_underdamped_range(syn, kwargs):
    with pytest.raises(ValueError):
        syn.ar2_poles(**kwargs)


def test_power_law_noise_needs_two_samples(syn, rng):
    with pytest.raises(ValueError):
        syn.power_law_noise(1, 3, FS, 1.0, rng)


def test_power_law_noise_odd_length(syn, rng):
    x = syn.power_law_noise(4095, 500, FS, 1.0, rng, sigma=2.0)
    assert x.shape == (4095, 500)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-9)
    assert x.var(axis=0).mean() == pytest.approx(4.0, rel=0.10)


def test_brightness_drift_step_needs_a_time_inside_the_record(syn):
    with pytest.raises(ValueError):
        syn.brightness_drift(100, FS, step=2.0)
    with pytest.raises(ValueError):
        syn.brightness_drift(100, FS, step=2.0, step_time=60.0)  # the record is 5 s long


def test_mix_noise_shape_mismatch_raises(syn):
    with pytest.raises(ValueError):
        syn.mix(np.zeros((50, 2)), np.zeros((2, 3)), noise=np.zeros((50, 4)))


def test_timestamps_rejects_slots_outside_the_record(syn):
    with pytest.raises(ValueError):
        syn.timestamps(10, FS, missing=[10])