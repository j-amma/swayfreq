"""Specification for swayfreq.spectra.welch (W3). The reference is scipy.signal.welch."""

import numpy as np
import pytest
from scipy import signal

import harness as h
from swayfreq import ROI, Signals, Spectra, welch_spectra
from swayfreq.config import SpectraConfig
from swayfreq.spectra import welch as welch_module
from swayfreq.spectra.engines import rfft_band_power
from swayfreq.spectra.welch import auto_segment_s

FS = h.FS


def make(values, fs=FS, **kwargs):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    return Signals(values=values, fs=fs, **kwargs)


def noisy(rng, n=h.N, p=6, offset=100.0, sigma=5.0, fs=FS):
    """Brightness-like pixels: an offset, white noise and a shared 0.61 Hz sine."""
    t = np.arange(n)[:, None] / fs
    return offset + sigma * rng.standard_normal((n, p)) + 2.0 * np.sin(2 * np.pi * 0.61 * t)


def reference(values, fs, nperseg, noverlap, nfft, window, detrend):
    return signal.welch(
        np.asarray(values, dtype=np.float64),
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False if detrend == "none" else detrend,
        scaling="density",
        axis=0,
    )


def rows(f_ref, spectra):
    """Rows of a full reference spectrum that correspond to spectra.freq."""
    lo = int(np.argmin(np.abs(f_ref - spectra.freq[0])))
    sel = slice(lo, lo + spectra.n_freq)
    np.testing.assert_allclose(spectra.freq, f_ref[sel], rtol=0, atol=1e-9)
    return sel


def assert_psd_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-7 * float(np.max(expected)))


# ------------------------------------------------------------ equivalence
def test_defaults_match_scipy_welch(rng):
    s = make(noisy(rng))
    spectra = welch_spectra(s)
    assert isinstance(spectra, Spectra)
    assert spectra.psd.dtype == np.float32 and spectra.psd.shape == (277, 6)
    assert (spectra.nperseg, spectra.nfft) == (1200, 2400)
    assert (spectra.n_segments, spectra.n_dropped) == (9, 0)
    assert spectra.segment_s == pytest.approx(60.0)
    assert spectra.df == pytest.approx(1 / 120)
    assert spectra.resolution_hz == pytest.approx(1 / 60)
    assert spectra.enbw_hz == pytest.approx(1.5 / 60)  # Hann
    assert spectra.freq[0] == 0.0
    assert spectra.freq[-1] == pytest.approx(2.3)  # band top 2.0 plus guard 0.3

    f_ref, p_ref = h.welch_psd(s.values, FS)
    assert_psd_close(spectra.psd, p_ref[rows(f_ref, spectra)])


@pytest.mark.parametrize(
    "fs, settings",
    [
        (20.0, dict(segment_s=45.5, overlap=0.75, window="hamming", detrend="constant", pad=1)),
        (
            20.0,
            dict(segment_s=30, overlap=0.0, window="boxcar", detrend="none", pad=3,
                 band_hz=(0.5, 5.0), guard_hz=1.0),
        ),
        (30.007, dict(segment_s=20, overlap=0.5, window="blackman", detrend="linear", pad=2)),
        (  # odd FFT length, every bin up to the top
            20.0,
            dict(segment_s=30.05, overlap=0.5, window="hann", detrend="linear", pad=1,
                 band_hz=(0.0, 10.0), guard_hz=0.0),
        ),
    ],
)
def test_other_settings_match_scipy_welch(rng, fs, settings):
    cfg = SpectraConfig(**settings)
    n = 4000
    s = make(noisy(rng, n=n, p=4, offset=20.0, fs=fs), fs=fs)
    spectra = welch_spectra(s, cfg)

    nperseg = int(round(cfg.segment_s * fs))
    noverlap = int(round(cfg.overlap * nperseg))
    f_ref, p_ref = reference(
        s.values, fs, nperseg, noverlap, cfg.pad * nperseg, cfg.window, cfg.detrend
    )
    assert (spectra.nperseg, spectra.nfft) == (nperseg, cfg.pad * nperseg)
    assert spectra.n_segments == (n - noverlap) // (nperseg - noverlap)
    assert_psd_close(spectra.psd, p_ref[rows(f_ref, spectra)])


def test_none_config_means_defaults(rng):
    s = make(rng.standard_normal((h.N, 2)))
    np.testing.assert_array_equal(welch_spectra(s).psd, welch_spectra(s, SpectraConfig()).psd)


# ------------------------------------------------------------ known answers
def test_parseval_over_the_full_band(rng):
    sigma = 3.0
    s = make(sigma * rng.standard_normal((h.N, 50)))
    spectra = welch_spectra(s, SpectraConfig(band_hz=(0.0, 10.0), guard_hz=0.0))
    assert spectra.freq[0] == 0.0 and spectra.freq[-1] == pytest.approx(10.0)
    assert spectra.n_freq == 1201
    variance = spectra.psd.sum(axis=0, dtype=np.float64) * spectra.df
    assert variance.mean() == pytest.approx(sigma**2, rel=0.03)


def test_sine_power_and_peak():
    f0 = 0.6 + 0.37 / h.SEG_S  # off a bin centre
    amp = 2.0
    t = np.arange(h.N) / FS
    spectra = welch_spectra(make(100.0 + amp * np.sin(2 * np.pi * f0 * t)))
    f, pxx = spectra.freq, spectra.psd[:, 0].astype(np.float64)
    assert h.integrate_psd(f, pxx, (f0 - 0.05, f0 + 0.05)) == pytest.approx(amp**2 / 2, rel=0.02)
    k = h.peak_bin(f, pxx)
    assert abs(f[k] - f0) <= spectra.df / 2 + 1e-9
    assert abs(h.parabolic_peak(f, pxx, k) - f0) < 0.1 * spectra.df


def test_constant_pixel_gives_zero_power(rng):
    values = rng.standard_normal((h.N, 2))
    values[:, 0] = 128.0
    spectra = welch_spectra(make(values))
    assert np.all(spectra.psd[:, 0] == 0.0)
    assert np.all(spectra.psd[:, 1] > 0.0)


# ------------------------------------------------------------ band and guard
def test_band_and_guard_select_the_bins(rng):
    cfg = SpectraConfig(band_hz=(0.5, 1.0), guard_hz=0.2)
    spectra = welch_spectra(make(rng.standard_normal((h.N, 2))), cfg)
    assert spectra.freq[0] == pytest.approx(0.3) and spectra.freq[-1] == pytest.approx(1.2)
    assert spectra.n_freq == 109
    assert (spectra.band_hz, spectra.guard_hz) == ((0.5, 1.0), 0.2)
    mask = spectra.band_mask
    assert mask.sum() == 61
    assert spectra.freq[mask][0] == pytest.approx(0.5)
    assert spectra.freq[mask][-1] == pytest.approx(1.0)


def test_guard_is_clipped_to_zero_and_nyquist(rng):
    cfg = SpectraConfig(band_hz=(0.1, 9.9), guard_hz=0.3)
    spectra = welch_spectra(make(rng.standard_normal((h.N, 2))), cfg)
    assert spectra.freq[0] == 0.0
    assert spectra.freq[-1] == pytest.approx(FS / 2)


def test_band_above_nyquist_raises(rng):
    with pytest.raises(ValueError, match="Nyquist"):
        welch_spectra(make(rng.standard_normal((h.N, 2))), SpectraConfig(band_hz=(0.05, 12.0)))


# ------------------------------------------------------------ segments
@pytest.mark.parametrize(
    "duration, expected",
    [
        (300.0, 60.0),
        (300.2, 60.0),          # 6004 slots at 20 Hz
        (299.9999985, 60.0),    # fitted fs a hair above nominal
        (600.0, 120.0),
        (1800.0, 120.0),
        (250.0, 50.0),
        (100.0, 40.0),
        (60.0, 30.0),
        (53.2, 26.0),
        (1.5, 0.75),
    ],
)
def test_auto_segment_rule(duration, expected):
    assert auto_segment_s(duration) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
def test_auto_segment_rejects_bad_durations(bad):
    with pytest.raises(ValueError):
        auto_segment_s(bad)


def test_auto_segment_follows_the_record_length(rng):
    spectra = welch_spectra(make(rng.standard_normal((2000, 2))))  # 100 s
    assert (spectra.nperseg, spectra.n_segments) == (800, 4)
    spectra = welch_spectra(make(rng.standard_normal((6004, 2))))  # like cliff-test
    assert (spectra.nperseg, spectra.n_segments) == (1200, 9)


def test_record_shorter_than_one_segment_raises(rng):
    with pytest.raises(ValueError, match="segment"):
        welch_spectra(make(rng.standard_normal((1000, 2))), SpectraConfig(segment_s=60))


def test_segments_with_unfilled_gaps_are_dropped(rng):
    values = noisy(rng, p=3).astype(np.float32)
    valid = np.ones(h.N, dtype=bool)
    valid[1500:1510] = False
    values[1500:1510] = np.nan
    spectra = welch_spectra(make(values, valid=valid))

    assert (spectra.n_segments, spectra.n_dropped) == (7, 2)
    np.testing.assert_array_equal(spectra.segment_start, [0, 1800, 2400, 3000, 3600, 4200, 4800])
    assert np.isfinite(spectra.psd).all()

    per_segment = []
    for start in spectra.segment_start:
        f_ref, p_ref = h.welch_psd(values[start : start + 1200], FS)  # exactly one segment
        per_segment.append(p_ref[rows(f_ref, spectra)])
    per_segment = np.stack(per_segment)  # (7, F, 3)
    assert_psd_close(spectra.psd, per_segment.mean(axis=0))
    assert spectra.segment_psd.shape == (7, spectra.n_freq)
    np.testing.assert_allclose(spectra.segment_psd, per_segment.mean(axis=2), rtol=1e-4)


def test_no_usable_segment_raises(rng):
    valid = np.ones(h.N, dtype=bool)
    valid[::500] = False
    with pytest.raises(ValueError, match="usable"):
        welch_spectra(make(rng.standard_normal((h.N, 2)), valid=valid))


# ------------------------------------------------------------ mechanics
def test_pixel_chunking_does_not_change_the_result(rng, monkeypatch):
    s = make(noisy(rng, p=7))
    whole = welch_spectra(s)
    monkeypatch.setattr(welch_module, "_CHUNK_BYTES", 1)  # one pixel column at a time
    chunked = welch_spectra(s)
    np.testing.assert_allclose(chunked.psd, whole.psd, rtol=1e-4)
    np.testing.assert_allclose(chunked.segment_psd, whole.segment_psd, rtol=1e-4)


@pytest.mark.parametrize("detrend", ["linear", "constant", "none"])
def test_input_is_not_modified(rng, detrend):
    s = make(noisy(rng, p=3))
    before = s.values.copy()
    welch_spectra(s, SpectraConfig(detrend=detrend))
    np.testing.assert_array_equal(s.values, before)


def test_provenance_and_grid_are_carried_over(rng):
    s = make(rng.standard_normal((h.N, 12)), grid=(3, 4), roi=ROI(10, 13, 20, 24))
    spectra = welch_spectra(s)
    assert spectra.grid == (3, 4) and spectra.roi == ROI(10, 13, 20, 24)
    assert spectra.fs == s.fs
    assert (spectra.window, spectra.detrend, spectra.overlap) == ("hann", "linear", 0.5)
    cube = spectra.as_grid()
    assert cube.shape == (spectra.n_freq, 3, 4)
    np.testing.assert_array_equal(cube[:, 1, 2], spectra.psd[:, 6])


def test_rfft_engine_returns_band_power_in_single_precision(rng):
    x = rng.standard_normal((64, 3)).astype(np.float32)
    power = rfft_band_power(x, 128, 5, 20)
    expected = np.abs(np.fft.rfft(x.astype(np.float64), n=128, axis=0)[5:20]) ** 2
    assert power.dtype == np.float32 and power.shape == (15, 3)
    np.testing.assert_allclose(power, expected, rtol=1e-4, atol=1e-5)