import numpy as np
import pytest

from swayfreq import Signals, Spectra


def make(t=50, grid=(3, 4), **kwargs):
    values = np.arange(t * 12, dtype=np.float32).reshape(t, 12)
    return Signals(values=values, fs=20.0, grid=grid, **kwargs)


def test_basic_properties():
    s = make(t0=2.0)
    assert (s.n_samples, s.n_pixels) == (50, 12)
    assert s.duration_s == pytest.approx(2.5)
    np.testing.assert_allclose(s.times, 2.0 + np.arange(50) / 20.0)
    assert s.valid.all() and s.observed.all()
    assert s.valid.shape == (50,) and s.valid.dtype == bool


def test_float32_values_are_not_copied():
    values = np.zeros((10, 4), dtype=np.float32)
    assert Signals(values=values, fs=20.0).values is values


def test_other_dtypes_are_converted():
    s = Signals(values=np.ones((10, 4), dtype=np.uint8), fs=20.0)
    assert s.values.dtype == np.float32


def test_as_grid_is_row_major():
    s = make()
    cube = s.as_grid()
    assert cube.shape == (50, 3, 4)
    np.testing.assert_array_equal(cube[:, 1, 2], s.values[:, 1 * 4 + 2])


def test_as_grid_needs_a_grid():
    with pytest.raises(ValueError):
        make(grid=None).as_grid()


def test_flags_are_kept():
    valid = np.ones(50, dtype=bool)
    valid[10:14] = False
    s = make(valid=valid)
    assert np.count_nonzero(~s.valid) == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(values=np.zeros(10), fs=20.0),
        dict(values=np.zeros((10, 12)), fs=0.0),
        dict(values=np.zeros((10, 12)), fs=float("nan")),
        dict(values=np.zeros((10, 12)), fs=20.0, grid=(3, 5)),
        dict(values=np.zeros((10, 12)), fs=20.0, grid=(12,)),
        dict(values=np.zeros((10, 12)), fs=20.0, valid=np.ones(9, dtype=bool)),
        dict(values=np.zeros((10, 12)), fs=20.0, observed=np.ones(10)),  # not boolean
    ],
)
def test_bad_input_raises(kwargs):
    with pytest.raises(ValueError):
        Signals(**kwargs)


def test_frozen():
    with pytest.raises(AttributeError):
        make().fs = 30.0


# -------------------------------------------------------------------- Spectra
def make_spectra(**kwargs):
    settings = dict(
        freq=np.arange(5) * 0.25,
        psd=np.ones((5, 12)),
        fs=20.0,
        nperseg=40,
        nfft=80,
        n_segments=3,
        grid=(3, 4),
        band_hz=(0.25, 0.75),
    )
    settings.update(kwargs)
    return Spectra(**settings)


def test_spectra_properties():
    sp = make_spectra()
    assert (sp.n_freq, sp.n_pixels) == (5, 12)
    assert sp.psd.dtype == np.float32
    assert sp.segment_s == pytest.approx(2.0)
    assert sp.df == pytest.approx(0.25)
    assert sp.resolution_hz == pytest.approx(0.5)
    np.testing.assert_array_equal(sp.band_mask, [False, True, True, True, False])
    assert sp.as_grid().shape == (5, 3, 4)


def test_spectra_band_defaults_to_the_frequency_range():
    sp = make_spectra(band_hz=None)
    assert sp.band_hz == (0.0, 1.0)
    assert sp.band_mask.all()


def test_spectra_as_grid_needs_a_grid():
    with pytest.raises(ValueError):
        make_spectra(grid=None).as_grid()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(psd=np.ones(5)),
        dict(psd=np.ones((4, 12))),
        dict(freq=[0.0, 0.25, 0.25, 0.5, 0.75]),
        dict(grid=(3, 5)),
        dict(fs=0.0),
        dict(n_segments=0),
        dict(nfft=20),                              # shorter than a segment
        dict(segment_psd=np.ones((2, 5))),          # needs (n_segments, F)
        dict(segment_start=np.arange(2)),
    ],
)
def test_spectra_bad_input_raises(kwargs):
    with pytest.raises(ValueError):
        make_spectra(**kwargs)


def test_spectra_is_frozen():
    with pytest.raises(AttributeError):
        make_spectra().fs = 30.0