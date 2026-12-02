import numpy as np
import pytest

from swayfreq import Signals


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