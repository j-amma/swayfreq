import numpy as np
import pytest

from swayfreq import ROI


def test_fields_and_sizes():
    r = ROI(800, 1200, 1500, 1900)
    assert r.as_tuple() == (800, 1200, 1500, 1900)
    assert (r.height, r.width) == (400, 400)
    assert r.shape == (400, 400)
    assert r.n_pixels == 160_000


def test_slices_crop_like_numpy():
    frame = np.arange(20 * 30).reshape(20, 30)
    r = ROI(2, 5, 10, 14)
    np.testing.assert_array_equal(frame[r.slices], frame[2:5, 10:14])
    assert frame[r.slices].shape == r.shape


def test_as_xywh():
    assert ROI(2, 5, 10, 14).as_xywh() == (10, 2, 4, 3)


def test_from_sequence_round_trip():
    r = ROI.from_sequence([800, 1200, 1500, 1900])
    assert r == ROI(800, 1200, 1500, 1900)
    assert ROI.from_sequence(r.as_tuple()) == r


def test_numpy_integers_become_python_ints():
    r = ROI(*np.array([1, 5, 2, 9]))
    assert all(type(v) is int for v in r.as_tuple())


def test_frozen_and_hashable():
    r = ROI(0, 4, 0, 4)
    with pytest.raises(AttributeError):
        r.ymin = 1
    assert len({r, ROI(0, 4, 0, 4)}) == 1


@pytest.mark.parametrize(
    "bounds",
    [(5, 5, 0, 10), (6, 5, 0, 10), (0, 10, 4, 4), (-1, 10, 0, 10), (0, 10, -2, 10)],
)
def test_empty_inverted_or_negative_raises(bounds):
    with pytest.raises(ValueError):
        ROI(*bounds)


@pytest.mark.parametrize(
    "bounds",
    [(0.0, 10, 0, 10), (0, 10.5, 0, 10), (0, 10, 0, "3"), (True, 10, 0, 10)],
)
def test_non_integer_raises(bounds):
    with pytest.raises(TypeError):
        ROI(*bounds)


def test_from_sequence_wrong_length_raises():
    with pytest.raises(ValueError):
        ROI.from_sequence([0, 10, 0])


def test_check_fits():
    r = ROI(0, 10, 0, 10)
    r.check_fits((10, 10))
    r.check_fits((1080, 1920))
    with pytest.raises(ValueError):
        r.check_fits((9, 10))
    with pytest.raises(ValueError):
        r.check_fits((10, 9))