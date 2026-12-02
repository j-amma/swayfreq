import numpy as np
import pytest

from swayfreq.signals.conditioning import fill_gaps

SLOT = np.array([0, 1, 2, 5, 6, 8, 9, 15, 16])  # gaps of 2, 1 and 5 missing slots
MISSING_SHORT = [3, 4, 7]
MISSING_LONG = [10, 11, 12, 13, 14]


def ramp(slot):
    return slot[:, None] * np.array([1.0, -2.0, 0.5]) + np.array([10.0, 20.0, 30.0])


def test_no_gaps_is_a_float32_copy(rng):
    values = rng.standard_normal((6, 4))
    result = fill_gaps(values, np.arange(6))
    assert result.values.shape == (6, 4) and result.values.dtype == np.float32
    np.testing.assert_array_equal(result.values, values.astype(np.float32))
    assert result.observed.all() and result.valid.all()
    assert (result.n_filled, result.n_unfilled) == (0, 0)


def test_short_gaps_are_interpolated_and_long_gaps_are_not():
    result = fill_gaps(ramp(SLOT), SLOT, max_missing=3)
    full = ramp(np.arange(17))
    assert result.values.shape == (17, 3)

    expected_valid = np.ones(17, dtype=bool)
    expected_valid[MISSING_LONG] = False
    np.testing.assert_array_equal(result.valid, expected_valid)
    np.testing.assert_allclose(result.values[expected_valid], full[expected_valid], atol=1e-4)
    assert np.isnan(result.values[MISSING_LONG]).all()

    expected_observed = np.zeros(17, dtype=bool)
    expected_observed[SLOT] = True
    np.testing.assert_array_equal(result.observed, expected_observed)
    assert (result.n_filled, result.n_unfilled) == (3, 5)


def test_raising_the_cap_fills_everything():
    result = fill_gaps(ramp(SLOT), SLOT, max_missing=5)
    assert result.valid.all()
    np.testing.assert_allclose(result.values, ramp(np.arange(17)), atol=1e-4)


def test_cap_of_zero_fills_nothing():
    result = fill_gaps(ramp(SLOT), SLOT, max_missing=0)
    np.testing.assert_array_equal(result.valid, result.observed)
    assert np.isnan(result.values[MISSING_SHORT + MISSING_LONG]).all()


def test_interpolation_weights():
    result = fill_gaps(np.array([[0.0], [3.0]]), np.array([0, 3]))
    np.testing.assert_allclose(result.values[:, 0], [0.0, 1.0, 2.0, 3.0], atol=1e-6)


def test_observed_rows_are_untouched(rng):
    values = rng.standard_normal((SLOT.size, 5)).astype(np.float32)
    result = fill_gaps(values, SLOT)
    np.testing.assert_array_equal(result.values[SLOT], values)


def test_uint8_input_gives_float32(rng):
    values = rng.integers(0, 256, size=(SLOT.size, 4), dtype=np.uint8)
    result = fill_gaps(values, SLOT)
    assert result.values.dtype == np.float32
    np.testing.assert_array_equal(result.values[SLOT], values.astype(np.float32))


def test_slots_need_not_start_at_zero():
    a = fill_gaps(ramp(SLOT), SLOT)
    b = fill_gaps(ramp(SLOT), SLOT + 100)
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.valid, b.valid)


def test_bad_input_raises():
    values = ramp(SLOT)
    with pytest.raises(ValueError):
        fill_gaps(values[:, 0], SLOT)                    # not (T, P)
    with pytest.raises(ValueError):
        fill_gaps(values, SLOT[:-1])                     # length mismatch
    with pytest.raises(ValueError):
        fill_gaps(values, SLOT[::-1].copy())             # not increasing
    with pytest.raises(TypeError):
        fill_gaps(values, SLOT.astype(float))            # slots must be integers
    with pytest.raises(ValueError):
        fill_gaps(values, SLOT, method="cubic")          # not implemented yet
    with pytest.raises(ValueError):
        fill_gaps(values, SLOT, max_missing=-1)