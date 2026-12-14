"""Independent checks of orientation signs and conservative exponent-range fallback."""

from fractions import Fraction
import math

import numba
import numpy as np
from numpy.typing import NDArray
import pytest

from geometric_safety._numeric import _orientation_sign
from geometric_safety.util import convex_hull


@numba.njit(fastmath=True)
def _fast_orientation(points: NDArray[np.float64]) -> float:
    return _orientation_sign(points[0], points[1], points[2])


def _exact_sign(points: NDArray[np.float64]) -> int:
    origin, a, b = [(Fraction(float(x)), Fraction(float(y))) for x, y in points]
    determinant = (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])
    return (determinant > 0) - (determinant < 0)


@pytest.mark.parametrize("exponent", [-900, -450, 0, 450, 900])
def test_orientation_matches_exact_sign_across_scales(exponent: int) -> None:
    rng = np.random.default_rng(202610202)
    for i in range(300):
        origin = rng.uniform(-1.0, 1.0, size=2)
        direction = rng.uniform(-1.0, 1.0, size=2)
        points = np.array([origin, origin + direction, origin + 0.25 * direction])
        if i % 3:
            points[2, i % 2] = math.nextafter(points[2, i % 2], math.inf)
        points = np.ldexp(points, exponent)
        expected = _exact_sign(points)
        assert _orientation_sign(points[0], points[1], points[2]) == expected
        assert _fast_orientation(points) == expected


@pytest.mark.parametrize("columns", [0, 1, 3])
def test_hull_rejects_rows_without_exactly_two_coordinates(columns: int) -> None:
    points = np.array([[1.0, 11.0, 111.0], [2.0, 22.0, 222.0]])
    with pytest.raises(ValueError, match="shape"):
        convex_hull(points[:, :columns])


def test_hull_sorts_and_deduplicates_in_the_output_precision() -> None:
    # Adjacent integers first coincide in binary64 at this boundary.
    n = 2**53
    pair = np.array([[n, 0], [n + 1, 0]], dtype=np.int64)
    np.testing.assert_array_equal(convex_hull(pair), np.array([[float(n), 0.0]]), strict=True)

    # After rounding, the first three points share an x coordinate.
    # Sorting by their original x values would put the middle point first.
    points = np.array([[n, 1], [n + 1, 0], [n + 1, 2], [n + 2, 1]], dtype=np.int64)
    expected = np.array([[n, 0], [n + 2, 1], [n, 2]], dtype=np.float64)
    np.testing.assert_array_equal(convex_hull(points), expected, strict=True)


def test_hull_orders_both_chains_and_discards_repeated_and_collinear_points() -> None:
    points = np.array(
        [
            [2, 0],
            [1, 1],
            [0, 2],
            [-1, -1],
            [0, 2],
            [-2, 0],
            [1, -1],
            [-1, 1],
            [0, 0],
            [0, -2],
            [2, 0],
            [-2, 0],
            [0, -2],
        ]
    )
    expected = np.array([[-2, 0], [0, -2], [2, 0], [0, 2]], dtype=np.float64)
    original = points.copy()
    np.testing.assert_array_equal(convex_hull(points[::-1]), expected, strict=True)
    np.testing.assert_array_equal(points, original)


@pytest.mark.parametrize("end", [0.0, 2.0])
def test_hull_of_repeated_endpoints_is_sorted_and_unique(end: float) -> None:
    points = np.array([[1.0, end], [1.0, 0.0], [1.0, end], [1.0, 0.0]])
    expected = np.array([[1.0, 0.0], [1.0, end]]) if end else np.array([[1.0, 0.0]])
    np.testing.assert_array_equal(convex_hull(points), expected, strict=True)


def test_extreme_mixed_scales_keep_a_conservative_enclosure() -> None:
    points = np.array([[0.0, 0.0], [1e300, 1e300], [1e-300, 2e-300]])
    assert _orientation_sign(points[0], points[1], points[2]) == _exact_sign(points) == 1
    points[2, 1] = 1e-300
    assert math.isnan(_orientation_sign(points[0], points[1], points[2]))
    hull = convex_hull(points)
    assert np.array_equal(hull, np.array([[0.0, 0.0], [1e300, 0.0], [1e300, 1e300], [0.0, 1e300]]))
