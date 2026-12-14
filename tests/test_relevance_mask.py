"""A pair may skip only complete intervals covered by a separation check."""

from cProfile import Profile
from dataclasses import replace
import math
from typing import Literal, TypedDict, assert_type

import numpy as np
import pytest

from examples.relevance_mask import overtaking_pair
from geometric_safety import (
    CombinedHeadingAssuranceResult,
    HeadingAssuranceResult,
    HeadingMotion,
    HeadingPair,
    VerticalSeparation,
    certify_heading_separation,
    certify_heading_separation_from_latlon,
    certify_heading_separation_with_vertical,
    certify_heading_separation_with_vertical_from_latlon,
)


def test_mask_retains_the_threshold_crossing_before_closest_approach() -> None:
    # Closing 6 NM at 120 kt takes 180 s. The next 6 NM take another 180 s.
    pair = overtaking_pair()
    result = pair.check(720.0)
    assert isinstance(result, HeadingAssuranceResult)
    assert result.base_closest_time_s == pytest.approx(360.0)
    mask = pair.relevance_mask(steps=60, step_s=12.0)
    assert mask.dtype == np.bool_
    assert mask.tolist() == [False] * 14 + [True] * 46
    assert not pair.relevance_mask(steps=14, step_s=12.0).any()
    assert pair.relevance_mask(steps=4, step_s=50.0).tolist() == [False, False, False, True]


def test_loss_entirely_between_samples_keeps_the_pair_relevant() -> None:
    # The aircraft crosses a stationary point at 18 s. At both 12 s and
    # 24 s they are 600 m apart, well outside the 100 m threshold.
    moving = HeadingMotion(
        heading0_deg=0, target_heading_deg=0, turn_rate_deg_s=0, speed_min_mps=100, speed_max_mps=100
    )
    stopped = replace(moving, speed_min_mps=0.0, speed_max_mps=0.0)
    pair = HeadingPair(moving, stopped, relative_position_m=(0.0, -1800.0), separation_threshold_m=100.0)
    assert pair.relevance_mask(steps=4, step_s=12.0).tolist() == [False, True, True, True]
    assert pair.relevance_mask(steps=1, step_s=24.0).tolist() == [True]


def test_turn_through_a_stationary_point_with_clear_endpoints() -> None:
    # A 90 degree turn at 90 deg/s traces a quarter circle of radius 100 m.
    # Place B at the midpoint of the arc, over 76 m from either endpoint.
    a = HeadingMotion(
        heading0_deg=0,
        target_heading_deg=90,
        turn_rate_deg_s=90,
        speed_min_mps=50 * math.pi,
        speed_max_mps=50 * math.pi,
    )
    b = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=0, speed_max_kt=0)
    diagonal = 100.0 / math.sqrt(2.0)
    pair = HeadingPair(a, b, relative_position_m=(diagonal - 100, -diagonal), separation_threshold_m=10)
    assert pair.relevance_mask(steps=8, step_s=0.25).tolist() == [False] + [True] * 7
    assert pair.relevance_mask(steps=1, step_s=1.0).all()


@pytest.mark.parametrize(
    ("direction", "law", "delay_s"),
    [("shortest", "fixed_rate", 5), ("left", "fixed_rate", 0), ("shortest", "route_turn", 0)],
)
def test_unsupported_turn_cannot_remove_any_intervals(
    direction: Literal["shortest", "left"], law: Literal["fixed_rate", "route_turn"], delay_s: float
) -> None:
    motion = HeadingMotion.from_knots(
        heading0_deg=0,
        target_heading_deg=90,
        turn_rate_deg_s=3,
        speed_min_kt=300,
        speed_max_kt=370,
        turn_direction=direction,
        heading_law=law,
        turn_delay_s=delay_s,
    )
    pair = replace(overtaking_pair(), a=motion)
    assert pair.check(12).status == "unsupported"
    assert pair.relevance_mask(steps=60, step_s=12.0).all()


def test_first_interval_contains_vertical_resolution_and_a_lateral_loss() -> None:
    climb = VerticalSeparation(
        a_current_fl=320, a_selected_fl=320, b_current_fl=320, b_selected_fl=340, minimum_vertical_rate_fpm=1000
    )
    pair = replace(overtaking_pair(), vertical=climb, relative_position_m=(0, -7 * 1852))
    # Separation can be lost at 30 s. Every interval end needs exactly
    # the same lateral check up to the verified resolution time of 60 s.
    profile = Profile()
    with profile:
        mask = pair.relevance_mask(steps=60, step_s=60)
    assert mask.all()
    assert sum(entry.callcount for entry in profile.getstats() if entry.code == HeadingPair.check.__code__) == 1


def test_zero_vertical_gap_is_distinct_from_omitting_vertical() -> None:
    pair = replace(overtaking_pair(), relative_position_m=(0, 0))
    coincident = VerticalSeparation(
        a_current_fl=320, a_selected_fl=320, b_current_fl=320, b_selected_fl=320, minimum_vertical_rate_fpm=0
    )
    assert pair.relevance_mask(steps=3, step_s=12).all()
    assert replace(pair, vertical=coincident).relevance_mask(steps=3, step_s=12).all()
    no_gap = replace(coincident, required_vertical_gap_fl=0)
    assert not replace(pair, vertical=no_gap).relevance_mask(steps=3, step_s=12).any()


def test_vertical_gap_opens_before_or_after_fastest_closure() -> None:
    # The leader reaches FL330 after a minute at 1,000 ft/min. A lower
    # guaranteed climb of 250 ft/min leaves four minutes of lateral exposure.
    climb = VerticalSeparation(
        a_current_fl=320, a_selected_fl=320, b_current_fl=320, b_selected_fl=340, minimum_vertical_rate_fpm=1000
    )
    pair = replace(overtaking_pair(), vertical=climb)
    assert climb.resolution_time_s == 60.0
    assert not pair.relevance_mask(steps=60, step_s=12.0).any()
    slower = replace(pair, vertical=replace(climb, minimum_vertical_rate_fpm=250))
    result = slower.check(horizon_s=720)
    assert isinstance(result, CombinedHeadingAssuranceResult)
    assert result.lateral_horizon_s == 240
    assert slower.relevance_mask(steps=60, step_s=12.0).tolist() == [False] * 14 + [True] * 46
    assert replace(pair, vertical=None).check(720).status == "unresolved"


def test_relative_position_and_velocity_errors_move_the_mask_boundary() -> None:
    # Either error alone leaves the first 144 s clear. Together they do not.
    pair = replace(overtaking_pair(), relative_position_error_m=950.0, relative_velocity_error_mps=10.0)
    closure_time = (6 * 1852 - 950) / (120 * 1852 / 3600 + 10)
    assert 132 < closure_time < 144
    assert pair.relevance_mask(steps=20, step_s=12).tolist() == [False] * 11 + [True] * 9


def test_fractional_step_covers_the_full_supplied_duration() -> None:
    # The binary64 value of 0.1 times five is just above 0.5. Arrange for
    # exactly 0.5 to pass at the numerical guard, but the next float to fail.
    a = HeadingMotion(heading0_deg=0, target_heading_deg=0, turn_rate_deg_s=0, speed_min_mps=128, speed_max_mps=128)
    b = replace(a, speed_min_mps=0, speed_max_mps=0)
    pair = HeadingPair(a, b, relative_position_m=(0, -96), separation_threshold_m=32 - 1e-6)
    assert pair.check(0.5).status == "certified_safe"
    assert pair.check(math.nextafter(0.5, math.inf)).status == "unresolved"
    assert pair.relevance_mask(steps=5, step_s=0.1).tolist() == [False] * 4 + [True]
    assert pair.relevance_mask(steps=10, step_s=0.1).tolist() == [False] * 4 + [True] * 6


@pytest.mark.parametrize(
    ("steps", "step_s"),
    [(0, 1), (-1, 1), (2**53 + 1, 1), (1, -1), (2, 0), (3, math.inf), (3, math.nan), (2, 1e308), (True, 1), (1, True)],
)
def test_invalid_prediction_grid_raises(steps: int, step_s: float) -> None:
    with pytest.raises(ValueError, match=r"step|horizon"):
        overtaking_pair().relevance_mask(steps=steps, step_s=step_s)


class _GeographicInputs(TypedDict):
    a_lat: float
    a_lon: float
    b_lat: float
    b_lon: float
    relative_position_error_m: float
    relative_velocity_error_mps: float
    separation_threshold_m: float


class _VerticalInputs(TypedDict):
    a_current_fl: float
    a_selected_fl: float
    b_current_fl: float
    b_selected_fl: float
    minimum_vertical_rate_fpm: float
    required_vertical_gap_fl: float


def test_geographic_turn_matches_one_shot_diagnostics_across_date_line() -> None:
    # A turns south of east towards B. By the time their tracks meet,
    # B can have climbed clear even at the minimum rate.
    a = HeadingMotion.from_knots(
        heading0_deg=90,
        target_heading_deg=120,
        turn_rate_deg_s=2,
        speed_min_kt=240,
        speed_max_kt=310,
        heading_deviation_max_deg=0.5,
    )
    b = HeadingMotion.from_knots(heading0_deg=270, speed_min_kt=220, speed_max_kt=260)
    args = _GeographicInputs(
        a_lat=1.1,
        a_lon=179.9,
        b_lat=1.0,
        b_lon=-179.75,
        relative_position_error_m=40.0,
        relative_velocity_error_mps=2.5,
        separation_threshold_m=9260.0,
    )
    pair = HeadingPair.from_latlon(a, b, **args)
    assert -39000 < pair.relative_position_m[0] < -38000
    assert 11000 < pair.relative_position_m[1] < 11200
    levels: _VerticalInputs = {
        "a_current_fl": 100.0,
        "a_selected_fl": 100.0,
        "b_current_fl": 100.0,
        "b_selected_fl": 120.0,
        "minimum_vertical_rate_fpm": 1200.0,
        "required_vertical_gap_fl": 12.0,
    }
    vertical = VerticalSeparation(**levels, vertical_rounding_fl=0)
    combined = replace(pair, vertical=vertical)
    for t in (0.0, 5.0, 10.0, 90.0, 200.0):
        assert pair.check(t) == certify_heading_separation_from_latlon(a, b, **args, horizon_s=t)
        assert combined.check(t) == certify_heading_separation_with_vertical_from_latlon(
            a, b, **args, **levels, vertical_rounding_fl=0, horizon_s=t
        )
    assert combined.check(200).status == "certified_safe"
    assert pair.check(200).status == "unresolved"


def test_instant_vertical_separation_still_validates_inputs() -> None:
    levels = VerticalSeparation(
        a_current_fl=100, a_selected_fl=100, b_current_fl=120, b_selected_fl=120, minimum_vertical_rate_fpm=0
    )
    pair = replace(overtaking_pair(), vertical=levels)
    assert pair.check(720).status == "certified_safe"
    with pytest.raises(ValueError, match="horizon"):
        pair.check(-1)
    with pytest.raises(ValueError, match="relative_position_m"):
        replace(pair, relative_position_m=(math.nan, 0))
    with pytest.raises(ValueError, match="velocity_error"):
        replace(pair, relative_velocity_error_mps=-1)
    with pytest.raises(ValueError, match="a_lat"):
        HeadingPair.from_latlon(
            pair.a, pair.b, a_lat=90, a_lon=0, b_lat=0, b_lon=0, separation_threshold_m=100, vertical=levels
        )
    with pytest.raises(ValueError, match="minimum_vertical_rate"):
        replace(levels, minimum_vertical_rate_fpm=-1)


def test_knots_set_independent_absolute_limits_without_low_precision_arithmetic() -> None:
    a = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=np.float32(200.5), speed_max_kt=np.float32(300.5))
    b = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=0, speed_max_kt=0)
    assert a.target_heading_deg == 0
    assert a.speed_min_mps == 200.5 * (1852 / 3600)
    assert a.speed_max_mps == 300.5 * (1852 / 3600)
    pair = HeadingPair(a, b, relative_position_m=(0, -10000), separation_threshold_m=1000)
    assert pair.check(50) == certify_heading_separation((0, -10000), a, b, separation_threshold_m=1000, horizon_s=50)
    with pytest.raises(ValueError, match="speed_max_kt"):
        HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=310, speed_max_kt=300)


def test_speed_limits_cannot_collapse_during_conversion() -> None:
    far = 2**53
    assert float(far + 1) == float(far)
    with pytest.raises(ValueError, match="speed_min_kt"):
        HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=far + 1, speed_max_kt=far)
    with pytest.raises(ValueError, match="speed_min_mps"):
        replace(overtaking_pair().a, speed_min_mps=far + 1, speed_max_mps=far)
    with pytest.raises(ValueError, match="speed_min_kt"):
        HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=np.uint64(far + 1), speed_max_kt=float(far))
    # Rounding the upper limit down would silently narrow a valid interval.
    with pytest.raises(ValueError, match="speed_max_kt"):
        HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=far, speed_max_kt=far + 1)


def test_array_inputs_cannot_reverse_a_turn_or_remove_the_vertical_gap() -> None:
    # The scalar is 001 degrees. Rounding it to binary64 first gives 000,
    # which would turn left instead of right towards 180 degrees.
    heading = np.int64(9007199254741321)
    motion = replace(overtaking_pair().a, heading0_deg=heading, target_heading_deg=180, turn_rate_deg_s=1)
    assert motion.heading0_deg == 1
    with pytest.raises(ValueError, match="heading0_deg"):
        replace(motion, heading0_deg=np.array(heading))

    levels = VerticalSeparation(
        a_current_fl=330, a_selected_fl=330, b_current_fl=330, b_selected_fl=330, minimum_vertical_rate_fpm=0
    )
    with pytest.raises(ValueError, match="required_vertical_gap_fl"):
        replace(levels, required_vertical_gap_fl=np.array(False))


def test_numpy_scalars_at_public_boundaries_preserve_binary64_state() -> None:
    zero, speed, level = np.float32(0), np.float32(150), np.int32(330)
    a = HeadingMotion.from_knots(heading0_deg=zero, speed_min_kt=speed, speed_max_kt=speed)
    b = HeadingMotion(
        heading0_deg=zero, target_heading_deg=zero, turn_rate_deg_s=zero, speed_min_mps=zero, speed_max_mps=zero
    )
    levels = VerticalSeparation(
        a_current_fl=level, a_selected_fl=level, b_current_fl=level, b_selected_fl=level, minimum_vertical_rate_fpm=zero
    )
    position = (zero, np.int64(-2000))
    threshold, duration = np.float32(1000), np.float32(10)
    pair = HeadingPair(a, b, relative_position_m=position, separation_threshold_m=threshold, vertical=levels)
    assert_type(a.heading0_deg, float)
    assert_type(pair.relative_position_m, tuple[float, float])
    assert_type(levels.a_current_fl, float)
    assert all(type(v) is float for v in (*pair.relative_position_m, pair.separation_threshold_m, levels.a_current_fl))
    assert pair.relevance_mask(steps=np.int32(2), step_s=duration).tolist() == [False, True]
    assert pair.check(duration) == certify_heading_separation_with_vertical(
        position,
        a,
        b,
        a_current_fl=level,
        a_selected_fl=level,
        b_current_fl=level,
        b_selected_fl=level,
        minimum_vertical_rate_fpm=zero,
        separation_threshold_m=threshold,
        horizon_s=duration,
    )


@pytest.mark.parametrize("flag", [False, True, np.bool_(False), np.bool_(True)])
def test_flags_cannot_set_a_distance_or_duration(flag: bool) -> None:
    pair = overtaking_pair()
    levels = VerticalSeparation(
        a_current_fl=320, a_selected_fl=320, b_current_fl=320, b_selected_fl=320, minimum_vertical_rate_fpm=0
    )
    with pytest.raises(ValueError, match="required_vertical_gap_fl"):
        replace(levels, required_vertical_gap_fl=flag)
    with pytest.raises(ValueError, match="horizon_s"):
        pair.check(flag)


def test_heading_results_require_an_explicit_decision() -> None:
    pair = overtaking_pair()
    levels = VerticalSeparation(
        a_current_fl=100, a_selected_fl=100, b_current_fl=100, b_selected_fl=100, minimum_vertical_rate_fpm=0
    )
    for query in (pair, replace(pair, vertical=levels)):
        unsupported = replace(query, a=replace(query.a, turn_delay_s=3.0))
        results = (query.check(12.0), query.check(720.0), unsupported.check(12.0))
        assert [r.status for r in results] == ["certified_safe", "unresolved", "unsupported"]
        for result in results:
            with pytest.raises(TypeError, match="certified_safe"):
                bool(result)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant == 52, reason="longdouble has binary64 precision")
def test_vertical_gap_cannot_round_down_to_the_current_separation() -> None:
    gap = np.nextafter(np.longdouble(10), np.longdouble(11))
    assert gap > 10
    assert float(gap) == 10
    with pytest.raises(ValueError, match="required_vertical_gap_fl"):
        VerticalSeparation(
            a_current_fl=100,
            a_selected_fl=100,
            b_current_fl=110,
            b_selected_fl=110,
            minimum_vertical_rate_fpm=0,
            required_vertical_gap_fl=gap,
        )
