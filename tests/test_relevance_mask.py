"""The mask may skip only complete intervals covered by the pair check."""

from dataclasses import replace

import pytest

from examples.relevance_mask import FOLLOWER, LEADER, overtaking_pair, relevance_mask
from geometric_safety import (
    CombinedHeadingAssuranceResult,
    HeadingAssuranceResult,
    certify_heading_separation,
    certify_heading_separation_with_vertical,
)


def test_mask_retains_the_threshold_crossing_before_closest_approach() -> None:
    # Closing 6 NM at 120 kt takes 180 s. The next 6 NM take another 180 s.
    assert overtaking_pair(720.0).base_closest_time_s == pytest.approx(360.0)
    mask = relevance_mask(overtaking_pair, steps=60, step_s=12.0)
    assert mask.tolist() == [False] * 14 + [True] * 46
    assert not relevance_mask(overtaking_pair, steps=14, step_s=12.0).any()
    assert relevance_mask(overtaking_pair, steps=4, step_s=50.0).tolist() == [False, False, False, True]


def test_loss_entirely_between_samples_keeps_the_pair_relevant() -> None:
    # The aircraft crosses a stationary point at 18 s. At both 12 s and
    # 24 s they are 600 m apart, well outside the 100 m threshold.
    moving = replace(FOLLOWER, speed_min_mps=100.0, speed_max_mps=100.0)
    stopped = replace(LEADER, speed_min_mps=0.0, speed_max_mps=0.0)

    def check(horizon_s: float) -> HeadingAssuranceResult:
        return certify_heading_separation(
            (0.0, -1800.0), moving, stopped, separation_threshold_m=100.0, horizon_s=horizon_s
        )

    assert relevance_mask(check, steps=4, step_s=12.0).tolist() == [False, True, True, True]


def test_unsupported_turn_cannot_remove_any_intervals() -> None:
    delayed = replace(FOLLOWER, target_heading_deg=90.0, turn_rate_deg_s=3.0, turn_delay_s=5.0)

    def check(horizon_s: float) -> HeadingAssuranceResult:
        return certify_heading_separation(
            (0.0, -30000.0), delayed, LEADER, separation_threshold_m=9260.0, horizon_s=horizon_s
        )

    assert relevance_mask(check, steps=60, step_s=12.0).all()


def test_vertical_gap_opens_before_the_fastest_closure() -> None:
    # At 1,000 ft/min the leader reaches FL330 after one minute. The lateral
    # separation alone would reach the minimum after three minutes.
    def check(horizon_s: float) -> CombinedHeadingAssuranceResult:
        return certify_heading_separation_with_vertical(
            (0.0, -12.0 * 1852.0),
            FOLLOWER,
            LEADER,
            a_current_fl=320.0,
            a_selected_fl=320.0,
            b_current_fl=320.0,
            b_selected_fl=340.0,
            minimum_vertical_rate_fpm=1000.0,
            separation_threshold_m=6.0 * 1852.0,
            horizon_s=horizon_s,
        )

    assert not relevance_mask(check, steps=60, step_s=12.0).any()
