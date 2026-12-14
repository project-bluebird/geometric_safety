"""Assess aircraft separation for heading instructions and changes of level."""

from geometric_safety.combined import (
    CombinedHeadingAssuranceResult,
    VerticalSeparation,
    catch_up_projection_interval_with_turns_and_vertical,
    catch_up_projection_interval_with_vertical,
    certify_heading_separation_with_vertical,
)
from geometric_safety.geographic import (
    certify_heading_separation_from_latlon,
    certify_heading_separation_with_vertical_from_latlon,
)
from geometric_safety.heading import HeadingAssuranceResult, HeadingMotion, RealScalar, certify_heading_separation
from geometric_safety.prediction import HeadingPair
from geometric_safety.relevant_aircraft import (
    catch_up_projection_interval,
    catch_up_projection_interval_with_turns,
    compute_relative_velocity_hull,
)
from geometric_safety.util import KT_TO_MPS, NMI_TO_M
from geometric_safety.vertical import (
    VERTICAL_OVERLAP_NEVER_RESOLVES_S,
    level_at_time_fl,
    time_to_vertical_overlap_resolution,
    vertical_band_gap_fl,
    vertical_bands_are_resolved,
)

__all__ = [
    "KT_TO_MPS",
    "NMI_TO_M",
    "VERTICAL_OVERLAP_NEVER_RESOLVES_S",
    "CombinedHeadingAssuranceResult",
    "HeadingAssuranceResult",
    "HeadingMotion",
    "HeadingPair",
    "RealScalar",
    "VerticalSeparation",
    "catch_up_projection_interval",
    "catch_up_projection_interval_with_turns",
    "catch_up_projection_interval_with_turns_and_vertical",
    "catch_up_projection_interval_with_vertical",
    "certify_heading_separation",
    "certify_heading_separation_from_latlon",
    "certify_heading_separation_with_vertical",
    "certify_heading_separation_with_vertical_from_latlon",
    "compute_relative_velocity_hull",
    "level_at_time_fl",
    "time_to_vertical_overlap_resolution",
    "vertical_band_gap_fl",
    "vertical_bands_are_resolved",
]
