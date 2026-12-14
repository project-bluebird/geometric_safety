"""Check one pair from a common start time over one or more prediction intervals."""

from dataclasses import KW_ONLY, dataclass, field
import math
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import NDArray

from geometric_safety.combined import (
    CombinedHeadingAssuranceResult,
    _certify_combined_heading,
    _validated_vertical_resolution_s,
)
from geometric_safety.geographic import _relative_position_from_latlon
from geometric_safety.heading import (
    HeadingAssuranceResult,
    HeadingMotion,
    _certify_heading_separation,
    _finite_float,
    _Scalar,
    _validated_heading_inputs,
)
from geometric_safety.vertical import DEFAULT_VERTICAL_ROUNDING_FL, DEFAULT_VERTICAL_SEPARATION_FL


@dataclass(frozen=True, slots=True, kw_only=True)
class VerticalSeparation:
    """Altitude bands for a pair progressing immediately towards selected levels.

    Both aircraft must maintain at least the declared climb or descent rate
    until they reach their selected levels, without overshoot. With a zero
    minimum the check cannot assume any progress. A resolution time applies to all horizons
    from this same initial state. None means the full lateral check is needed.
    A required gap of zero can admit coincident levels. Omit vertical from
    the pair for lateral-only checking.
    """

    a_current_fl: float
    a_selected_fl: float
    b_current_fl: float
    b_selected_fl: float
    minimum_vertical_rate_fpm: float
    required_vertical_gap_fl: float = DEFAULT_VERTICAL_SEPARATION_FL
    vertical_rounding_fl: int | np.integer = DEFAULT_VERTICAL_ROUNDING_FL
    resolution_time_s: float | None = field(init=False)

    def __post_init__(self) -> None:
        resolution = _validated_vertical_resolution_s(
            self.a_current_fl,
            self.a_selected_fl,
            self.b_current_fl,
            self.b_selected_fl,
            self.minimum_vertical_rate_fpm,
            self.required_vertical_gap_fl,
            self.vertical_rounding_fl,
        )
        # Store the same immutable values used to calculate the cached time.
        for name in (
            "a_current_fl",
            "a_selected_fl",
            "b_current_fl",
            "b_selected_fl",
            "minimum_vertical_rate_fpm",
            "required_vertical_gap_fl",
        ):
            value = getattr(self, name)
            if type(value) is not float:
                object.__setattr__(self, name, float(value))
        object.__setattr__(self, "resolution_time_s", resolution)


@dataclass(frozen=True, slots=True)
class HeadingPair:
    """Two simultaneous motion declarations and a separation requirement.

    Supply A minus B in metres east and north, or use from_latlon. Each
    horizon starts at the same instant. The speed limits and any error bounds
    must hold throughout the interval checked. Construct a new pair when the
    initial state changes.
    """

    a: HeadingMotion
    b: HeadingMotion
    _: KW_ONLY
    relative_position_m: tuple[float, float]
    separation_threshold_m: float
    relative_position_error_m: float = 0.0
    relative_velocity_error_mps: float = 0.0
    vertical: VerticalSeparation | None = None

    def __post_init__(self) -> None:
        position, threshold, position_error, velocity_error = _validated_heading_inputs(
            self.relative_position_m,
            self.separation_threshold_m,
            self.relative_position_error_m,
            self.relative_velocity_error_mps,
        )
        object.__setattr__(self, "relative_position_m", position)
        object.__setattr__(self, "separation_threshold_m", threshold)
        object.__setattr__(self, "relative_position_error_m", position_error)
        object.__setattr__(self, "relative_velocity_error_mps", velocity_error)

    @classmethod
    def from_latlon(
        cls,
        a: HeadingMotion,
        b: HeadingMotion,
        *,
        a_lat: _Scalar,
        a_lon: _Scalar,
        b_lat: _Scalar,
        b_lon: _Scalar,
        separation_threshold_m: float,
        relative_position_error_m: float = 0.0,
        relative_velocity_error_mps: float = 0.0,
        vertical: VerticalSeparation | None = None,
    ) -> Self:
        """Convert simultaneous positions in degrees to a local plane centred on A.

        Both headings use the same north axis. Any projection and heading-frame
        errors must be included in the caller's bounds.
        """
        return cls(
            a,
            b,
            relative_position_m=_relative_position_from_latlon(a_lat, a_lon, b_lat, b_lon),
            separation_threshold_m=separation_threshold_m,
            relative_position_error_m=relative_position_error_m,
            relative_velocity_error_mps=relative_velocity_error_mps,
            vertical=vertical,
        )

    def check(self, horizon_s: float) -> HeadingAssuranceResult | CombinedHeadingAssuranceResult:
        """Check [0, horizon_s] and include vertical separation if supplied.

        Only a certified_safe result permits excluding the pair. A pair with
        vertical declarations returns the combined result and its lateral
        diagnostics, otherwise the result is the lateral check itself.
        """
        horizon = _finite_float("horizon_s", horizon_s, nonnegative=True)
        if self.vertical is None:
            return _certify_heading_separation(
                self.relative_position_m,
                self.a,
                self.b,
                separation_threshold_m=self.separation_threshold_m,
                horizon_s=horizon,
                relative_position_error_m=self.relative_position_error_m,
                relative_velocity_error_mps=self.relative_velocity_error_mps,
            )
        return _certify_combined_heading(
            self.relative_position_m,
            self.a,
            self.b,
            threshold=self.separation_threshold_m,
            horizon=horizon,
            position_error=self.relative_position_error_m,
            velocity_error=self.relative_velocity_error_mps,
            resolution_s=self.vertical.resolution_time_s,
        )

    def relevance_mask(self, *, steps: int | np.integer, step_s: float) -> NDArray[np.bool_]:
        """Return True for prediction intervals still requiring assessment.

        Entry i covers [i * step_s, (i + 1) * step_s]. False entries form a
        prefix covered by one successful check from time zero. A True entry
        need not contain a conflict and the first True is not an onset time.
        Supply a positive integer count up to 2**53 and a finite positive
        step duration. The final endpoint must be finite. Unsupported motion
        retains all intervals when lateral checking is required.
        """
        # Every index used in the fused multiply-add must be exactly representable.
        if isinstance(steps, bool) or not isinstance(steps, Integral) or not 1 <= steps <= 2**53:
            raise ValueError("steps must be a positive integer no greater than 2**53")
        steps, step_s = int(steps), _finite_float("step_s", step_s)
        if step_s <= 0.0:
            raise ValueError("step_s must be positive")

        # Round each endpoint towards the future if multiplication rounded down.
        # The duration is the binary64 value supplied by the caller.
        def end_time(count: int) -> float:
            end = count * step_s
            if math.isfinite(end) and math.fma(count, step_s, -end) > 0.0:
                return math.nextafter(end, math.inf)
            return end

        horizon = end_time(steps)
        full = self.check(horizon)
        if full.status == "certified_safe":
            return np.zeros(steps, dtype=np.bool_)
        mask = np.ones(steps, dtype=np.bool_)
        if full.status == "unsupported":
            return mask

        # Every endpoint at or beyond vertical resolution would repeat the
        # same failed lateral check. Only a certificate can advance clear.
        failed_end = full.lateral_horizon_s if isinstance(full, CombinedHeadingAssuranceResult) else horizon
        clear, upper = 0, steps
        while upper - clear > 1:
            middle = (clear + upper) // 2
            end = end_time(middle)
            if end < failed_end and self.check(end).status == "certified_safe":
                clear = middle
            else:
                upper = middle
        mask[:clear] = False
        return mask
