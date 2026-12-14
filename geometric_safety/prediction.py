"""Check one pair from a common start time over one or more prediction intervals."""

from dataclasses import KW_ONLY, dataclass
import math
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import NDArray

from geometric_safety.combined import (
    CombinedHeadingAssuranceResult,
    VerticalSeparation,
    _certify_combined_heading,
)
from geometric_safety.geographic import _relative_position_from_latlon
from geometric_safety.heading import (
    HeadingAssuranceResult,
    HeadingMotion,
    RealScalar,
    _certify_heading_separation,
    _finite_float,
    _validated_heading_inputs,
)


@dataclass(frozen=True, slots=True)
class HeadingPair:
    """Check the same two aircraft over one or more prediction horizons.

    Parameters
    ----------
    a, b : HeadingMotion
        Motions of aircraft A and B from the same initial time.
    relative_position_m : tuple of float
        Initial position of A minus B in metres, east first and north second.
    separation_threshold_m : float
        Required horizontal separation in metres.
    relative_position_error_m : float, optional
        Upper bound on the magnitude of the initial relative-position error, in metres.
    relative_velocity_error_mps : float, optional
        Upper bound on the magnitude of any additional relative-velocity error
        throughout the check, in m/s. Common additive drift cancels.
    vertical : VerticalSeparation, optional
        Altitude bands for this pair. Omit for a lateral check alone.

    Raises
    ------
    ValueError
        If a numeric input is invalid, for example a negative separation
        threshold or a non-finite position.

    Notes
    -----
    Every check starts at the same instant. Construct a new pair after a
    state update. Use ``HeadingPair.from_latlon`` for geographic positions.

    Examples
    --------
    A trails B by 12 NM and can close at up to 120 kt. At that rate the
    gap can reach 6 NM after three minutes.

    >>> from geometric_safety import HeadingMotion, HeadingPair, NMI_TO_M
    >>> a = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=300, speed_max_kt=370)
    >>> b = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=250, speed_max_kt=350)
    >>> pair = HeadingPair(a, b, relative_position_m=(0, -12 * NMI_TO_M),
    ...                    separation_threshold_m=6 * NMI_TO_M)
    >>> pair.check(120).status
    'certified_safe'
    >>> pair.relevance_mask(steps=4, step_s=60).tolist()
    [False, False, True, True]
    """

    a: HeadingMotion
    b: HeadingMotion
    _: KW_ONLY
    relative_position_m: tuple[float, float]
    separation_threshold_m: float
    relative_position_error_m: float = 0.0
    relative_velocity_error_mps: float = 0.0
    vertical: VerticalSeparation | None = None

    def __init__(
        self,
        a: HeadingMotion,
        b: HeadingMotion,
        *,
        relative_position_m: tuple[RealScalar, RealScalar],
        separation_threshold_m: RealScalar,
        relative_position_error_m: RealScalar = 0.0,
        relative_velocity_error_mps: RealScalar = 0.0,
        vertical: VerticalSeparation | None = None,
    ) -> None:
        position, threshold, position_error, velocity_error = _validated_heading_inputs(
            relative_position_m,
            separation_threshold_m,
            relative_position_error_m,
            relative_velocity_error_mps,
        )
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "relative_position_m", position)
        object.__setattr__(self, "separation_threshold_m", threshold)
        object.__setattr__(self, "relative_position_error_m", position_error)
        object.__setattr__(self, "relative_velocity_error_mps", velocity_error)
        object.__setattr__(self, "vertical", vertical)

    @classmethod
    def from_latlon(
        cls,
        a: HeadingMotion,
        b: HeadingMotion,
        *,
        a_lat: RealScalar,
        a_lon: RealScalar,
        b_lat: RealScalar,
        b_lon: RealScalar,
        separation_threshold_m: RealScalar,
        relative_position_error_m: RealScalar = 0.0,
        relative_velocity_error_mps: RealScalar = 0.0,
        vertical: VerticalSeparation | None = None,
    ) -> Self:
        """Construct a pair in a local east/north plane centred on A.

        Parameters
        ----------
        a, b : HeadingMotion
            Motions of aircraft A and B from the same initial time.
        a_lat, a_lon, b_lat, b_lon : float
            Simultaneous positions in degrees, with east-positive longitudes.
            Latitudes must lie strictly between the poles and longitudes in
            [-180, 180]. A longitude difference of exactly 180 degrees is ambiguous.
        separation_threshold_m : float
            Required horizontal separation in metres.
        relative_position_error_m : float, optional
            Upper bound on the magnitude of the initial relative-position error, in metres.
        relative_velocity_error_mps : float, optional
            Upper bound on the magnitude of any additional relative-velocity error
            throughout the check, in m/s. Common additive drift cancels.
        vertical : VerticalSeparation, optional
            Altitude bands for this pair. Omit for a lateral check alone.

        Returns
        -------
        HeadingPair
            Pair with A minus B expressed in metres.

        Raises
        ------
        ValueError
            If a coordinate is outside the stated range, the longitude difference
            is ambiguous or a separation or error bound is invalid.

        Notes
        -----
        The projection is local to A and uses the shorter longitude difference.
        Both headings refer to the same north axis. Include any projection and
        heading-frame errors in the declared bounds.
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

    def check(self, horizon_s: RealScalar) -> HeadingAssuranceResult | CombinedHeadingAssuranceResult:
        """Check separation throughout the requested horizon.

        Parameters
        ----------
        horizon_s : float
            Time in seconds from the common start, including both endpoints.

        Returns
        -------
        HeadingAssuranceResult or CombinedHeadingAssuranceResult
            Lateral result, or combined result if vertical data were supplied.
            Exclude the pair only when ``result.status == "certified_safe"``.

        Raises
        ------
        ValueError
            If the horizon is negative, non-finite or loses precision on conversion.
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

    def relevance_mask(self, *, steps: int | np.integer, step_s: RealScalar) -> NDArray[np.bool_]:
        """Identify prediction intervals that still require assessment.

        Parameters
        ----------
        steps : int
            Number of intervals, between 1 and 2**53 inclusive.
        step_s : float
            Duration in seconds of each interval. Must be finite and positive.

        Returns
        -------
        numpy.ndarray of bool
            One entry per interval. Entry i covers [i * step_s, (i + 1) * step_s].
            False marks an initial sequence of intervals for which the check
            confirms separation. True marks intervals for further assessment.

        Raises
        ------
        ValueError
            If the count or duration is invalid or the last endpoint overflows.

        Notes
        -----
        The search may leave some intervals for further assessment even when
        a longer check could confirm separation. The first True entry does
        not predict when a conflict will occur. All entries are True if the
        required lateral check is unsupported.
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

        # Once the altitude bands separate, extending the horizon repeats
        # the same lateral check. Only a shorter interval can change the result.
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
