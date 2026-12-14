"""Combine individual position and velocity errors for a pair of aircraft."""

from geometric_safety import KT_TO_MPS, HeadingAssuranceResult, HeadingMotion, certify_heading_separation

HORIZON_S = 120.0
# Each pair of values gives upper bounds on the error magnitudes for A and B.
POSITION_ERROR_BOUNDS_M = {"bounded_errors": (80.0, 120.0), "wider_position_bounds": (400.0, 400.0)}
VELOCITY_ERROR_BOUNDS_KT = (1.0, 1.0)
RESIDUAL_VELOCITY_BOUND_MPS = sum(VELOCITY_ERROR_BOUNDS_KT) * KT_TO_MPS


def run_example() -> dict[str, HeadingAssuranceResult]:
    """Compare two bounds on the initial position error for parallel tracks."""
    a = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=190.0, speed_max_kt=210.0)
    b = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=195.0, speed_max_kt=215.0)
    return {
        name: certify_heading_separation(
            relative_position_m=(0.0, 10000.0),  # A is 10 km north of B.
            a=a,
            b=b,
            separation_threshold_m=5.0 * 1852.0,
            horizon_s=HORIZON_S,
            relative_position_error_m=sum(position_bounds_m),
            relative_velocity_error_mps=RESIDUAL_VELOCITY_BOUND_MPS,
        )
        for name, position_bounds_m in POSITION_ERROR_BOUNDS_M.items()
    }


def main() -> None:
    for name, result in run_example().items():
        bound_m = sum(POSITION_ERROR_BOUNDS_M[name])
        print(f"{bound_m:g} m initial error bound, {result.inflation_m:.2f} m total allowance, {result.status}")


if __name__ == "__main__":
    main()
