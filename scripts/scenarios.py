"""Geographic setup for the visualisers and archived clearance grids.

Grid calculations can select an older solver. Keep the scenarios independent
of the numerical kernels used to draw trajectories.
"""

from dataclasses import dataclass
import math

from geometric_safety.util import DEG_TO_RAD, EARTH_RADIUS_IN_METERS, RAD_TO_DEG

DEMO_REF_LAT = 51.0
DEMO_REF_LON = -1.0


def local_xy_to_latlon(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Invert the local projection, keeping longitude unwrapped for checking map extents."""
    ref_lat_rad = ref_lat * DEG_TO_RAD
    lat = ref_lat + (north_m / EARTH_RADIUS_IN_METERS) * RAD_TO_DEG
    lon = ref_lon + (east_m / (EARTH_RADIUS_IN_METERS * math.cos(ref_lat_rad))) * RAD_TO_DEG
    return lat, lon


@dataclass(frozen=True, slots=True)
class TurnDemoScenario:
    """Initial aircraft states and limits for a two-aircraft turn example."""

    preset_id: str
    title: str
    a_lat: float
    a_lon: float
    a_heading_deg: float
    a_target_heading_deg: float
    a_speed_kt: float
    a_turn_rate_deg_sec: float
    b_east_m: float
    b_north_m: float
    b_heading_deg: float
    b_target_heading_deg: float
    b_speed_kt: float
    b_turn_rate_deg_sec: float
    speed_diff_kt: float
    separation_threshold_nm: float
    projection_time_min: float
    view_half_extent_nm: float
    grid_density: int = 75

    def b_latlon(self) -> tuple[float, float]:
        return local_xy_to_latlon(self.b_east_m, self.b_north_m, self.a_lat, self.a_lon)


TURN_DEMO_SCENARIOS: tuple[TurnDemoScenario, ...] = (
    TurnDemoScenario(
        preset_id="single_turn_dodge",
        title="A turns left onto heading 270°",
        a_lat=DEMO_REF_LAT,
        a_lon=DEMO_REF_LON,
        a_heading_deg=0.0,
        a_target_heading_deg=270.0,
        a_speed_kt=340.0,
        a_turn_rate_deg_sec=1.0,
        b_east_m=-12000.0,
        b_north_m=-4000.0,
        b_heading_deg=90.0,
        b_target_heading_deg=90.0,
        b_speed_kt=340.0,
        b_turn_rate_deg_sec=0.0,
        speed_diff_kt=25.0,
        separation_threshold_nm=5.0,
        projection_time_min=15.0,
        view_half_extent_nm=18.0,
    ),
    TurnDemoScenario(
        preset_id="single_turn_cut_in",
        title="B turns right onto heading 225°",
        a_lat=DEMO_REF_LAT,
        a_lon=DEMO_REF_LON,
        a_heading_deg=135.0,
        a_target_heading_deg=135.0,
        a_speed_kt=340.0,
        a_turn_rate_deg_sec=0.0,
        b_east_m=8000.0,
        b_north_m=-8000.0,
        b_heading_deg=180.0,
        b_target_heading_deg=225.0,
        b_speed_kt=360.0,
        b_turn_rate_deg_sec=1.0,
        speed_diff_kt=25.0,
        separation_threshold_nm=5.0,
        projection_time_min=10.0,
        view_half_extent_nm=18.0,
    ),
    TurnDemoScenario(
        preset_id="mutual_opening_turns",
        title="Both aircraft turn apart",
        a_lat=DEMO_REF_LAT,
        a_lon=DEMO_REF_LON,
        a_heading_deg=180.0,
        a_target_heading_deg=135.0,
        a_speed_kt=380.0,
        a_turn_rate_deg_sec=1.0,
        b_east_m=4000.0,
        b_north_m=-12000.0,
        b_heading_deg=225.0,
        b_target_heading_deg=270.0,
        b_speed_kt=320.0,
        b_turn_rate_deg_sec=1.0,
        speed_diff_kt=25.0,
        separation_threshold_nm=5.0,
        projection_time_min=15.0,
        view_half_extent_nm=20.0,
    ),
    TurnDemoScenario(
        preset_id="mutual_closing_turns",
        title="Both aircraft turn towards each other",
        a_lat=DEMO_REF_LAT,
        a_lon=DEMO_REF_LON,
        a_heading_deg=180.0,
        a_target_heading_deg=135.0,
        a_speed_kt=360.0,
        a_turn_rate_deg_sec=1.0,
        b_east_m=8000.0,
        b_north_m=8000.0,
        b_heading_deg=270.0,
        b_target_heading_deg=225.0,
        b_speed_kt=360.0,
        b_turn_rate_deg_sec=1.0,
        speed_diff_kt=25.0,
        separation_threshold_nm=5.0,
        projection_time_min=10.0,
        view_half_extent_nm=18.0,
    ),
)
