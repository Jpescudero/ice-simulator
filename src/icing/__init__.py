"""Simulador didáctico 2D de engelamiento (single-step y multi-paso `LEWICE ligero` v2)."""

from .airfoil import AirfoilGeometry, build_airfoil_geometry, load_selig_dat, naca4, parse_selig_text
from .atmosphere import (
    AirProperties,
    get_air_properties,
    isa_pressure_and_temp,
    macklin_rime_density,
    saturation_vapor_pressure,
)
from .droplets import DropletResult, compute_droplet_impingement, langmuir_blodgett_beta0
from .geometry_cleanup import (
    CleanupResult,
    ContourValidationResult,
    cleanup_ice_contour,
    clip_self_intersections,
    extrude_along_bisector,
    repanel_by_arclength,
    selective_laplacian_smooth,
    validate_contour,
)
from .messinger import BranchHeatBalance, MessingerResult, extrude_ice_shape, solve_messinger
from .multistep import IcingStepResult, MultiStepResult, StepTiming, run_multistep_icing
from .panel_method import PotentialFlowResult, solve_potential_flow

__all__ = [
    "AirProperties",
    "AirfoilGeometry",
    "BranchHeatBalance",
    "CleanupResult",
    "ContourValidationResult",
    "DropletResult",
    "IcingStepResult",
    "MessingerResult",
    "MultiStepResult",
    "PotentialFlowResult",
    "StepTiming",
    "build_airfoil_geometry",
    "cleanup_ice_contour",
    "clip_self_intersections",
    "compute_droplet_impingement",
    "extrude_along_bisector",
    "extrude_ice_shape",
    "get_air_properties",
    "isa_pressure_and_temp",
    "langmuir_blodgett_beta0",
    "load_selig_dat",
    "macklin_rime_density",
    "naca4",
    "parse_selig_text",
    "repanel_by_arclength",
    "run_multistep_icing",
    "saturation_vapor_pressure",
    "selective_laplacian_smooth",
    "solve_messinger",
    "solve_potential_flow",
    "validate_contour",
]
