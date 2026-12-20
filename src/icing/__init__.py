"""Simulador didáctico 2D de engelamiento de un solo paso temporal (`LEWICE ligero`)."""

from .airfoil import AirfoilGeometry, build_airfoil_geometry, load_selig_dat, naca4, parse_selig_text
from .atmosphere import AirProperties, get_air_properties, isa_pressure_and_temp, saturation_vapor_pressure
from .droplets import DropletResult, compute_droplet_impingement, langmuir_blodgett_beta0
from .messinger import BranchHeatBalance, MessingerResult, extrude_ice_shape, solve_messinger
from .panel_method import PotentialFlowResult, solve_potential_flow

__all__ = [
    "AirProperties",
    "AirfoilGeometry",
    "BranchHeatBalance",
    "DropletResult",
    "MessingerResult",
    "PotentialFlowResult",
    "build_airfoil_geometry",
    "compute_droplet_impingement",
    "extrude_ice_shape",
    "get_air_properties",
    "isa_pressure_and_temp",
    "langmuir_blodgett_beta0",
    "load_selig_dat",
    "naca4",
    "parse_selig_text",
    "saturation_vapor_pressure",
    "solve_messinger",
    "solve_potential_flow",
]
