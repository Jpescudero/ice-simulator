"""Propiedades termofísicas del aire basadas en la atmósfera estándar ISA (ICAO / ISO 2533).

Este módulo centraliza constantes físicas del aire, el agua superenfriada y el hielo
para evitar literales repartidos por el resto del simulador y facilitar un futuro
port directo a TypeScript.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

# Constantes de la atmósfera estándar ICAO / ISO 2533
T0_K = 288.15          # Temperatura estándar a nivel del mar [K] (15.0 °C)
P0_PA = 101325.0       # Presión estándar a nivel del mar [Pa]
G0 = 9.80665           # Aceleración gravitatoria estándar [m/s^2]
R_AIR = 287.05287      # Constante específica del aire seco [J/(kg·K)]
GAMMA_AIR = 1.4        # Relación de calores específicos del aire seco
CP_AIR = 1005.0        # Calor específico a presión constante del aire [J/(kg·K)]
LAPSE_RATE = 0.0065    # Gradiente térmico troposférico [K/m]
H_TROP_M = 11000.0     # Altitud de la tropopausa [m]
T_TROP_K = T0_K - LAPSE_RATE * H_TROP_M
P_TROP_PA = P0_PA * (T_TROP_K / T0_K) ** (G0 / (R_AIR * LAPSE_RATE))

# Ley de Sutherland para viscosidad y conductividad térmica del aire seco
MU_REF = 1.716e-5      # [Pa·s] a 273.15 K
T_REF_K = 273.15       # [K]
S_MU_K = 110.4         # Constante de Sutherland para mu [K]
K_REF = 0.0241         # [W/(m·K)] a 273.15 K
S_K_K = 194.0          # Constante de Sutherland para k [K]

# Constantes de agua líquida, vapor y hielo (aprox. 0 °C)
RHO_WATER = 1000.0        # Densidad del agua líquida [kg/m^3]
RHO_ICE_RIME = 500.0      # Densidad fija orientativa de hielo rime poroso (modelo 'fixed') [kg/m^3]
RHO_ICE_RIME_MIN = 300.0  # Cota inferior física para rime esponjoso (modelo 'macklin') [kg/m^3]
RHO_ICE_GLAZE = 917.0     # Densidad del hielo glaze compacto [kg/m^3]
CP_WATER = 4218.0      # Calor específico del agua líquida cerca de 0 °C [J/(kg·K)]
CP_ICE = 2050.0        # Calor específico del hielo cerca de 0 °C [J/(kg·K)]
L_FUSION = 3.334e5     # Calor latente de fusión del agua [J/kg]
L_VAP = 2.501e6        # Calor latente de vaporización del agua a 0 °C [J/kg]
M_RATIO = 0.62198      # M_v / M_air (masa molar vapor / aire seco)
LEWIS_FACTOR = (0.715 / 0.60) ** (2.0 / 3.0)  # (Pr/Sc)^(2/3) para vapor en aire (~1.124)


@dataclass(frozen=True)
class AirProperties:
    """Estado termodinámico y de transporte del aire a altitud ``h`` y ``OAT``."""

    altitude_m: float
    oat_c: float
    T_k: float
    T_isa_c: float
    delta_isa_c: float
    p: float
    rho_a: float
    mu_a: float
    k_a: float
    nu_a: float
    cp_a: float
    Pr: float
    a_sound: float


def isa_pressure_and_temp(altitude_m: float) -> tuple[float, float]:
    """Calcula presión estática ``p`` [Pa] y temperatura ISA [°C] hasta 20 km."""
    h = min(max(float(altitude_m), 0.0), 20000.0)
    if h <= H_TROP_M:
        T_isa_k = T0_K - LAPSE_RATE * h
        p = P0_PA * (T_isa_k / T0_K) ** (G0 / (R_AIR * LAPSE_RATE))
    else:
        T_isa_k = T_TROP_K
        p = P_TROP_PA * math.exp(-G0 * (h - H_TROP_M) / (R_AIR * T_TROP_K))
    return p, T_isa_k - 273.15


def get_air_properties(altitude_m: float = 0.0, oat_c: float = -5.0) -> AirProperties:
    """Devuelve propiedades del aire a partir de la altitud ``h`` [m] y ``OAT`` [°C]."""
    p, T_isa_c = isa_pressure_and_temp(altitude_m)
    oat = min(max(float(oat_c), -75.0), 50.0)
    T_k = oat + 273.15
    rho_a = p / (R_AIR * T_k)
    mu_a = MU_REF * (T_k / T_REF_K) ** 1.5 * ((T_REF_K + S_MU_K) / (T_k + S_MU_K))
    k_a = K_REF * (T_k / T_REF_K) ** 1.5 * ((T_REF_K + S_K_K) / (T_k + S_K_K))
    nu_a = mu_a / rho_a
    Pr = CP_AIR * mu_a / k_a
    a_sound = math.sqrt(GAMMA_AIR * R_AIR * T_k)

    return AirProperties(
        altitude_m=float(altitude_m),
        oat_c=oat,
        T_k=T_k,
        T_isa_c=T_isa_c,
        delta_isa_c=oat - T_isa_c,
        p=p,
        rho_a=rho_a,
        mu_a=mu_a,
        k_a=k_a,
        nu_a=nu_a,
        cp_a=CP_AIR,
        Pr=Pr,
        a_sound=a_sound,
    )


def saturation_vapor_pressure(temp_c: float) -> float:
    """Presión de vapor de saturación sobre agua líquida mediante Tetens/Magnus [Pa]."""
    t = float(temp_c)
    return 610.94 * math.exp((17.625 * t) / (t + 243.04))


def macklin_rime_density(
    mvd_um: float,
    v_inf: float,
    t_surface_c: float,
    impact_speed_factor: float = 0.65,
) -> float:
    """Densidad empírica de hielo *rime* según Macklin (1962) [kg/m³].

    ``rho_rime = clamp(110 * (-r_um * v_imp / t_surface_c)^0.76, RHO_ICE_RIME_MIN, RHO_ICE_GLAZE)``
    donde ``r_um = MVD / 2`` [µm], ``v_imp = impact_speed_factor * v_inf`` [m/s]
    y ``t_surface_c < 0`` [°C].
    """
    t_c = float(t_surface_c)
    if t_c >= -0.05:
        return RHO_ICE_GLAZE
    r_um = 0.5 * max(float(mvd_um), 1e-3)
    v_imp = max(float(impact_speed_factor) * float(v_inf), 0.0)
    macklin_r = (r_um * v_imp) / (-t_c)
    if macklin_r <= 0.0:
        return RHO_ICE_RIME_MIN
    rho = 110.0 * (macklin_r ** 0.76)
    return float(min(max(rho, RHO_ICE_RIME_MIN), RHO_ICE_GLAZE))
