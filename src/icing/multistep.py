"""Motor multi-paso 2D de acreción de hielo (`LEWICE ligero` v2).

Divide el tiempo total ``time_total_s`` en ``n_steps`` pasos iguales ``dt = time_total_s / n_steps``.
En cada paso ``k = 1..n_steps``:
  1. Resuelve flujo potencial de Laplace (``solve_potential_flow``) sobre la geometría actualizada,
     verificando número de condición y ausencia de ``NaN``/``inf``.
  2. Recalcula trayectorias de gotas, *impingement limits* y ``beta(s)`` sobre el nuevo campo.
  3. Ejecuta ``solve_messinger`` durante ``dt`` y obtiene el incremento de espesor ``de_k(s)``.
  4. Aplica ``cleanup_ice_contour`` para generar y validar el contorno del paso ``k+1``.

El caso ``n_steps=1`` es 100 % compatible con la secuencia single-step original: los campos
``flow``, ``droplets`` y ``messinger`` del único paso coinciden exactamente con llamar a los
tres solvers por separado.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .airfoil import AirfoilGeometry, build_airfoil_geometry
from .atmosphere import AirProperties
from .droplets import DropletResult, compute_droplet_impingement
from .geometry_cleanup import CleanupResult, ContourValidationResult, cleanup_ice_contour, validate_contour
from .messinger import MessingerResult, solve_messinger
from .panel_method import PotentialFlowResult, solve_potential_flow


@dataclass(frozen=True)
class StepTiming:
    """Desglose de tiempos de ejecución [s] medidos con ``time.perf_counter()``."""

    t_laplace: float
    t_droplets: float
    t_messinger: float
    t_cleanup: float

    @property
    def t_total(self) -> float:
        return self.t_laplace + self.t_droplets + self.t_messinger + self.t_cleanup


@dataclass(frozen=True)
class IcingStepResult:
    """Resultados físicos, geométricos y de rendimiento de un paso individual ``k``."""

    step: int
    t_start_s: float
    t_end_s: float
    dt_s: float
    foil_in: AirfoilGeometry
    flow: PotentialFlowResult
    droplets: DropletResult
    messinger: MessingerResult
    cond_number: float
    impingement_limits: tuple[float, float]  # (s_lower, s_upper) [m] relativos a remanso
    de_panel_m: np.ndarray
    cleanup: CleanupResult
    validation: ContourValidationResult
    timing: StepTiming
    frozen_mass_kg_m: float


@dataclass(frozen=True)
class MultiStepResult:
    """Historial completo de la simulación multi-paso (capas ``k = 0..n_steps``)."""

    base_foil: AirfoilGeometry
    air: AirProperties
    alpha_deg: float
    v_inf: float
    mvd_um: float
    lwc_g_m3: float
    time_total_s: float
    dt_s: float
    n_steps: int
    ks_m: float
    contours: list[tuple[np.ndarray, np.ndarray]]  # Longitud n_steps + 1 (k = 0..n_steps)
    geometries: list[AirfoilGeometry]              # Longitud n_steps + 1 (k = 0..n_steps)
    steps: list[IcingStepResult]                   # Longitud n_steps (k = 1..n_steps)
    impingement_limits_history: list[tuple[float, float]]
    beta_history: list[tuple[np.ndarray, np.ndarray]]      # (s_rel, beta) por paso
    n_freeze_history: list[tuple[np.ndarray, np.ndarray]]  # (s_rel, n_freeze) por paso
    cond_numbers: list[float]
    validations: list[ContourValidationResult]     # Validación de cada capa k = 0..n_steps
    total_timing: StepTiming
    total_frozen_mass_kg_m: float
    max_cond_number: float
    rime_density_model: str = "macklin"

    @property
    def final_foil(self) -> AirfoilGeometry:
        return self.geometries[-1]

    @property
    def final_flow(self) -> PotentialFlowResult:
        return self.steps[-1].flow

    @property
    def final_droplets(self) -> DropletResult:
        return self.steps[-1].droplets

    @property
    def final_messinger(self) -> MessingerResult:
        return self.steps[-1].messinger

    @property
    def final_contour(self) -> tuple[np.ndarray, np.ndarray]:
        return self.contours[-1]


def run_multistep_icing(
    foil: AirfoilGeometry,
    air: AirProperties,
    alpha_deg: float = 0.0,
    v_inf: float = 80.0,
    mvd_um: float = 25.0,
    lwc_g_m3: float = 1.0,
    time_total_s: float = 360.0,
    n_steps: int = 4,
    ks_m: float = 0.5e-3,
    smooth_passes: int = 2,
    smooth_weight: float = 0.30,
    transition_neighbors: int = 2,
    n_panels: int | None = None,
    le_cluster_factor: float = 0.22,
    te_cluster_factor: float = 0.65,
    max_neighbor_ratio: float = 1.25,
    n_display_rays: int = 31,
    n_beta_rays: int = 45,
    bisect_steps: int = 8,
    max_cond_number: float = 1.0e8,
    rime_density_model: str = "macklin",
) -> MultiStepResult:
    """Ejecuta el bucle multi-paso acoplado Laplace -> gotas -> Messinger -> higiene geométrica."""
    if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool) or int(n_steps) < 1:
        raise ValueError(f"n_steps debe ser un entero >= 1 (recibido: {n_steps!r}).")
    if time_total_s < 0.0:
        raise ValueError("time_total_s debe ser no negativo.")
    if v_inf <= 0.0:
        raise ValueError("v_inf debe ser estrictamente positiva.")
    if ks_m < 0.0:
        raise ValueError("ks_m debe ser no negativa.")

    n_st = int(n_steps)
    dt_s = float(time_total_s) / n_st
    target_panels = int(n_panels) if n_panels is not None else foil.n_panels

    # Validar capa inicial (k = 0)
    val_0 = validate_contour(foil.x, foil.y)
    contours: list[tuple[np.ndarray, np.ndarray]] = [(foil.x.copy(), foil.y.copy())]
    geometries: list[AirfoilGeometry] = [foil]
    validations: list[ContourValidationResult] = [val_0]

    steps: list[IcingStepResult] = []
    imp_hist: list[tuple[float, float]] = []
    beta_hist: list[tuple[np.ndarray, np.ndarray]] = []
    n_hist: list[tuple[np.ndarray, np.ndarray]] = []
    cond_hist: list[float] = []

    tot_lap = 0.0
    tot_drop = 0.0
    tot_mess = 0.0
    tot_clean = 0.0
    tot_mass = 0.0

    current_foil = foil
    for k in range(1, n_st + 1):
        t_start = (k - 1) * dt_s
        t_end = k * dt_s

        # 1. Flujo potencial de Laplace sobre la geometría actualizada
        t0 = time.perf_counter()
        flow = solve_potential_flow(current_foil, alpha_deg=alpha_deg, v_inf=v_inf)
        t_lap = time.perf_counter() - t0

        cond_k = float(flow.cond_number)
        if not math.isfinite(cond_k) or cond_k > max_cond_number:
            raise RuntimeError(
                f"Paso {k}/{n_st}: número de condición de Laplace fuera de límite ({cond_k:.3e} > {max_cond_number:.3e})."
            )
        if not (np.all(np.isfinite(flow.ue)) and np.all(np.isfinite(flow.cp))):
            raise RuntimeError(f"Paso {k}/{n_st}: valores NaN/inf en Ue o Cp tras resolver Laplace.")

        # 2. Trayectorias de gotas, impingement limits y beta(s)
        t0 = time.perf_counter()
        drops = compute_droplet_impingement(
            flow,
            air,
            mvd_um=mvd_um,
            lwc_g_m3=lwc_g_m3,
            n_display_rays=n_display_rays,
            n_beta_rays=n_beta_rays,
            bisect_steps=bisect_steps,
        )
        t_drop = time.perf_counter() - t0

        # 3. Balance térmico 1D de Messinger durante dt
        t0 = time.perf_counter()
        mess = solve_messinger(
            flow,
            drops,
            air,
            exposure_s=dt_s,
            ks_m=ks_m,
            smooth_passes=smooth_passes,
            rime_density_model=rime_density_model,
        )
        t_mess = time.perf_counter() - t0

        de_k = mess.thickness_m.copy()
        frozen_mass_k = float(np.sum(mess.n_freeze * mess.m_in * mess.ds) * dt_s)

        # 4. Higiene geométrica (bisectriz -> suavizado selectivo -> loop clipping -> re-panelizado)
        t0 = time.perf_counter()
        cleanup = cleanup_ice_contour(
            current_foil.x,
            current_foil.y,
            de_panel=de_k,
            n_panels=target_panels,
            smooth_passes=smooth_passes,
            smooth_weight=smooth_weight,
            transition_neighbors=transition_neighbors,
            le_cluster_factor=le_cluster_factor,
            te_cluster_factor=te_cluster_factor,
            max_neighbor_ratio=max_neighbor_ratio,
        )
        val_k = cleanup.validation
        if not val_k.is_valid:
            raise RuntimeError(
                f"Paso {k}/{n_st}: el contorno tras geometry_cleanup no es válido: {val_k.issues}"
            )
        # Mantener r_le del perfil limpio como referencia consistente para h_stag y Langmuir–Blodgett
        next_foil = build_airfoil_geometry(
            cleanup.x,
            cleanup.y,
            name=foil.name,
            chord=foil.chord,
            r_le_override=foil.r_le,
        )
        t_clean = time.perf_counter() - t0

        timing = StepTiming(
            t_laplace=t_lap,
            t_droplets=t_drop,
            t_messinger=t_mess,
            t_cleanup=t_clean,
        )
        imp_limits = (float(drops.s_lower), float(drops.s_upper))

        steps.append(
            IcingStepResult(
                step=k,
                t_start_s=t_start,
                t_end_s=t_end,
                dt_s=dt_s,
                foil_in=current_foil,
                flow=flow,
                droplets=drops,
                messinger=mess,
                cond_number=cond_k,
                impingement_limits=imp_limits,
                de_panel_m=de_k,
                cleanup=cleanup,
                validation=val_k,
                timing=timing,
                frozen_mass_kg_m=frozen_mass_k,
            )
        )
        contours.append((cleanup.x.copy(), cleanup.y.copy()))
        geometries.append(next_foil)
        validations.append(val_k)
        imp_hist.append(imp_limits)
        beta_hist.append((drops.s_rel.copy(), drops.beta.copy()))
        n_hist.append((mess.s_rel.copy(), mess.n_freeze.copy()))
        cond_hist.append(cond_k)

        tot_lap += t_lap
        tot_drop += t_drop
        tot_mess += t_mess
        tot_clean += t_clean
        tot_mass += frozen_mass_k
        current_foil = next_foil

    total_timing = StepTiming(
        t_laplace=tot_lap,
        t_droplets=tot_drop,
        t_messinger=tot_mess,
        t_cleanup=tot_clean,
    )
    return MultiStepResult(
        base_foil=foil,
        air=air,
        alpha_deg=float(alpha_deg),
        v_inf=float(v_inf),
        mvd_um=float(mvd_um),
        lwc_g_m3=float(lwc_g_m3),
        time_total_s=float(time_total_s),
        dt_s=dt_s,
        n_steps=n_st,
        ks_m=float(ks_m),
        contours=contours,
        geometries=geometries,
        steps=steps,
        impingement_limits_history=imp_hist,
        beta_history=beta_hist,
        n_freeze_history=n_hist,
        cond_numbers=cond_hist,
        validations=validations,
        total_timing=total_timing,
        total_frozen_mass_kg_m=tot_mass,
        max_cond_number=max(cond_hist) if cond_hist else math.nan,
        rime_density_model=rime_density_model,
    )
