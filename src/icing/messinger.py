"""Capa límite térmica rugosa, balance 1D de Messinger, potencia antihielo y extrusión visual.

Recorre explícitamente cada rama desde el punto de estancamiento (`s = 0`):
  - Extradós (`s > 0`)
  - Intradós (`s < 0`)

El coeficiente de convección `h_c(s)` es explícito (sin bucles iterativos):
  - Región laminar de borde de ataque (tipo Frössling / Hiemenz / Makkonen integral).
  - Transición por rugosidad de hielo cuando `Re_k = Ue * k_s / nu_a >= 600`.
  - Correlación turbulenta rugosa de Kays–Crawford / Dipprey–Sabersky aguas abajo.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .airfoil import AirfoilGeometry
from .atmosphere import (
    AirProperties,
    CP_WATER,
    LEWIS_FACTOR,
    L_FUSION,
    L_VAP,
    M_RATIO,
    RHO_ICE_GLAZE,
    RHO_ICE_RIME,
    macklin_rime_density,
    saturation_vapor_pressure,
)
from .droplets import DropletResult
from .panel_method import PotentialFlowResult


@dataclass(frozen=True)
class BranchHeatBalance:
    """Flujos de calor [W/m²] y balance en un panel representativo (p. ej. estancamiento)."""

    q_conv: float
    q_evap: float
    q_sens: float
    q_kin: float
    q_latent_max: float
    q_net_cool: float
    freezing_fraction: float


@dataclass(frozen=True)
class MessingerResult:
    """Resultados 1D de Messinger ordenados en `s_rel` creciente (intradós -> LE -> extradós)."""

    s_rel: np.ndarray           # Arco relativo s - s_stag [m], longitud M
    s_over_c: np.ndarray        # s_rel / c
    x: np.ndarray               # Coordenada x de puntos medios [m]
    y: np.ndarray               # Coordenada y de puntos medios [m]
    ds: np.ndarray              # Longitud de cada panel [m]
    beta: np.ndarray            # Colección local beta(s)
    m_imp: np.ndarray           # Flujo másico impactado [kg/(m²·s)]
    m_in: np.ndarray            # Flujo másico entrante total (impacto + runback) [kg/(m²·s)]
    m_runback: np.ndarray       # Flujo másico saliente en forma líquida [kg/(m²·s)]
    h_c: np.ndarray             # Coeficiente de convección [W/(m²·K)]
    h_c_smooth: np.ndarray      # Coeficiente de convección liso (k_s = 0) para comparación [W/(m²·K)]
    turb_mask: np.ndarray       # Booleano: True si la estación es turbulenta
    s_tr_upper: float | None    # Posición s_rel [m] de transición en extradós
    s_tr_lower: float | None    # Posición s_rel [m] de transición en intradós
    n_freeze: np.ndarray        # Fracción de congelación n_i en [0, 1]
    rho_ice: np.ndarray         # Densidad de hielo estimada [kg/m³]
    thickness_m: np.ndarray     # Espesor acumulado e_i [m]
    q_conv: np.ndarray          # Flujo convectivo a T_s = 0 °C [W/m²]
    q_evap: np.ndarray          # Flujo evaporativo a T_s = 0 °C [W/m²]
    q_sens: np.ndarray          # Flujo sensible de gotas a T_s = 0 °C [W/m²]
    q_kin: np.ndarray           # Calentamiento cinético de gotas [W/m²]
    q_ips_kw_m2: np.ndarray     # Densidad de potencia antihielo running-wet (T_s = +2 °C) [kW/m²]
    p_ips_total_kw_m: float     # Potencia total antihielo sobre zona mojada [kW/m]
    regime: str                 # Clasificación global: 'Sin congelación' | 'Glaze' | 'Mixto' | 'Rime'
    n_stag: float               # Fracción de congelación más cercana a s = 0
    exposure_s: float           # Tiempo de exposición dt [s]
    ks_m: float                 # Rugosidad de hielo [m]
    t_rec_lam_c: float          # Temperatura de recuperación laminar [°C]
    t_rec_turb_c: float         # Temperatura de recuperación turbulenta [°C]
    stag_balance: BranchHeatBalance
    x_ice: np.ndarray           # Contorno extruido x [m], longitud N = M + 1
    y_ice: np.ndarray           # Contorno extruido y [m], longitud N = M + 1
    node_thickness_m: np.ndarray  # Espesor suavizado en nodos [m], longitud N = M + 1
    rime_density_model: str = "macklin"  # Modelo de densidad rime: 'macklin' | 'fixed'


def _heat_terms_at_ts(
    t_s_c: float,
    t_inf_c: float,
    t_rec_c: float,
    h_c: float,
    m_imp: float,
    v_inf: float,
    air: AirProperties,
    is_wet: bool,
) -> tuple[float, float, float, float]:
    """Evalúa `(q_conv, q_evap, q_sens, q_kin)` [W/m²] a temperatura superficial ``t_s_c``."""
    q_conv = h_c * (t_s_c - t_rec_c)
    if is_wet:
        e_s = saturation_vapor_pressure(t_s_c)
        e_inf = saturation_vapor_pressure(t_inf_c)
        q_evap = (M_RATIO * h_c * L_VAP / (air.cp_a * air.p)) * LEWIS_FACTOR * (e_s - e_inf)
    else:
        q_evap = 0.0
    q_sens = m_imp * CP_WATER * (t_s_c - t_inf_c)
    q_kin = 0.5 * m_imp * v_inf * v_inf
    return q_conv, q_evap, q_sens, q_kin


def _compute_branch_hc(
    s_abs: np.ndarray,
    ds: np.ndarray,
    ue: np.ndarray,
    air: AirProperties,
    v_inf: float,
    r_le: float,
    ks_m: float,
    re_k_crit: float = 600.0,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Calcula `h_c` explícito a lo largo de una rama saliendo desde el remanso (`s_abs` creciente)."""
    n = s_abs.size
    h_c = np.zeros(n, dtype=float)
    turb = np.zeros(n, dtype=bool)
    if n == 0:
        return h_c, turb, None

    d_le = max(2.0 * r_le, 1e-6)
    re_d = max((v_inf * d_le) / air.nu_a, 1.0)
    h_stag = 1.14 * (re_d ** 0.5) * (air.Pr ** 0.4) * (air.k_a / d_le)

    # Integral acumulada int_0^s Ue^1.87 dxi para correlación laminar de Makkonen/LEWICE
    pr_corr = (air.Pr / 0.71) ** (1.0 / 3.0)
    i_lam = 0.0
    i_turb = 0.0
    is_turb = False
    s_tr: float | None = None
    pr_t = 0.90

    for i in range(n):
        u_i = max(float(abs(ue[i])), 1e-6)
        ds_i = float(ds[i])
        s_i = max(float(s_abs[i]), 0.5 * ds_i)

        if i == 0:
            # Inicialización analítica tipo Hiemenz en el primer paso [0, s_0]
            i_lam = (u_i ** 1.87) * s_i / 2.87
        else:
            u_prev = max(float(abs(ue[i - 1])), 1e-6)
            step = max(float(s_abs[i] - s_abs[i - 1]), 1e-9)
            i_lam += 0.5 * (u_prev ** 1.87 + u_i ** 1.87) * step

        h_lam_raw = 0.296 * pr_corr * air.k_a * (u_i ** 1.435) / math.sqrt(air.nu_a * max(i_lam, 1e-30))
        # Decaimiento suave tipo Frössling cerca del remanso (h ≈ h_stag en el entorno inmediato del LE)
        ratio = s_i / (0.30 * d_le)
        blend = math.exp(-(ratio * ratio))
        h_lam = blend * h_stag + (1.0 - blend) * h_lam_raw

        # Criterio de transición temprana por rugosidad de hielo o Reynolds natural
        re_k = (u_i * ks_m) / air.nu_a if ks_m > 0.0 else 0.0
        re_s = (u_i * s_i) / air.nu_a
        if not is_turb and ((ks_m > 0.0 and re_k >= re_k_crit) or (re_s >= 5.0e5)):
            is_turb = True
            s_tr = float(s_abs[i])
            i_turb = (u_i ** 3.86) * max(0.5 * ds_i, 1e-6)

        if not is_turb:
            h_c[i] = max(h_lam, 1.0)
            turb[i] = False
        else:
            turb[i] = True
            if i > 0 and turb[i - 1]:
                u_prev = max(float(abs(ue[i - 1])), 1e-6)
                step = max(float(s_abs[i] - s_abs[i - 1]), 1e-9)
                i_turb += 0.5 * (u_prev ** 3.86 + u_i ** 3.86) * step

            if ks_m > 0.0:
                # Espesor de cantidad de movimiento turbulento (Makkonen / LEWICE)
                theta_t = max(0.036 * (air.nu_a ** 0.2) * (i_turb ** 0.8) / (u_i ** 3.29), 1e-7)
                ln_arg = (864.0 * theta_t) / ks_m + 2.568
                cf_half = min(0.018, 0.1681 / (math.log(max(ln_arg, 1.5)) ** 2))
                k_plus = max((u_i * math.sqrt(cf_half) * ks_m) / air.nu_a, 1e-3)
                # Correlación de Kays–Crawford / Dipprey–Sabersky para pared rugosa
                st_k = 1.92 / ((k_plus ** 0.45) * (air.Pr ** 0.8))
                st = cf_half / (pr_t + math.sqrt(cf_half) / st_k)
                h_turb = st * air.rho_a * u_i * air.cp_a
            else:
                # Placa plana turbulenta lisa (Kays–Crawford)
                st = 0.0287 * (max(re_s, 1e3) ** -0.2) * (air.Pr ** -0.4)
                h_turb = st * air.rho_a * u_i * air.cp_a

            h_c[i] = max(h_turb, h_lam)

    return h_c, turb, s_tr


def _march_branch_messinger(
    ds: np.ndarray,
    beta: np.ndarray,
    h_c: np.ndarray,
    turb: np.ndarray,
    lwc_kg_m3: float,
    v_inf: float,
    air: AirProperties,
    exposure_s: float,
    t_rec_lam_c: float,
    t_rec_turb_c: float,
    mvd_um: float = 25.0,
    rime_density_model: str = "macklin",
) -> dict[str, np.ndarray]:
    """Ejecuta el balance 1D encadenado de Messinger a lo largo de una rama."""
    n = ds.size
    m_imp = lwc_kg_m3 * v_inf * beta
    m_in = np.zeros(n, dtype=float)
    m_rb = np.zeros(n, dtype=float)
    n_freeze = np.zeros(n, dtype=float)
    t_inf_c = air.oat_c
    if rime_density_model == "macklin":
        rho_rime_val = macklin_rime_density(mvd_um=mvd_um, v_inf=v_inf, t_surface_c=t_inf_c)
    elif rime_density_model == "fixed":
        rho_rime_val = RHO_ICE_RIME
    else:
        raise ValueError(f"rime_density_model inválido: {rime_density_model!r}. Usa 'macklin' o 'fixed'.")
    rho_ice = np.full(n, rho_rime_val, dtype=float)
    thick = np.zeros(n, dtype=float)
    q_conv_arr = np.zeros(n, dtype=float)
    q_evap_arr = np.zeros(n, dtype=float)
    q_sens_arr = np.zeros(n, dtype=float)
    q_kin_arr = np.zeros(n, dtype=float)
    q_ips_kw = np.zeros(n, dtype=float)

    m_rb_prev = 0.0
    ds_prev = 0.0

    for i in range(n):
        ds_i = float(ds[i])
        t_rec_i = t_rec_turb_c if turb[i] else t_rec_lam_c
        rb_in = m_rb_prev * (ds_prev / ds_i) if i > 0 else 0.0
        m_in_i = float(m_imp[i]) + rb_in
        m_in[i] = m_in_i

        is_wet = m_in_i > 1e-12
        qc, qe, qs, qk = _heat_terms_at_ts(0.0, t_inf_c, t_rec_i, float(h_c[i]), float(m_imp[i]), v_inf, air, is_wet)
        q_conv_arr[i] = qc
        q_evap_arr[i] = qe
        q_sens_arr[i] = qs
        q_kin_arr[i] = qk

        if is_wet:
            q_net = qc + qe + qs - qk
            n_i = min(max(q_net / (m_in_i * L_FUSION), 0.0), 1.0)
            m_rb_i = (1.0 - n_i) * m_in_i
            rho_i = RHO_ICE_GLAZE - (RHO_ICE_GLAZE - rho_rime_val) * n_i
            e_i = (n_i * m_in_i * exposure_s) / rho_i
        else:
            n_i = 0.0
            m_rb_i = 0.0
            rho_i = rho_rime_val
            e_i = 0.0

        n_freeze[i] = n_i
        m_rb[i] = m_rb_i
        rho_ice[i] = rho_i
        thick[i] = e_i

        # Potencia antihielo running-wet (superficie mantenida a +2 °C sin congelación)
        qc_ips, qe_ips, qs_ips, qk_ips = _heat_terms_at_ts(
            2.0, t_inf_c, t_rec_i, float(h_c[i]), float(m_imp[i]), v_inf, air, is_wet
        )
        q_ips_kw[i] = max(0.0, qc_ips + qe_ips + qs_ips - qk_ips) / 1000.0

        m_rb_prev = m_rb_i
        ds_prev = ds_i

    return {
        "m_imp": m_imp,
        "m_in": m_in,
        "m_runback": m_rb,
        "n_freeze": n_freeze,
        "rho_ice": rho_ice,
        "thickness_m": thick,
        "q_conv": q_conv_arr,
        "q_evap": q_evap_arr,
        "q_sens": q_sens_arr,
        "q_kin": q_kin_arr,
        "q_ips_kw_m2": q_ips_kw,
    }


def extrude_ice_shape(
    foil: AirfoilGeometry,
    panel_thickness_m: np.ndarray,
    smooth_passes: int = 2,
    max_thickness_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extruye los nodos del perfil a lo largo de su normal exterior con suavizado ligero.

    Suaviza primero el campo escalar de espesores nodales para mantener una silueta limpia
    sin auto-intersecciones en bordes de ataque curvos.
    """
    M = foil.n_panels
    N = foil.n_nodes
    e_p = np.clip(np.asarray(panel_thickness_m, dtype=float), 0.0, max_thickness_ratio * foil.chord)

    # Normal exterior media en cada nodo (ponderada por longitud de paneles adyacentes)
    nx_n = np.zeros(N, dtype=float)
    ny_n = np.zeros(N, dtype=float)
    e_n = np.zeros(N, dtype=float)
    w_n = np.zeros(N, dtype=float)

    for j in range(M):
        wj = float(foil.ds[j])
        nx_n[j] += foil.nx[j] * wj
        ny_n[j] += foil.ny[j] * wj
        nx_n[j + 1] += foil.nx[j] * wj
        ny_n[j + 1] += foil.ny[j] * wj

        e_n[j] += e_p[j] * wj
        e_n[j + 1] += e_p[j] * wj
        w_n[j] += wj
        w_n[j + 1] += wj

    norm = np.maximum(np.hypot(nx_n, ny_n), 1e-12)
    nx_n /= norm
    ny_n /= norm
    e_n = e_n / np.maximum(w_n, 1e-12)

    # Suavizado Laplaciano ligero en el campo de espesor nodal (preservando bordes de fuga secos)
    e_s = e_n.copy()
    for _ in range(max(0, int(smooth_passes))):
        nxt = e_s.copy()
        nxt[1:-1] = 0.25 * e_s[:-2] + 0.50 * e_s[1:-1] + 0.25 * e_s[2:]
        e_s = np.where(e_n > 0.0, nxt, np.where(nxt > 1e-7 * foil.chord, 0.5 * nxt, 0.0))

    # Fijar extremos en el borde de fuga a espesor nulo si estaban secos
    if e_p[0] <= 0.0:
        e_s[0] = 0.0
    if e_p[-1] <= 0.0:
        e_s[-1] = 0.0

    x_ice = foil.x + e_s * nx_n
    y_ice = foil.y + e_s * ny_n
    return x_ice, y_ice, e_s


def _classify_regime(
    thickness_m: np.ndarray,
    n_stag: float,
    t_rec_lam_c: float,
) -> str:
    """Clasifica el régimen global de engelamiento a partir de espesor y fracción de congelación."""
    if t_rec_lam_c >= 0.0 or float(np.max(thickness_m)) < 1.0e-5:
        return "Sin congelación"
    if n_stag >= 0.90:
        return "Rime"
    if n_stag <= 0.45:
        return "Glaze"
    return "Mixto"


def solve_messinger(
    flow: PotentialFlowResult,
    droplets: DropletResult,
    air: AirProperties,
    exposure_s: float = 360.0,
    ks_m: float = 0.5e-3,
    smooth_passes: int = 2,
    rime_density_model: str = "macklin",
) -> MessingerResult:
    """Resuelve convección rugosa, balance 1D de Messinger, IPS y extrusión geométrica."""
    if exposure_s < 0.0:
        raise ValueError("El tiempo de exposición debe ser no negativo.")
    if ks_m < 0.0:
        raise ValueError("La rugosidad k_s debe ser no negativa.")
    if rime_density_model not in ("macklin", "fixed"):
        raise ValueError(f"rime_density_model inválido: {rime_density_model!r}. Usa 'macklin' o 'fixed'.")

    foil = flow.airfoil
    c = foil.chord
    v_inf = flow.v_inf
    lwc_kg_m3 = droplets.lwc_g_m3 * 1e-3

    # Temperaturas de recuperación (laminar r = sqrt(Pr), turbulenta r = Pr^(1/3))
    r_lam = math.sqrt(air.Pr)
    r_turb = air.Pr ** (1.0 / 3.0)
    t_rec_lam_c = air.oat_c + r_lam * (v_inf * v_inf) / (2.0 * air.cp_a)
    t_rec_turb_c = air.oat_c + r_turb * (v_inf * v_inf) / (2.0 * air.cp_a)

    s_rel = foil.s_mid - flow.s_stag
    # Separar en ramas extradós (s_rel >= 0) e intradós (s_rel < 0)
    up_idx = np.where(s_rel >= 0.0)[0]
    lo_idx = np.where(s_rel < 0.0)[0]

    # Ordenar ambas saliendo desde el remanso (|s_rel| creciente)
    up_idx = up_idx[np.argsort(s_rel[up_idx])]
    lo_idx = lo_idx[np.argsort(-s_rel[lo_idx])]

    h_up, t_up, s_tr_up = _compute_branch_hc(
        s_rel[up_idx], foil.ds[up_idx], flow.ue_mag[up_idx], air, v_inf, foil.r_le, ks_m
    )
    h_lo, t_lo, s_tr_lo_abs = _compute_branch_hc(
        -s_rel[lo_idx], foil.ds[lo_idx], flow.ue_mag[lo_idx], air, v_inf, foil.r_le, ks_m
    )
    s_tr_lo = -s_tr_lo_abs if s_tr_lo_abs is not None else None

    # Curva lisa de referencia (k_s = 0) para fines didácticos
    h_up_sm, _, _ = _compute_branch_hc(
        s_rel[up_idx], foil.ds[up_idx], flow.ue_mag[up_idx], air, v_inf, foil.r_le, 0.0
    )
    h_lo_sm, _, _ = _compute_branch_hc(
        -s_rel[lo_idx], foil.ds[lo_idx], flow.ue_mag[lo_idx], air, v_inf, foil.r_le, 0.0
    )

    m_up = _march_branch_messinger(
        foil.ds[up_idx], droplets.beta[up_idx], h_up, t_up,
        lwc_kg_m3, v_inf, air, exposure_s, t_rec_lam_c, t_rec_turb_c,
        mvd_um=droplets.mvd_um, rime_density_model=rime_density_model,
    )
    m_lo = _march_branch_messinger(
        foil.ds[lo_idx], droplets.beta[lo_idx], h_lo, t_lo,
        lwc_kg_m3, v_inf, air, exposure_s, t_rec_lam_c, t_rec_turb_c,
        mvd_um=droplets.mvd_um, rime_density_model=rime_density_model,
    )

    # Reensamblar en el orden geométrico original del perfil (intradós TE -> LE -> extradós TE)
    M = foil.n_panels
    h_c = np.zeros(M, dtype=float)
    h_c_smooth = np.zeros(M, dtype=float)
    turb_mask = np.zeros(M, dtype=bool)
    fields = (
        "m_imp", "m_in", "m_runback", "n_freeze", "rho_ice", "thickness_m",
        "q_conv", "q_evap", "q_sens", "q_kin", "q_ips_kw_m2",
    )
    out = {k: np.zeros(M, dtype=float) for k in fields}

    h_c[up_idx] = h_up
    h_c[lo_idx] = h_lo
    h_c_smooth[up_idx] = h_up_sm
    h_c_smooth[lo_idx] = h_lo_sm
    turb_mask[up_idx] = t_up
    turb_mask[lo_idx] = t_lo
    for k in fields:
        out[k][up_idx] = m_up[k]
        out[k][lo_idx] = m_lo[k]

    # Potencia antihielo total integrada sobre la zona mojada (m_in > 0) [kW/m]
    wet = out["m_in"] > 1e-12
    p_ips_total_kw_m = float(np.sum(out["q_ips_kw_m2"][wet] * foil.ds[wet]))

    # Estación más cercana al estancamiento (con impacto real) para métricas resumen
    imp_idx = np.where(out["m_imp"] > 1e-12)[0]
    if imp_idx.size > 0:
        i_stag_ref = int(imp_idx[int(np.argmin(np.abs(s_rel[imp_idx])))])
    else:
        i_stag_ref = int(np.argmin(np.abs(s_rel)))

    n_stag = float(out["n_freeze"][i_stag_ref])
    qc0 = float(out["q_conv"][i_stag_ref])
    qe0 = float(out["q_evap"][i_stag_ref])
    qs0 = float(out["q_sens"][i_stag_ref])
    qk0 = float(out["q_kin"][i_stag_ref])
    q_lat = float(out["m_in"][i_stag_ref] * L_FUSION)
    stag_balance = BranchHeatBalance(
        q_conv=qc0,
        q_evap=qe0,
        q_sens=qs0,
        q_kin=qk0,
        q_latent_max=q_lat,
        q_net_cool=qc0 + qe0 + qs0 - qk0,
        freezing_fraction=n_stag,
    )

    regime = _classify_regime(out["thickness_m"], n_stag, t_rec_lam_c)
    x_ice, y_ice, node_thick = extrude_ice_shape(foil, out["thickness_m"], smooth_passes=smooth_passes)

    return MessingerResult(
        s_rel=s_rel,
        s_over_c=s_rel / c,
        x=foil.x_mid.copy(),
        y=foil.y_mid.copy(),
        ds=foil.ds.copy(),
        beta=droplets.beta.copy(),
        m_imp=out["m_imp"],
        m_in=out["m_in"],
        m_runback=out["m_runback"],
        h_c=h_c,
        h_c_smooth=h_c_smooth,
        turb_mask=turb_mask,
        s_tr_upper=s_tr_up,
        s_tr_lower=s_tr_lo,
        n_freeze=out["n_freeze"],
        rho_ice=out["rho_ice"],
        thickness_m=out["thickness_m"],
        q_conv=out["q_conv"],
        q_evap=out["q_evap"],
        q_sens=out["q_sens"],
        q_kin=out["q_kin"],
        q_ips_kw_m2=out["q_ips_kw_m2"],
        p_ips_total_kw_m=p_ips_total_kw_m,
        regime=regime,
        n_stag=n_stag,
        exposure_s=float(exposure_s),
        ks_m=float(ks_m),
        t_rec_lam_c=t_rec_lam_c,
        t_rec_turb_c=t_rec_turb_c,
        stag_balance=stag_balance,
        x_ice=x_ice,
        y_ice=y_ice,
        node_thickness_m=node_thick,
        rime_density_model=rime_density_model,
    )
