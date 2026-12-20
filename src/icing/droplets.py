"""Integración 2D de trayectorias de gotas, impingement limits y eficiencia de captación beta(s).

Ecuación de movimiento con arrastre esférico de Schiller–Naumann (con régimen de Newton para Re_d > 1000):
    dV_d/dt = (18 * mu_a / (rho_w * d^2)) * (C_D * Re_d / 24) * (V_a - V_d)
    donde C_D * Re_d / 24 = 1 + 0.15 * Re_d^0.687  (Re_d <= 1000)
                          = 0.44 * Re_d / 24      (Re_d > 1000)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .atmosphere import AirProperties, RHO_WATER
from .panel_method import PotentialFlowResult


@dataclass(frozen=True)
class DropletResult:
    """Resultado de trayectorias de gotas, límites de impacto y colección local."""

    mvd_um: float
    lwc_g_m3: float
    beta: np.ndarray                 # Eficiencia de captación local beta(s) por panel, longitud M
    s_rel: np.ndarray                # Arco relativo s - s_stag en puntos medios [m], longitud M
    s_upper: float                   # Límite superior (s - s_stag) [m]
    s_lower: float                   # Límite inferior (s - s_stag) [m]
    x_upper: float                   # Coordenada x del límite superior [m]
    y_upper: float                   # Coordenada y del límite superior [m]
    x_lower: float                   # Coordenada x del límite inferior [m]
    y_lower: float                   # Coordenada y del límite inferior [m]
    y0_upper: float                  # Posición transversal inicial límite superior [m]
    y0_lower: float                  # Posición transversal inicial límite inferior [m]
    beta_stag: float                 # beta interpolado en s_rel = 0
    beta0_lb: float                  # Referencia analítica Langmuir-Blodgett (cilindro equivalente R_LE)
    trajectories: list[tuple[np.ndarray, np.ndarray, bool]]  # (xs, ys, hit)
    limit_upper_traj: tuple[np.ndarray, np.ndarray] | None
    limit_lower_traj: tuple[np.ndarray, np.ndarray] | None
    hit_s_rel: np.ndarray            # Puntos de impacto (s - s_stag) del haz fino [m]
    hit_y0: np.ndarray               # Posiciones y0 iniciales correspondientes [m]


def _stokes_drag_ratio(re_d: np.ndarray | float) -> np.ndarray | float:
    """Calcula el factor ``C_D * Re_d / 24`` (Schiller–Naumann hasta Re_d = 1000, Newton por encima)."""
    if np.isscalar(re_d):
        re_val = float(re_d)
        if re_val > 1000.0:
            return (0.44 / 24.0) * re_val
        return 1.0 + 0.15 * (re_val ** 0.687)
    re_arr = np.asarray(re_d, dtype=float)
    return np.where(
        re_arr <= 1000.0,
        1.0 + 0.15 * np.power(re_arr, 0.687),
        (0.44 / 24.0) * re_arr,
    )


def langmuir_blodgett_beta0(mvd_um: float, v_inf: float, r_le: float, air: AirProperties) -> float:
    """Eficiencia de captación en remanso ``beta_0`` para cilindro equivalente (Langmuir–Blodgett).

    Aproxima el borde de ataque mediante un cilindro de diámetro ``D = 2 * R_LE``.
    """
    d = max(float(mvd_um) * 1e-6, 1e-9)
    D = max(2.0 * float(r_le), 1e-6)
    K = (RHO_WATER * d * d * v_inf) / (18.0 * air.mu_a * D)
    Re_0 = (air.rho_a * v_inf * d) / air.mu_a
    lam_ratio = 1.0 / (0.8388 + 0.001483 * Re_0 + 0.1847 * math.sqrt(Re_0))
    K0 = 0.125 + lam_ratio * (K - 0.125)
    if K0 <= 0.125:
        return 0.0
    term = 1.40 * ((K0 - 0.125) ** 0.84)
    return float(term / (1.0 + term))


def _first_panel_intersections(
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    px0: np.ndarray,
    py0: np.ndarray,
    pdx: np.ndarray,
    pdy: np.ndarray,
    panel_s0: np.ndarray,
    panel_ds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detecta la primera intersección exacta segmento-panel para un vector de gotas."""
    n_drop = x0.size
    sx = (x1 - x0)[:, None]
    sy = (y1 - y0)[:, None]
    qx = px0[None, :] - x0[:, None]
    qy = py0[None, :] - y0[:, None]
    dx = pdx[None, :]
    dy = pdy[None, :]

    denom = sx * dy - sy * dx
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    t = (qx * dy - qy * dx) / safe_denom
    u = (qx * sy - qy * sx) / safe_denom

    hit_mask = (
        (np.abs(denom) > 1e-18)
        & (t >= -1e-10)
        & (t <= 1.0 + 1e-10)
        & (u >= -1e-10)
        & (u <= 1.0 + 1e-10)
    )

    t_clamped = np.where(hit_mask, np.clip(t, 0.0, 1.0), np.inf)
    best_idx = np.argmin(t_clamped, axis=1)
    best_t = t_clamped[np.arange(n_drop), best_idx]
    did_hit = np.isfinite(best_t)

    hit_s = np.full(n_drop, np.nan, dtype=float)
    hit_x = np.full(n_drop, np.nan, dtype=float)
    hit_y = np.full(n_drop, np.nan, dtype=float)
    if np.any(did_hit):
        rows = np.where(did_hit)[0]
        p_idx = best_idx[rows]
        u_hit = np.clip(u[rows, p_idx], 0.0, 1.0)
        hit_s[rows] = panel_s0[p_idx] + u_hit * panel_ds[p_idx]
        hit_x[rows] = px0[p_idx] + u_hit * pdx[p_idx]
        hit_y[rows] = py0[p_idx] + u_hit * pdy[p_idx]

    return did_hit, hit_s, hit_x, hit_y


def _integrate_batch(
    flow: PotentialFlowResult,
    air: AirProperties,
    mvd_um: float,
    y0_offsets: np.ndarray,
    store_paths: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, bool]]]:
    """Integra un lote de gotas desde distancia `1.5c` aguas arriba usando RK4 vectorizado."""
    foil = flow.airfoil
    c = foil.chord
    v_inf = flow.v_inf
    d = max(float(mvd_um) * 1e-6, 1e-9)

    alpha_rad = math.radians(flow.alpha_deg)
    ex, ey = math.cos(alpha_rad), math.sin(alpha_rad)
    # Vector unitario transversal perpendicular a V_inf (a +90° de la corriente libre)
    px_hat, py_hat = -ey, ex

    y0 = np.asarray(y0_offsets, dtype=float)
    n_drop = y0.size

    # Plano de lanzamiento a 1.5c aguas arriba (para alpha = 0 es exactamente x = -1.5c)
    x = -1.5 * c * ex + y0 * px_hat
    y = -1.5 * c * ey + y0 * py_hat
    vx = np.full(n_drop, flow.v_inf_x, dtype=float)
    vy = np.full(n_drop, flow.v_inf_y, dtype=float)

    # Parámetros de Schiller-Naumann
    stokes_coef = (18.0 * air.mu_a) / (RHO_WATER * d * d)
    re_coef = (air.rho_a * d) / air.mu_a
    tau_d = 1.0 / stokes_coef

    # Paso seguro para estabilidad RK4 (tener en cuenta gotas pequeñas y zonas de alto gradiente)
    re_est = re_coef * (0.25 * v_inf)
    dt_stab = 0.35 * tau_d / float(_stokes_drag_ratio(re_est))
    dt_conv_far = 0.06 * c / v_inf
    dt_conv_near = 0.012 * c / v_inf
    dt_min_est = min(dt_conv_near, dt_stab, 0.45 * tau_d)
    max_steps = int(min(2000, max(450, math.ceil(3.2 * c / (v_inf * dt_min_est)))))

    active = np.ones(n_drop, dtype=bool)
    hit = np.zeros(n_drop, dtype=bool)
    hit_s = np.full(n_drop, np.nan, dtype=float)
    hit_x = np.full(n_drop, np.nan, dtype=float)
    hit_y = np.full(n_drop, np.nan, dtype=float)

    paths_x: list[list[float]] | None = [[float(x[i])] for i in range(n_drop)] if store_paths else None
    paths_y: list[list[float]] | None = [[float(y[i])] for i in range(n_drop)] if store_paths else None

    px0 = foil.x[:-1]
    py0 = foil.y[:-1]
    pdx = np.diff(foil.x)
    pdy = np.diff(foil.y)
    panel_s0 = foil.s[:-1]
    panel_ds = foil.ds
    bb_xmin, bb_xmax = float(np.min(foil.x)), float(np.max(foil.x))
    bb_ymin, bb_ymax = float(np.min(foil.y)), float(np.max(foil.y))

    # Umbral de salida aguas abajo (proyección sobre la dirección del flujo)
    s_exit = 1.15 * c

    def accel(xa: np.ndarray, ya: np.ndarray, vxa: np.ndarray, vya: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ua, va = flow.get_velocity(xa, ya)
        rx = ua - vxa
        ry = va - vya
        rel = np.hypot(rx, ry)
        re_d = re_coef * rel
        factor = stokes_coef * _stokes_drag_ratio(re_d)
        return factor * rx, factor * ry

    for _ in range(max_steps):
        idx = np.where(active)[0]
        if idx.size == 0:
            break

        xi = x[idx]
        yi = y[idx]
        vxi = vx[idx]
        vyi = vy[idx]

        # Usar paso fino cerca del perfil para capturar la curvatura e impacto exacto
        proj_s = xi * ex + yi * ey
        near_body = (proj_s > -0.35 * c) & (proj_s < 1.05 * c)
        dt = np.where(near_body, min(dt_conv_near, dt_stab), min(dt_conv_far, 2.5 * dt_stab))
        dt = np.minimum(dt, 0.45 * tau_d)

        # RK4 vectorizado sobre las gotas activas
        k1x, k1y = vxi, vyi
        k1vx, k1vy = accel(xi, yi, vxi, vyi)

        h2 = 0.5 * dt
        k2x, k2y = vxi + h2 * k1vx, vyi + h2 * k1vy
        k2vx, k2vy = accel(xi + h2 * k1x, yi + h2 * k1y, k2x, k2y)

        k3x, k3y = vxi + h2 * k2vx, vyi + h2 * k2vy
        k3vx, k3vy = accel(xi + h2 * k2x, yi + h2 * k2y, k3x, k3y)

        k4x, k4y = vxi + dt * k3vx, vyi + dt * k3vy
        k4vx, k4vy = accel(xi + dt * k3x, yi + dt * k3y, k4x, k4y)

        xn = xi + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        yn = yi + (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        vxn = vxi + (dt / 6.0) * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx)
        vyn = vyi + (dt / 6.0) * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy)

        # Comprobar intersección solo para gotas cuyo segmento solape la caja envolvente
        in_bb = (
            (np.maximum(xi, xn) >= bb_xmin - 1e-9)
            & (np.minimum(xi, xn) <= bb_xmax + 1e-9)
            & (np.maximum(yi, yn) >= bb_ymin - 1e-9)
            & (np.minimum(yi, yn) <= bb_ymax + 1e-9)
        )
        did_hit = np.zeros(idx.size, dtype=bool)
        hs = np.full(idx.size, np.nan, dtype=float)
        hx = np.full(idx.size, np.nan, dtype=float)
        hy = np.full(idx.size, np.nan, dtype=float)
        if np.any(in_bb):
            sub = np.where(in_bb)[0]
            dh_s, hs_s, hx_s, hy_s = _first_panel_intersections(
                xi[sub], yi[sub], xn[sub], yn[sub], px0, py0, pdx, pdy, panel_s0, panel_ds
            )
            did_hit[sub] = dh_s
            hs[sub] = hs_s
            hx[sub] = hx_s
            hy[sub] = hy_s

        # Actualizar posiciones y guardar puntos de trayectoria
        x[idx] = np.where(did_hit, hx, xn)
        y[idx] = np.where(did_hit, hy, yn)
        vx[idx] = vxn
        vy[idx] = vyn

        if paths_x is not None and paths_y is not None:
            for k, gi in enumerate(idx):
                paths_x[gi].append(float(x[gi]))
                paths_y[gi].append(float(y[gi]))

        if np.any(did_hit):
            h_gi = idx[did_hit]
            hit[h_gi] = True
            hit_s[h_gi] = hs[did_hit]
            hit_x[h_gi] = hx[did_hit]
            hit_y[h_gi] = hy[did_hit]
            active[h_gi] = False

        # Marcar gotas que ya rebasaron el borde de fuga
        proj_new = xn * ex + yn * ey
        exited = (~did_hit) & (proj_new > s_exit)
        if np.any(exited):
            active[idx[exited]] = False

    trajectories: list[tuple[np.ndarray, np.ndarray, bool]] = []
    if paths_x is not None and paths_y is not None:
        for i in range(n_drop):
            trajectories.append((np.asarray(paths_x[i]), np.asarray(paths_y[i]), bool(hit[i])))

    return hit, hit_s, hit_x, hit_y, trajectories


def _bisect_limit(
    flow: PotentialFlowResult,
    air: AirProperties,
    mvd_um: float,
    y_hit: float,
    y_miss: float,
    n_iter: int = 8,
) -> tuple[float, float, float, float, tuple[np.ndarray, np.ndarray]]:
    """Refina con bisección el límite exacto de impacto entre una gota que impacta y otra que esquiva."""
    yh = float(y_hit)
    ym = float(y_miss)
    best_s, best_x, best_y = 0.0, 0.0, 0.0
    best_path: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))

    # Evaluar primero y_hit por seguridad si solo hubo un punto extremo
    h0, s0, x0, yy0, _ = _integrate_batch(flow, air, mvd_um, np.array([yh]), store_paths=False)
    if h0[0]:
        best_s, best_x, best_y = float(s0[0]), float(x0[0]), float(yy0[0])

    for _ in range(n_iter):
        mid = 0.5 * (yh + ym)
        h, s, hx, hy, _ = _integrate_batch(flow, air, mvd_um, np.array([mid]), store_paths=False)
        if h[0]:
            yh = mid
            best_s, best_x, best_y = float(s[0]), float(hx[0]), float(hy[0])
        else:
            ym = mid

    _, _, _, _, tr = _integrate_batch(flow, air, mvd_um, np.array([yh]), store_paths=True)
    if tr:
        best_path = (tr[0][0], tr[0][1])
    return yh, best_s, best_x, best_y, best_path


def compute_droplet_impingement(
    flow: PotentialFlowResult,
    air: AirProperties,
    mvd_um: float = 25.0,
    lwc_g_m3: float = 1.0,
    n_display_rays: int = 31,
    n_beta_rays: int = 45,
    bisect_steps: int = 8,
) -> DropletResult:
    """Calcula trayectorias, impingement limits refinados y ``beta(s)`` sobre todos los paneles."""
    foil = flow.airfoil
    c = foil.chord
    s_rel = foil.s_mid - flow.s_stag
    beta0_lb = langmuir_blodgett_beta0(mvd_um, flow.v_inf, foil.r_le, air)

    # Ventana transversal proyectada que cubre el perfil a cualquier ángulo moderado
    alpha_rad = math.radians(flow.alpha_deg)
    px_hat, py_hat = -math.sin(alpha_rad), math.cos(alpha_rad)
    y_proj = foil.x * px_hat + foil.y * py_hat
    margin = 0.04 * c
    y_min = float(np.min(y_proj)) - margin
    y_max = float(np.max(y_proj)) + margin
    if abs(flow.alpha_deg) < 1e-12:
        # Ventana estrictamente simétrica alrededor de y = 0 para simetría exacta
        half_span = max(abs(y_min), abs(y_max))
        y_min, y_max = -half_span, half_span

    # 1. Barrido inicial de trayectorias para localizar la banda de impacto y dibujar el campo
    n_disp = n_display_rays if n_display_rays % 2 == 1 else n_display_rays + 1
    y_disp = np.linspace(y_min, y_max, n_disp)
    hit_d, hs_d, _, _, traj_disp = _integrate_batch(flow, air, mvd_um, y_disp, store_paths=True)

    hit_idx = np.where(hit_d)[0]
    if hit_idx.size == 0:
        return DropletResult(
            mvd_um=float(mvd_um),
            lwc_g_m3=float(lwc_g_m3),
            beta=np.zeros(foil.n_panels, dtype=float),
            s_rel=s_rel,
            s_upper=0.0,
            s_lower=0.0,
            x_upper=flow.x_stag,
            y_upper=flow.y_stag,
            x_lower=flow.x_stag,
            y_lower=flow.y_stag,
            y0_upper=0.0,
            y0_lower=0.0,
            beta_stag=0.0,
            beta0_lb=beta0_lb,
            trajectories=traj_disp,
            limit_upper_traj=None,
            limit_lower_traj=None,
            hit_s_rel=np.empty(0),
            hit_y0=np.empty(0),
        )

    i_lo = int(hit_idx[0])
    i_hi = int(hit_idx[-1])
    y_miss_lo = float(y_disp[i_lo - 1]) if i_lo > 0 else float(y_disp[0] - 0.05 * c)
    y_miss_hi = float(y_disp[i_hi + 1]) if i_hi < n_disp - 1 else float(y_disp[-1] + 0.05 * c)

    # 2. Bisección para obtener límites exactos superior e inferior
    y0_lower, s_lower_abs, x_lower, y_lower, lim_lo_traj = _bisect_limit(
        flow, air, mvd_um, float(y_disp[i_lo]), y_miss_lo, n_iter=bisect_steps
    )
    y0_upper, s_upper_abs, x_upper, y_upper, lim_hi_traj = _bisect_limit(
        flow, air, mvd_um, float(y_disp[i_hi]), y_miss_hi, n_iter=bisect_steps
    )

    # 3. Haz fino estrictamente dentro de [y0_lower, y0_upper] para beta(s) conservativo
    n_fine = n_beta_rays if n_beta_rays % 2 == 1 else n_beta_rays + 1
    if n_fine < 11:
        n_fine = 11
    y_fine = np.linspace(y0_lower, y0_upper, n_fine)
    hit_f, hs_f, _, _, _ = _integrate_batch(flow, air, mvd_um, y_fine, store_paths=False)

    # Combinar extremos exactos bisecados + impactos interiores
    s_pts = [s_lower_abs]
    y_pts = [y0_lower]
    for k in range(1, n_fine - 1):
        if hit_f[k] and np.isfinite(hs_f[k]):
            s_pts.append(float(hs_f[k]))
            y_pts.append(float(y_fine[k]))
    s_pts.append(s_upper_abs)
    y_pts.append(y0_upper)

    s_arr = np.asarray(s_pts, dtype=float)
    y_arr = np.asarray(y_pts, dtype=float)
    order = np.argsort(s_arr)
    s_arr = s_arr[order]
    y_arr = y_arr[order]

    # Filtrar estrictamente creciente en s para PCHIP
    keep = np.ones(s_arr.size, dtype=bool)
    for k in range(1, s_arr.size):
        if s_arr[k] <= s_arr[k - 1] + 1e-12:
            keep[k] = False
    s_arr = s_arr[keep]
    y_arr = y_arr[keep]

    # 4. Calcular beta_i = [y0(s_{i+1}) - y0(s_i)] / ds_i (conserva masa global exactamente)
    beta = np.zeros(foil.n_panels, dtype=float)
    if s_arr.size >= 2:
        y_interp = PchipInterpolator(s_arr, y_arr, extrapolate=False)
        s_nodes = foil.s
        y_nodes = np.where(
            s_nodes <= s_arr[0],
            y_arr[0],
            np.where(s_nodes >= s_arr[-1], y_arr[-1], y_interp(np.clip(s_nodes, s_arr[0], s_arr[-1]))),
        )
        beta = np.maximum(np.diff(y_nodes) / foil.ds, 0.0)
        # En el punto de estancamiento, derivada dy0/ds de la interpolación monótona
        if s_arr[0] <= flow.s_stag <= s_arr[-1]:
            beta_stag = float(max(0.0, float(y_interp.derivative()(flow.s_stag))))
        else:
            beta_stag = 0.0
    else:
        beta_stag = 0.0

    return DropletResult(
        mvd_um=float(mvd_um),
        lwc_g_m3=float(lwc_g_m3),
        beta=beta,
        s_rel=s_rel,
        s_upper=float(s_upper_abs - flow.s_stag),
        s_lower=float(s_lower_abs - flow.s_stag),
        x_upper=float(x_upper),
        y_upper=float(y_upper),
        x_lower=float(x_lower),
        y_lower=float(y_lower),
        y0_upper=float(y0_upper),
        y0_lower=float(y0_lower),
        beta_stag=beta_stag,
        beta0_lb=beta0_lb,
        trajectories=traj_disp,
        limit_upper_traj=lim_hi_traj,
        limit_lower_traj=lim_lo_traj,
        hit_s_rel=s_arr - flow.s_stag,
        hit_y0=y_arr,
    )
