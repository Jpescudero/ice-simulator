"""Solver de flujo potencial 2D incompresible (Laplace) por método de paneles de Hess-Smith.

Formulación:
  - Cada panel `j = 0..M-1` lleva una fuente constante `q_j` y una vorticidad constante
    compartida `gamma` (M + 1 incógnitas).
  - M ecuaciones de impenetrabilidad `V · n_i = 0` evaluadas en los puntos medios.
  - 1 condición de Kutta en borde de fuga: `V_t,0 + V_t,M-1 = 0` (velocidades tangenciales
    opuestas en módulo igual porque en orientación horaria `t_0` apunta hacia adelante en
    el intradós y `t_{M-1}` apunta hacia atrás en el extradós).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .airfoil import AirfoilGeometry


@dataclass(frozen=True)
class PotentialFlowResult:
    """Resultado completo del flujo potencial 2D sobre un perfil."""

    airfoil: AirfoilGeometry
    alpha_deg: float
    v_inf: float
    q: np.ndarray          # Intensidades de fuente por panel [m/s], longitud M
    gamma: float           # Intensidad de vorticidad uniforme [m/s]
    ue: np.ndarray         # Velocidad tangencial con signo en puntos medios [m/s], longitud M
    ue_mag: np.ndarray     # Rapidez superficial |Ue| [m/s], longitud M
    cp: np.ndarray         # Coeficiente de presión Cp = 1 - (Ue/V_inf)^2, longitud M
    s_stag: float          # Posición de arco del punto de estancamiento [m]
    x_stag: float          # Coordenada x del estancamiento [m]
    y_stag: float          # Coordenada y del estancamiento [m]
    cl: float              # Coeficiente de sustentación inviscido (Kutta-Joukowski)
    v_inf_x: float
    v_inf_y: float
    _x1: np.ndarray
    _y1: np.ndarray
    _ds: np.ndarray
    _tx: np.ndarray
    _ty: np.ndarray
    _nx: np.ndarray
    _ny: np.ndarray
    cond_number: float = math.nan

    def get_velocity(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Evalúa vectorizadamente el campo de velocidades ``(u, v)`` en puntos exteriores."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        x_b, y_b = np.broadcast_arrays(x_arr, y_arr)
        orig_shape = x_b.shape

        px = x_b.ravel()[:, None]  # (P, 1)
        py = y_b.ravel()[:, None]

        # Coordenadas locales relativas a cada panel j (1, M)
        rx = px - self._x1[None, :]
        ry = py - self._y1[None, :]
        tx = self._tx[None, :]
        ty = self._ty[None, :]
        nx = self._nx[None, :]
        ny = self._ny[None, :]
        ds = self._ds[None, :]

        xi = rx * tx + ry * ty
        eta = rx * nx + ry * ny

        r1_sq = np.maximum(xi * xi + eta * eta, 1e-24)
        xi_m = xi - ds
        r2_sq = np.maximum(xi_m * xi_m + eta * eta, 1e-24)

        inv_2pi = 0.5 / math.pi
        u_s = (0.5 * inv_2pi) * np.log(r1_sq / r2_sq)
        dtheta = np.arctan2(eta * ds, xi * xi_m + eta * eta)
        w_s = inv_2pi * dtheta

        # Vórtice horario unidad: (u_v, w_v) = (w_s, -u_s)
        u_loc = u_s * self.q[None, :] + w_s * self.gamma
        w_loc = w_s * self.q[None, :] - u_s * self.gamma

        u_glob = np.sum(u_loc * tx + w_loc * nx, axis=1) + self.v_inf_x
        v_glob = np.sum(u_loc * ty + w_loc * ny, axis=1) + self.v_inf_y

        if is_scalar:
            return float(u_glob[0]), float(v_glob[0])
        return u_glob.reshape(orig_shape), v_glob.reshape(orig_shape)


def _influence_matrices(foil: AirfoilGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula matrices de influencia de fuente y vórtice en los puntos medios (M x M)."""
    M = foil.n_panels
    x1 = foil.x[:-1][None, :]
    y1 = foil.y[:-1][None, :]
    ds = foil.ds[None, :]
    tx_j = foil.tx[None, :]
    ty_j = foil.ty[None, :]
    nx_j = foil.nx[None, :]
    ny_j = foil.ny[None, :]

    px = foil.x_mid[:, None]
    py = foil.y_mid[:, None]
    rx = px - x1
    ry = py - y1

    xi = rx * tx_j + ry * ty_j
    eta = rx * nx_j + ry * ny_j

    r1_sq = np.maximum(xi * xi + eta * eta, 1e-24)
    xi_m = xi - ds
    r2_sq = np.maximum(xi_m * xi_m + eta * eta, 1e-24)

    inv_2pi = 0.5 / math.pi
    u_s = (0.5 * inv_2pi) * np.log(r1_sq / r2_sq)
    w_s = inv_2pi * np.arctan2(eta * ds, xi * xi_m + eta * eta)

    # Diagonal (auto-influencia exacta en el punto medio evaluada desde el lado exterior eta -> 0+)
    diag = np.arange(M)
    u_s[diag, diag] = 0.0
    w_s[diag, diag] = 0.5

    # Rotar velocidades locales inducidas por panel j al marco global
    u_s_gx = u_s * tx_j + w_s * nx_j
    u_s_gy = u_s * ty_j + w_s * ny_j
    u_v_gx = w_s * tx_j - u_s * nx_j
    u_v_gy = w_s * ty_j - u_s * ny_j

    # Proyectar sobre normal y tangente del panel receptor i
    tx_i = foil.tx[:, None]
    ty_i = foil.ty[:, None]
    nx_i = foil.nx[:, None]
    ny_i = foil.ny[:, None]

    vn_src = u_s_gx * nx_i + u_s_gy * ny_i
    vt_src = u_s_gx * tx_i + u_s_gy * ty_i
    vn_vor = u_v_gx * nx_i + u_v_gy * ny_i
    vt_vor = u_v_gx * tx_i + u_v_gy * ty_i
    return vn_src, vt_src, vn_vor, vt_vor


def _locate_stagnation(foil: AirfoilGeometry, ue: np.ndarray) -> tuple[float, float, float]:
    """Localiza el punto de estancamiento buscando el cruce de cero de `Ue` en el borde de ataque."""
    M = foil.n_panels
    # Buscar cambios de signo de negativo (intradós) a positivo (extradós)
    candidates: list[int] = []
    for i in range(M - 1):
        if ue[i] <= 0.0 and ue[i + 1] > 0.0:
            candidates.append(i)

    if candidates:
        # Si hubiese más de uno por ruido numérico en TE, elegir el más cercano al borde de ataque
        i_stag = min(candidates, key=lambda idx: abs(foil.s_mid[idx] - foil.s_le))
        u0, u1 = float(ue[i_stag]), float(ue[i_stag + 1])
        denom = u1 - u0
        w = (-u0 / denom) if abs(denom) > 1e-14 else 0.5
        w = min(max(w, 0.0), 1.0)
        s_stag = float((1.0 - w) * foil.s_mid[i_stag] + w * foil.s_mid[i_stag + 1])
        x_stag = float(np.interp(s_stag, foil.s, foil.x))
        y_stag = float(np.interp(s_stag, foil.s, foil.y))
        return s_stag, x_stag, y_stag

    # Respaldo: panel de menor rapidez cerca de la mitad delantera del perfil
    front = np.where(foil.x_mid < 0.35 * foil.chord)[0]
    pool = front if front.size > 0 else np.arange(M)
    i_min = int(pool[int(np.argmin(np.abs(ue[pool])))])
    return float(foil.s_mid[i_min]), float(foil.x_mid[i_min]), float(foil.y_mid[i_min])


def solve_potential_flow(
    foil: AirfoilGeometry,
    alpha_deg: float = 0.0,
    v_inf: float = 80.0,
) -> PotentialFlowResult:
    """Resuelve el flujo potencial 2D alrededor de ``foil`` con condición de Kutta."""
    if v_inf <= 0.0:
        raise ValueError("La velocidad de corriente libre V_inf debe ser positiva.")

    M = foil.n_panels
    alpha_rad = math.radians(alpha_deg)
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    v_inf_x = v_inf * ca
    v_inf_y = v_inf * sa

    vn_src, vt_src, vn_vor, vt_vor = _influence_matrices(foil)

    A = np.zeros((M + 1, M + 1), dtype=float)
    b = np.zeros(M + 1, dtype=float)

    # Impenetrabilidad en puntos medios
    A[:M, :M] = vn_src
    A[:M, M] = np.sum(vn_vor, axis=1)
    b[:M] = -(v_inf_x * foil.nx + v_inf_y * foil.ny)

    # Condición de Kutta: V_{t,0} + V_{t,M-1} = 0
    A[M, :M] = vt_src[0, :] + vt_src[M - 1, :]
    A[M, M] = float(np.sum(vt_vor[0, :] + vt_vor[M - 1, :]))
    b[M] = -(v_inf_x * (foil.tx[0] + foil.tx[M - 1]) + v_inf_y * (foil.ty[0] + foil.ty[M - 1]))

    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise RuntimeError("La matriz o el término independiente de Laplace contienen valores NaN/inf.")

    cond_number = float(np.linalg.cond(A))
    if not math.isfinite(cond_number):
        raise RuntimeError("El número de condición de la matriz de Laplace no es finito (geometría degenerada).")

    sol = np.linalg.solve(A, b)
    if not np.all(np.isfinite(sol)):
        raise RuntimeError("La solución del sistema de Laplace contiene valores NaN/inf.")
    q = sol[:M]
    gamma = float(sol[M])

    ue = vt_src @ q + np.sum(vt_vor, axis=1) * gamma + (v_inf_x * foil.tx + v_inf_y * foil.ty)
    ue_mag = np.abs(ue)
    cp = 1.0 - (ue / v_inf) ** 2
    if not (np.all(np.isfinite(ue)) and np.all(np.isfinite(cp))):
        raise RuntimeError("Las velocidades tangenciales Ue o Cp contienen valores NaN/inf.")

    s_stag, x_stag, y_stag = _locate_stagnation(foil, ue)

    # Circulación horaria positiva => CL = 2 * Gamma / (V_inf * c)
    perimeter = float(np.sum(foil.ds))
    cl = (2.0 * gamma * perimeter) / (v_inf * foil.chord)

    return PotentialFlowResult(
        airfoil=foil,
        alpha_deg=float(alpha_deg),
        v_inf=float(v_inf),
        q=q,
        gamma=gamma,
        ue=ue,
        ue_mag=ue_mag,
        cp=cp,
        s_stag=s_stag,
        x_stag=x_stag,
        y_stag=y_stag,
        cl=float(cl),
        v_inf_x=v_inf_x,
        v_inf_y=v_inf_y,
        _x1=foil.x[:-1].copy(),
        _y1=foil.y[:-1].copy(),
        _ds=foil.ds.copy(),
        _tx=foil.tx.copy(),
        _ty=foil.ty.copy(),
        _nx=foil.nx.copy(),
        _ny=foil.ny.copy(),
        cond_number=cond_number,
    )
