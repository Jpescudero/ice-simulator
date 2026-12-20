"""Higiene geométrica determinista para contornos con acreción de hielo multi-paso.

Pipeline de 4 etapas (operaciones simples sobre arrays NumPy + `math`, sin dependencias
pesadas para facilitar un port directo a TypeScript / Web Worker):

1. **Extrusión por bisectriz:** desplaza cada vértice a lo largo de la bisectriz normalizada
   de las normales exteriores de sus dos paneles adyacentes, escalada por el espesor `de_i`.
2. **Suavizado Laplaciano selectivo:** aplica 1–2 pasadas ligeras (actualización síncrona Jacobi
   para preservar simetría exacta) únicamente en los nodos con acreción y su transición inmediata.
3. **Recorte de auto-intersecciones (*loop clipping*):** busca cruces `O(N^2)` entre pares de
   segmentos no adyacentes, elimina los vértices atrapados en el bucle interior e inserta el
   punto exacto de intersección.
4. **Re-panelizado por longitud de arco:** redistribuye los nodos manteniendo mayor densidad
   en el borde de ataque / zona con hielo y acotando la razón de longitudes entre paneles vecinos.

Incluye además ``validate_contour(x, y)`` para verificar finitud, orientación consistente,
ausencia de segmentos degenerados y cero auto-intersecciones.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ContourValidationResult:
    """Diagnóstico completo de validez topológica y calidad métrica de un contorno 2D."""

    is_valid: bool
    n_nodes: int
    n_segments: int
    signed_area: float
    orientation: str  # 'cw' | 'ccw' | 'degenerate'
    n_self_intersections: int
    intersections: list[tuple[int, int, float, float]]
    min_segment_length: float
    max_segment_length: float
    n_degenerate_segments: int
    has_nan_or_inf: bool
    max_neighbor_ratio: float
    issues: list[str]

    def __bool__(self) -> bool:
        return self.is_valid


@dataclass(frozen=True)
class CleanupResult:
    """Resultado completo del pipeline ``cleanup_ice_contour``."""

    x: np.ndarray
    y: np.ndarray
    x_extruded: np.ndarray
    y_extruded: np.ndarray
    x_smoothed: np.ndarray
    y_smoothed: np.ndarray
    x_clipped: np.ndarray
    y_clipped: np.ndarray
    de_node_m: np.ndarray
    n_loops_clipped: int
    n_intersections_after_extrude: int
    n_intersections_after_smooth: int
    n_intersections_after_repanel: int
    validation: ContourValidationResult


def _signed_area(x: np.ndarray, y: np.ndarray) -> float:
    """Área con signo (fórmula del cordón). Negativa para sentido horario (CW)."""
    if x.size < 3:
        return 0.0
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _chord_scale(x: np.ndarray, y: np.ndarray) -> float:
    """Escala característica (extensión horizontal o diagonal mínima)."""
    if x.size == 0:
        return 1.0
    span_x = float(np.max(x) - np.min(x))
    span_y = float(np.max(y) - np.min(y))
    return max(span_x, span_y, 1e-12)


def _is_closed_contour(x: np.ndarray, y: np.ndarray, tol_ratio: float = 1e-9) -> bool:
    """Indica si el primer y el último nodo coinciden (borde de fuga cerrado)."""
    if x.size < 2:
        return False
    scale = _chord_scale(x, y)
    return math.hypot(float(x[-1] - x[0]), float(y[-1] - y[0])) <= tol_ratio * scale


def _deduplicate_consecutive(x: np.ndarray, y: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Elimina vértices consecutivos duplicados preservando estrictamente inicio y fin."""
    n = x.size
    if n <= 2:
        return x.copy(), y.copy()

    xs: list[float] = [float(x[0])]
    ys: list[float] = [float(y[0])]
    for i in range(1, n - 1):
        if math.hypot(float(x[i]) - xs[-1], float(y[i]) - ys[-1]) > tol:
            xs.append(float(x[i]))
            ys.append(float(y[i]))

    end_x, end_y = float(x[-1]), float(y[-1])
    if len(xs) >= 2 and math.hypot(end_x - xs[-1], end_y - ys[-1]) <= tol:
        xs[-1] = end_x
        ys[-1] = end_y
    else:
        xs.append(end_x)
        ys.append(end_y)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _segment_intersection(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
    eps: float = 1e-9,
) -> tuple[float, float] | None:
    """Intersección exacta entre los segmentos AB y CD (incluye solape colineal)."""
    rx = bx - ax
    ry = by - ay
    sx = dx - cx
    sy = dy - cy
    len_r = math.hypot(rx, ry)
    len_s = math.hypot(sx, sy)
    if len_r <= 1e-18 or len_s <= 1e-18:
        return None

    denom = rx * sy - ry * sx
    scale = len_r * len_s
    qpx = cx - ax
    qpy = cy - ay

    if abs(denom) <= 1e-12 * scale:
        # Comprobar si son colineales y se solapan
        cross_qp = qpx * ry - qpy * rx
        if abs(cross_qp) > 1e-10 * scale:
            return None
        inv_r2 = 1.0 / (len_r * len_r)
        tc = (qpx * rx + qpy * ry) * inv_r2
        td = ((dx - ax) * rx + (dy - ay) * ry) * inv_r2
        lo = max(0.0, min(tc, td))
        hi = min(1.0, max(tc, td))
        if hi >= lo - eps:
            t_mid = min(max(0.5 * (lo + hi), 0.0), 1.0)
            return ax + t_mid * rx, ay + t_mid * ry
        return None

    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        tc = min(max(t, 0.0), 1.0)
        return ax + tc * rx, ay + tc * ry
    return None


def find_self_intersections(
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-9,
) -> list[tuple[int, int, float, float]]:
    """Detecta todas las intersecciones entre pares de segmentos no adyacentes en ``O(N^2)``."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = xa.size
    m = n - 1
    if m < 3:
        return []

    closed = _is_closed_contour(xa, ya)
    hits: list[tuple[int, int, float, float]] = []

    for i in range(m):
        ax, ay = float(xa[i]), float(ya[i])
        bx, by = float(xa[i + 1]), float(ya[i + 1])
        j_start = i + 2
        for j in range(j_start, m):
            if closed and i == 0 and j == m - 1:
                continue
            pt = _segment_intersection(
                ax,
                ay,
                bx,
                by,
                float(xa[j]),
                float(ya[j]),
                float(xa[j + 1]),
                float(ya[j + 1]),
                eps=eps,
            )
            if pt is not None:
                hits.append((i, j, pt[0], pt[1]))
    return hits


def validate_contour(
    x: np.ndarray,
    y: np.ndarray,
    min_segment_len: float | None = None,
    expected_orientation: str | None = "cw",
    eps_intersect: float = 1e-9,
) -> ContourValidationResult:
    """Valida que un contorno no tenga NaN/inf, auto-intersecciones, segmentos nulos ni giro invertido."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    issues: list[str] = []

    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size:
        return ContourValidationResult(
            is_valid=False,
            n_nodes=int(xa.size),
            n_segments=0,
            signed_area=0.0,
            orientation="degenerate",
            n_self_intersections=0,
            intersections=[],
            min_segment_length=0.0,
            max_segment_length=0.0,
            n_degenerate_segments=0,
            has_nan_or_inf=False,
            max_neighbor_ratio=math.inf,
            issues=["Las coordenadas x e y deben ser arrays 1D de igual longitud."],
        )

    n = int(xa.size)
    m = max(0, n - 1)
    has_bad = bool(not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))))
    if has_bad:
        issues.append("Se han detectado valores NaN o inf en el contorno.")
        return ContourValidationResult(
            is_valid=False,
            n_nodes=n,
            n_segments=m,
            signed_area=math.nan,
            orientation="degenerate",
            n_self_intersections=0,
            intersections=[],
            min_segment_length=math.nan,
            max_segment_length=math.nan,
            n_degenerate_segments=m,
            has_nan_or_inf=True,
            max_neighbor_ratio=math.inf,
            issues=issues,
        )

    if n < 4:
        issues.append(f"Se requieren al menos 4 nodos (recibidos: {n}).")

    dx = np.diff(xa)
    dy = np.diff(ya)
    ds = np.hypot(dx, dy)
    scale = _chord_scale(xa, ya)
    min_len_thr = float(min_segment_len) if min_segment_len is not None else 1e-9 * scale

    n_deg = int(np.sum(ds <= min_len_thr))
    min_ds = float(np.min(ds)) if ds.size > 0 else 0.0
    max_ds = float(np.max(ds)) if ds.size > 0 else 0.0
    if n_deg > 0:
        issues.append(f"Se han detectado {n_deg} segmentos degenerados (ds <= {min_len_thr:.3e} m).")

    if ds.size >= 2 and np.all(ds > 0.0):
        ratios = np.maximum(ds[1:] / ds[:-1], ds[:-1] / ds[1:])
        max_ratio = float(np.max(ratios))
    else:
        max_ratio = math.inf

    area = _signed_area(xa, ya)
    area_tol = 1e-12 * scale * scale
    if abs(area) <= area_tol:
        orientation = "degenerate"
        issues.append(f"Área nula o degenerada (signed_area = {area:.3e} m²).")
    elif area < 0.0:
        orientation = "cw"
    else:
        orientation = "ccw"

    if expected_orientation is not None and orientation != expected_orientation:
        issues.append(
            f"Orientación inconsistente: obtenida '{orientation}' (área={area:.3e}), "
            f"esperada '{expected_orientation}'."
        )

    hits = find_self_intersections(xa, ya, eps=eps_intersect)
    if hits:
        issues.append(f"Se han detectado {len(hits)} auto-intersecciones.")

    return ContourValidationResult(
        is_valid=(len(issues) == 0),
        n_nodes=n,
        n_segments=m,
        signed_area=area,
        orientation=orientation,
        n_self_intersections=len(hits),
        intersections=hits,
        min_segment_length=min_ds,
        max_segment_length=max_ds,
        n_degenerate_segments=n_deg,
        has_nan_or_inf=False,
        max_neighbor_ratio=max_ratio,
        issues=issues,
    )


def extrude_along_bisector(
    x: np.ndarray,
    y: np.ndarray,
    de_panel: np.ndarray,
    max_thickness_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paso 1: desplaza cada nodo según la bisectriz normalizada de sus dos normales adyacentes."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = xa.size
    m = n - 1
    if m < 3:
        raise ValueError("El contorno debe tener al menos 3 paneles.")

    ep = np.asarray(de_panel, dtype=float)
    if ep.size != m:
        raise ValueError(f"de_panel debe tener longitud {m} (recibida: {ep.size}).")

    chord_est = max(float(np.max(xa) - np.min(xa)), 1e-12)
    ep = np.clip(ep, 0.0, max_thickness_ratio * chord_est)

    dx = np.diff(xa)
    dy = np.diff(ya)
    ds = np.hypot(dx, dy)
    safe_ds = np.maximum(ds, 1e-15)
    tx = dx / safe_ds
    ty = dy / safe_ds
    # Convención horaria (CW): normal exterior = (-ty, tx)
    nx = -ty
    ny = tx

    # Espesor nodal interpolado (ponderado por longitud de paneles vecinos)
    de_node = np.zeros(n, dtype=float)
    w_node = np.zeros(n, dtype=float)
    for j in range(m):
        wj = float(ds[j])
        de_node[j] += float(ep[j]) * wj
        de_node[j + 1] += float(ep[j]) * wj
        w_node[j] += wj
        w_node[j + 1] += wj
    de_node = de_node / np.maximum(w_node, 1e-15)

    # Mantener el borde de fuga exactamente inmóvil cuando sus paneles adyacentes están secos
    if ep[0] <= 0.0:
        de_node[0] = 0.0
    if ep[m - 1] <= 0.0:
        de_node[n - 1] = 0.0

    bnx = np.zeros(n, dtype=float)
    bny = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        bx = float(nx[i - 1] + nx[i])
        by = float(ny[i - 1] + ny[i])
        blen = math.hypot(bx, by)
        if blen > 1e-12:
            bnx[i] = bx / blen
            bny[i] = by / blen
        else:
            # Respaldo ante giro exacto de 180° (cúspide): proyectar sobre la tangente previa
            bnx[i] = float(tx[i - 1])
            bny[i] = float(ty[i - 1])

    # Extremos del borde de fuga
    if _is_closed_contour(xa, ya):
        bx = float(nx[m - 1] + nx[0])
        by = float(ny[m - 1] + ny[0])
        blen = math.hypot(bx, by)
        if blen > 1e-12:
            te_nx, te_ny = bx / blen, by / blen
        else:
            te_nx, te_ny = float(tx[m - 1]), float(ty[m - 1])
        bnx[0], bny[0] = te_nx, te_ny
        bnx[n - 1], bny[n - 1] = te_nx, te_ny
        if ep[0] > 0.0 or ep[m - 1] > 0.0:
            de_te = float((ep[0] * ds[0] + ep[m - 1] * ds[m - 1]) / max(float(ds[0] + ds[m - 1]), 1e-15))
            de_node[0] = de_te
            de_node[n - 1] = de_te
    else:
        bnx[0], bny[0] = float(nx[0]), float(ny[0])
        bnx[n - 1], bny[n - 1] = float(nx[m - 1]), float(ny[m - 1])

    x_out = xa + de_node * bnx
    y_out = ya + de_node * bny
    return x_out, y_out, de_node


def selective_laplacian_smooth(
    x: np.ndarray,
    y: np.ndarray,
    de_node: np.ndarray,
    smooth_passes: int = 2,
    smooth_weight: float = 0.30,
    transition_neighbors: int = 2,
    ice_eps_ratio: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Paso 2: suavizado Laplaciano síncrono únicamente en nodos con acreción y su transición."""
    xs = np.asarray(x, dtype=float).copy()
    ys = np.asarray(y, dtype=float).copy()
    n = xs.size
    if smooth_passes <= 0 or smooth_weight <= 0.0 or n < 5:
        return xs, ys

    chord_est = _chord_scale(xs, ys)
    active = np.asarray(de_node, dtype=float) > (ice_eps_ratio * chord_est)
    if not np.any(active):
        return xs, ys

    # Dilatar ligeramente hacia los nodos vecinos para suavizar la transición hielo -> perfil limpio
    for _ in range(max(0, int(transition_neighbors))):
        dil = active.copy()
        dil[1:-1] = active[1:-1] | active[:-2] | active[2:]
        active = dil

    # Fijar estrictamente el borde de salida y sus extremos
    active[0] = False
    active[-1] = False
    mask_int = active[1:-1]

    w = min(max(float(smooth_weight), 0.0), 0.5)
    for _ in range(int(smooth_passes)):
        avg_x = 0.5 * (xs[:-2] + xs[2:])
        avg_y = 0.5 * (ys[:-2] + ys[2:])
        nx_int = xs[1:-1] + w * (avg_x - xs[1:-1])
        ny_int = ys[1:-1] + w * (avg_y - ys[1:-1])
        xs[1:-1] = np.where(mask_int, nx_int, xs[1:-1])
        ys[1:-1] = np.where(mask_int, ny_int, ys[1:-1])

    return xs, ys


def _apply_loop_clip(
    x: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    ix: float,
    iy: float,
    dup_tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reemplaza los nodos atrapados ``i+1..j`` por el punto exacto de intersección ``(ix, iy)``."""
    left_x = x[: i + 1]
    left_y = y[: i + 1]
    right_x = x[j + 1 :]
    right_y = y[j + 1 :]

    keep_pt = (
        math.hypot(ix - float(left_x[-1]), iy - float(left_y[-1])) > dup_tol
        and math.hypot(ix - float(right_x[0]), iy - float(right_y[0])) > dup_tol
    )
    if keep_pt:
        new_x = np.concatenate([left_x, np.array([ix], dtype=float), right_x])
        new_y = np.concatenate([left_y, np.array([iy], dtype=float), right_y])
    else:
        new_x = np.concatenate([left_x, right_x])
        new_y = np.concatenate([left_y, right_y])
    return _deduplicate_consecutive(new_x, new_y, dup_tol)


def clip_self_intersections(
    x: np.ndarray,
    y: np.ndarray,
    max_iters: int | None = None,
    eps_intersect: float = 1e-9,
    dup_tol_ratio: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Paso 3: recorta lazos y «pajaritas» sustituyendo cada cruce por su punto de intersección."""
    xc = np.asarray(x, dtype=float).copy()
    yc = np.asarray(y, dtype=float).copy()
    scale = _chord_scale(xc, yc)
    dup_tol = dup_tol_ratio * scale

    xc, yc = _deduplicate_consecutive(xc, yc, dup_tol)
    if xc.size < 4:
        return xc, yc, 0

    limit = max_iters if max_iters is not None else max(16, 2 * int(xc.size))
    n_clips = 0

    for _ in range(limit):
        hits = find_self_intersections(xc, yc, eps=eps_intersect)
        if not hits:
            break

        # Elegir el cruce de mayor vano (j - i) que conserve el contorno principal (área mayor que el lazo)
        # para eliminar bucles anidados en un solo corte determinista.
        best_choice: tuple[int, np.ndarray, np.ndarray] | None = None
        fallback_choice: tuple[int, np.ndarray, np.ndarray] | None = None

        for i, j, ix, iy in hits:
            cand_x, cand_y = _apply_loop_clip(xc, yc, i, j, ix, iy, dup_tol)
            if cand_x.size < 4:
                continue

            loop_x = np.concatenate([np.array([ix], dtype=float), xc[i + 1 : j + 1]])
            loop_y = np.concatenate([np.array([iy], dtype=float), yc[i + 1 : j + 1]])
            area_kept = abs(_signed_area(cand_x, cand_y))
            area_loop = abs(_signed_area(loop_x, loop_y))
            span = j - i

            if area_kept >= area_loop:
                if best_choice is None or span > best_choice[0]:
                    best_choice = (span, cand_x, cand_y)
            else:
                if fallback_choice is None or span < fallback_choice[0]:
                    fallback_choice = (span, cand_x, cand_y)

        chosen = best_choice if best_choice is not None else fallback_choice
        if chosen is None:
            break

        xc, yc = chosen[1], chosen[2]
        n_clips += 1

    # Preservar orientación horaria del perfil
    if _signed_area(xc, yc) > 0.0:
        xc = xc[::-1].copy()
        yc = yc[::-1].copy()

    return xc, yc, n_clips


def repanel_by_arclength(
    x: np.ndarray,
    y: np.ndarray,
    n_panels: int | None = None,
    ice_node_mask: np.ndarray | None = None,
    le_cluster_factor: float = 0.22,
    te_cluster_factor: float = 0.65,
    max_neighbor_ratio: float = 1.25,
    n_grid: int = 601,
) -> tuple[np.ndarray, np.ndarray]:
    """Paso 4: redistribuye los nodos por longitud de arco con densidad adaptativa y gradiente acotado.

    La interpolación final es lineal por tramos sobre la polilínea recortada para evitar
    oscilaciones (*overshoot*) que reintroduzcan auto-intersecciones en esquinas cóncavas.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    scale = _chord_scale(xa, ya)
    xa, ya = _deduplicate_consecutive(xa, ya, 1e-11 * scale)

    n_in = xa.size
    if n_in < 4:
        return xa.copy(), ya.copy()

    m_target = int(n_panels) if n_panels is not None else (n_in - 1)
    if m_target < 3:
        raise ValueError("n_panels debe ser al menos 3.")

    ds = np.hypot(np.diff(xa), np.diff(ya))
    s = np.empty(n_in, dtype=float)
    s[0] = 0.0
    s[1:] = np.cumsum(ds)
    length = float(s[-1])
    if length <= 1e-12:
        return xa.copy(), ya.copy()

    # Malla fina impar para simetría exacta alrededor de s = L / 2
    ng = int(n_grid) if int(n_grid) % 2 == 1 else int(n_grid) + 1
    ng = max(ng, 2 * m_target + 1)
    s_grid = np.linspace(0.0, length, ng)
    d_grid = length / (ng - 1)

    x_grid = np.interp(s_grid, s, xa)
    u_grid = s_grid / length

    x_min = float(np.min(xa))
    x_span = max(float(np.max(xa) - x_min), 1e-12)
    x_norm = (x_grid - x_min) / x_span

    # Perfil de espaciado objetivo h(s): alta densidad en el borde de ataque / zona con hielo y moderada en TE
    le_dip = np.exp(-((x_norm / 0.14) ** 2))
    te_dist = np.minimum(u_grid, 1.0 - u_grid)
    te_dip = np.exp(-((te_dist / 0.09) ** 2))

    if ice_node_mask is not None and ice_node_mask.size == n_in:
        ice_vals = np.asarray(ice_node_mask, dtype=float)
        ice_grid = np.clip(np.interp(s_grid, s, ice_vals), 0.0, 1.0)
    else:
        ice_grid = np.zeros(ng, dtype=float)

    h_mean = length / m_target
    le_fac = min(max(float(le_cluster_factor), 0.12), 1.0)
    te_fac = min(max(float(te_cluster_factor), 0.25), 1.0)

    refine = np.maximum.reduce([
        (1.0 - le_fac) * le_dip,
        (1.0 - te_fac) * te_dip,
        (1.0 - le_fac) * ice_grid,
    ])
    h = np.clip(h_mean * (1.0 - refine), 0.14 * h_mean, 2.2 * h_mean)

    # Limitador bidireccional invariante de escala: primero normalizar h para que int(1/h ds) == M,
    # luego imponer |dh/ds| <= (max_neighbor_ratio - 1) de forma iterativa para garantizar que las
    # longitudes finales reales cumplan la razón entre paneles vecinos solicitada.
    h_min_cap = 0.16 * h_mean
    h_max_cap = 1.9 * h_mean
    alpha_g = max(float(max_neighbor_ratio) - 1.0, 0.05)
    max_step = alpha_g * d_grid
    for _ in range(4):
        w_tmp = 1.0 / h
        est_panels = float(np.sum(0.5 * (w_tmp[:-1] + w_tmp[1:]) * d_grid))
        if est_panels > 1e-12:
            h *= est_panels / m_target
        h = np.clip(h, h_min_cap, h_max_cap)
        for k in range(1, ng):
            limit_h = h[k - 1] + max_step
            if h[k] > limit_h:
                h[k] = limit_h
        for k in range(ng - 2, -1, -1):
            limit_h = h[k + 1] + max_step
            if h[k] > limit_h:
                h[k] = limit_h

    # Integrar la densidad w(s) = 1 / h(s) y ubicar los M + 1 nodos
    w = 1.0 / h
    cum_w = np.empty(ng, dtype=float)
    cum_w[0] = 0.0
    cum_w[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * d_grid)
    total_w = float(cum_w[-1])

    w_targets = np.linspace(0.0, total_w, m_target + 1)
    if m_target % 2 == 0:
        w_targets[m_target // 2] = 0.5 * total_w

    s_new = np.interp(w_targets, cum_w, s_grid)
    s_new[0] = 0.0
    s_new[-1] = length

    x_new = np.interp(s_new, s, xa)
    y_new = np.interp(s_new, s, ya)
    # Anclar extremos exactamente al borde de fuga original
    x_new[0], y_new[0] = float(xa[0]), float(ya[0])
    x_new[-1], y_new[-1] = float(xa[-1]), float(ya[-1])

    return x_new, y_new


def cleanup_ice_contour(
    x: np.ndarray,
    y: np.ndarray,
    de_panel: np.ndarray | None = None,
    n_panels: int | None = None,
    smooth_passes: int = 2,
    smooth_weight: float = 0.30,
    transition_neighbors: int = 2,
    max_thickness_ratio: float = 0.15,
    le_cluster_factor: float = 0.22,
    te_cluster_factor: float = 0.65,
    max_neighbor_ratio: float = 1.25,
    eps_intersect: float = 1e-9,
) -> CleanupResult:
    """Ejecuta el pipeline determinista completo de higiene geométrica en 4 pasos."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = xa.size
    m = n - 1
    if m < 3 or xa.size != ya.size:
        raise ValueError("Se requiere un contorno 1D válido con al menos 4 nodos.")

    # Orientación horaria consistente antes de extruir (n = (-ty, tx) exterior)
    if _signed_area(xa, ya) > 0.0:
        xa = xa[::-1].copy()
        ya = ya[::-1].copy()
        ep = np.asarray(de_panel, dtype=float)[::-1].copy() if de_panel is not None else np.zeros(m, dtype=float)
    else:
        ep = np.asarray(de_panel, dtype=float).copy() if de_panel is not None else np.zeros(m, dtype=float)

    # 1. Extrusión por bisectriz
    x_ext, y_ext, de_node = extrude_along_bisector(xa, ya, ep, max_thickness_ratio=max_thickness_ratio)
    n_hits_ext = len(find_self_intersections(x_ext, y_ext, eps=eps_intersect))

    # 2. Suavizado Laplaciano selectivo (solo nodos con acreción + transición)
    x_sm, y_sm = selective_laplacian_smooth(
        x_ext,
        y_ext,
        de_node,
        smooth_passes=smooth_passes,
        smooth_weight=smooth_weight,
        transition_neighbors=transition_neighbors,
    )
    n_hits_sm = len(find_self_intersections(x_sm, y_sm, eps=eps_intersect))

    # 3. Detección y recorte de auto-intersecciones (loop clipping)
    x_clip, y_clip, n_clips = clip_self_intersections(x_sm, y_sm, eps_intersect=eps_intersect)

    # Construir máscara de zona con acreción pico/cuernos (evita diluir la densidad del borde de ataque
    # sobre películas finas de runback muy aguas abajo; en recortes la zona LE sigue densa vía x_norm)
    ice_mask: np.ndarray | None = None
    if x_clip.size == n and float(np.max(de_node)) > 0.0:
        chord_est = _chord_scale(x_clip, y_clip)
        de_thr = max(1e-5 * chord_est, 0.55 * float(np.max(de_node)))
        ice_mask = de_node >= de_thr

    # 4. Re-panelizado por longitud de arco con relación entre vecinos controlada
    m_out = int(n_panels) if n_panels is not None else m
    x_out, y_out = repanel_by_arclength(
        x_clip,
        y_clip,
        n_panels=m_out,
        ice_node_mask=ice_mask,
        le_cluster_factor=le_cluster_factor,
        te_cluster_factor=te_cluster_factor,
        max_neighbor_ratio=max_neighbor_ratio,
    )

    # Salvaguarda por si una esquina muy aguda tras repanelizar genera un micro-cruce
    val = validate_contour(x_out, y_out, eps_intersect=eps_intersect)
    n_hits_rp = val.n_self_intersections
    if n_hits_rp > 0:
        x_out2, y_out2, extra_clips = clip_self_intersections(x_out, y_out, eps_intersect=eps_intersect)
        n_clips += extra_clips
        x_out, y_out = repanel_by_arclength(
            x_out2,
            y_out2,
            n_panels=m_out,
            le_cluster_factor=le_cluster_factor,
            te_cluster_factor=te_cluster_factor,
            max_neighbor_ratio=max_neighbor_ratio,
        )
        val = validate_contour(x_out, y_out, eps_intersect=eps_intersect)

    return CleanupResult(
        x=x_out,
        y=y_out,
        x_extruded=x_ext,
        y_extruded=y_ext,
        x_smoothed=x_sm,
        y_smoothed=y_sm,
        x_clipped=x_clip,
        y_clipped=y_clip,
        de_node_m=de_node,
        n_loops_clipped=n_clips,
        n_intersections_after_extrude=n_hits_ext,
        n_intersections_after_smooth=n_hits_sm,
        n_intersections_after_repanel=n_hits_rp,
        validation=val,
    )
