"""Generación de geometría de perfiles aerodinámicos (NACA 4 dígitos y `.dat` Selig).

Convención de ordenación (compatible con `mfoil` / XFOIL):
  - Sentido horario: intradós en borde de fuga (nodo 0) -> borde de ataque -> extradós en borde de fuga (nodo N-1).
  - Con esta orientación, la tangente unitaria `t` apunta hacia adelante en el intradós y
    hacia atrás en el extradós, y la normal exterior unitaria es siempre `n = (-t_y, t_x)`.
  - Todas las coordenadas se almacenan en metros escaladas por `chord` (por defecto 1.0 m).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class AirfoilGeometry:
    """Geometría discreta por paneles lista para flujo potencial, gotas y Messinger."""

    name: str
    chord: float
    x: np.ndarray          # Coordenadas x de los nodos [m], longitud N = M + 1
    y: np.ndarray          # Coordenadas y de los nodos [m], longitud N = M + 1
    s: np.ndarray          # Coordenada de arco acumulada en nodos [m], s[0] = 0
    x_mid: np.ndarray      # Coordenadas x de puntos medios [m], longitud M
    y_mid: np.ndarray      # Coordenadas y de puntos medios [m], longitud M
    s_mid: np.ndarray      # Coordenada de arco en puntos medios [m], longitud M
    ds: np.ndarray         # Longitud de cada panel [m], longitud M
    tx: np.ndarray         # Componente x tangente unitaria, longitud M
    ty: np.ndarray         # Componente y tangente unitaria, longitud M
    nx: np.ndarray         # Componente x normal exterior unitaria, longitud M
    ny: np.ndarray         # Componente y normal exterior unitaria, longitud M
    r_le: float            # Radio aproximado de borde de ataque [m]
    s_le: float            # Coordenada de arco en el borde de ataque (x mínima) [m]

    @property
    def n_nodes(self) -> int:
        return int(self.x.size)

    @property
    def n_panels(self) -> int:
        return int(self.ds.size)


def _signed_area(x: np.ndarray, y: np.ndarray) -> float:
    """Área con signo (fórmula del cordón). Positiva para polígono CCW, negativa para CW."""
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_clockwise(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Asegura orientación horaria: intradós TE -> LE -> extradós TE."""
    if _signed_area(x, y) > 0.0:
        return x[::-1].copy(), y[::-1].copy()
    return x.copy(), y.copy()


def _find_le_index(x: np.ndarray, y: np.ndarray, chord: float) -> int:
    """Devuelve el índice de borde de ataque (x mínima; en empate simétrico, el más cercano a y = 0)."""
    x_min = float(np.min(x))
    tol = 1e-12 * max(float(chord), 1e-12)
    candidates = np.where(x <= x_min + tol)[0]
    if candidates.size == 1:
        return int(candidates[0])
    best_local = int(np.argmin(np.abs(y[candidates])))
    return int(candidates[best_local])


def _estimate_le_radius(x: np.ndarray, y: np.ndarray, chord: float) -> float:
    """Estima el radio de curvatura en el borde de ataque ajustando una parábola `x(y)`."""
    i_le = _find_le_index(x, y, chord)
    half_win = 3
    idx = np.arange(max(0, i_le - half_win), min(x.size, i_le + half_win + 1))
    # Filtrar posibles duplicados si el perfil está casi cerrado en el extremo
    if idx.size < 3:
        return 0.015 * chord

    y_fit = y[idx] - y[i_le]
    x_fit = x[idx] - x[i_le]
    if np.ptp(y_fit) < 1e-9:
        return 0.015 * chord

    # Ajuste x = a * y^2 + b * y + c => curvatura en vértice kappa = 2*a / (1 + b^2)^(3/2)
    coeffs = np.polyfit(y_fit, x_fit, 2)
    a, b = float(coeffs[0]), float(coeffs[1])
    if a <= 1e-9:
        return 0.015 * chord
    # Evaluar en el vértice donde dx/dy = 0 => 2a*y_v + b = 0 -> curvatura exacta de la parábola = 2a
    return 1.0 / (2.0 * a)


def build_airfoil_geometry(
    x: np.ndarray,
    y: np.ndarray,
    name: str,
    chord: float = 1.0,
    r_le_override: float | None = None,
) -> AirfoilGeometry:
    """Construye ``AirfoilGeometry`` a partir de nodos ordenados (cualquier sentido)."""
    if chord <= 0.0:
        raise ValueError("La cuerda debe ser estrictamente positiva.")
    if x.size < 10 or x.size != y.size:
        raise ValueError("Se requieren al menos 10 nodos con igual longitud en x e y.")

    xcw, ycw = _ensure_clockwise(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    dx = np.diff(xcw)
    dy = np.diff(ycw)
    ds = np.hypot(dx, dy)
    if np.any(ds <= 1e-12 * chord):
        raise ValueError("Se han detectado paneles de longitud nula o nodos duplicados consecutivos.")

    s = np.empty(xcw.size, dtype=float)
    s[0] = 0.0
    s[1:] = np.cumsum(ds)

    x_mid = 0.5 * (xcw[:-1] + xcw[1:])
    y_mid = 0.5 * (ycw[:-1] + ycw[1:])
    s_mid = 0.5 * (s[:-1] + s[1:])

    tx = dx / ds
    ty = dy / ds
    nx = -ty
    ny = tx

    i_le = _find_le_index(xcw, ycw, chord)
    s_le = float(s[i_le])
    r_le = float(r_le_override) if r_le_override is not None else _estimate_le_radius(xcw, ycw, chord)

    return AirfoilGeometry(
        name=name,
        chord=float(chord),
        x=xcw,
        y=ycw,
        s=s,
        x_mid=x_mid,
        y_mid=y_mid,
        s_mid=s_mid,
        ds=ds,
        tx=tx,
        ty=ty,
        nx=nx,
        ny=ny,
        r_le=r_le,
        s_le=s_le,
    )


def naca4(
    code: str = "0012",
    n_panels: int = 100,
    chord: float = 1.0,
    closed_te: bool = True,
) -> AirfoilGeometry:
    """Genera un perfil analítico NACA 4 dígitos con espaciado tipo coseno.

    Se fuerza un número par de paneles para situar un nodo exactamente en el borde de ataque
    ``(0, 0)`` y garantizar simetría numérica exacta en perfiles simétricos (p. ej. NACA 0012).
    """
    code_clean = code.strip()
    if not re.fullmatch(r"\d{4}", code_clean):
        raise ValueError(f"Código NACA 4 dígitos inválido: {code!r}. Ejemplo válido: '0012' o '4412'.")
    if n_panels < 20:
        raise ValueError("n_panels debe ser al menos 20.")

    n_even = n_panels if n_panels % 2 == 0 else n_panels + 1
    half = n_even // 2

    m = int(code_clean[0]) / 100.0
    p = int(code_clean[1]) / 10.0
    t = int(code_clean[2:]) / 100.0
    if t <= 0.0 or t > 0.40:
        raise ValueError(f"Espesor NACA fuera de rango razonable: {t * 100:.0f}%.")
    if m > 0.0 and (p <= 0.0 or p >= 1.0):
        raise ValueError("Para perfiles con curvatura (m > 0), la posición p debe estar entre 1 y 9.")

    # Distribución coseno: concentra paneles en borde de ataque y borde de fuga
    theta = np.linspace(0.0, np.pi, half + 1)
    xc = 0.5 * (1.0 - np.cos(theta))

    a4 = -0.1036 if closed_te else -0.1015
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(xc, 0.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        + a4 * xc**4
    )

    if m == 0.0:
        yc = np.zeros_like(xc)
        dyc_dx = np.zeros_like(xc)
    else:
        yc = np.where(
            xc < p,
            (m / (p * p)) * (2.0 * p * xc - xc**2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
        )
        dyc_dx = np.where(
            xc < p,
            (2.0 * m / (p * p)) * (p - xc),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - xc),
        )

    ang = np.arctan(dyc_dx)
    sin_a = np.sin(ang)
    cos_a = np.cos(ang)

    xu = xc - yt * sin_a
    yu = yc + yt * cos_a
    xl = xc + yt * sin_a
    yl = yc - yt * cos_a

    # Garantizar cero exacto en x=0 (y simetría exacta si m=0)
    xu[0], xl[0] = 0.0, 0.0
    if m == 0.0:
        yu[0], yl[0] = 0.0, 0.0
    if closed_te:
        yu[-1] = yc[-1]
        yl[-1] = yc[-1]

    # Orden horario: intradós TE -> LE -> extradós TE
    x_all = np.concatenate([xl[::-1], xu[1:]]) * chord
    y_all = np.concatenate([yl[::-1], yu[1:]]) * chord

    # Radio de borde de ataque analítico exacto para NACA 4 dígitos
    r_le_exact = 1.1019 * (t * t) * chord
    return build_airfoil_geometry(x_all, y_all, name=f"NACA {code_clean}", chord=chord, r_le_override=r_le_exact)


def load_selig_dat(path: str | Path, chord: float = 1.0, name: str | None = None) -> AirfoilGeometry:
    """Carga un archivo `.dat` en formato Selig (bucle continuo desde TE superior -> LE -> TE inferior)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="ignore")
    return parse_selig_text(text, chord=chord, name=name or p.stem)


def parse_selig_text(text: str, chord: float = 1.0, name: str = "Custom Airfoil") -> AirfoilGeometry:
    """Parsea coordenadas de perfil en formato Selig desde un string de texto."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//"))]
    if not lines:
        raise ValueError("El archivo .dat está vacío.")

    header_name = name
    start = 0
    first_parts = re.split(r"[\s,;]+", lines[0])
    try:
        if len(first_parts) < 2:
            raise ValueError
        float(first_parts[0])
        float(first_parts[1])
    except ValueError:
        header_name = lines[0]
        start = 1

    coords: list[tuple[float, float]] = []
    for ln in lines[start:]:
        parts = re.split(r"[\s,;]+", ln)
        if len(parts) < 2:
            continue
        try:
            xi = float(parts[0])
            yi = float(parts[1])
        except ValueError:
            continue
        if not coords or np.hypot(xi - coords[-1][0], yi - coords[-1][1]) > 1e-10:
            coords.append((xi, yi))

    if len(coords) < 10:
        raise ValueError(f"Se encontraron muy pocos puntos ({len(coords)}) en el formato Selig.")

    arr = np.asarray(coords, dtype=float)
    x_raw, y_raw = arr[:, 0], arr[:, 1]
    x_min = float(np.min(x_raw))
    raw_chord = float(np.max(x_raw) - x_min)
    if raw_chord <= 1e-9:
        raise ValueError("Geometría degenerada: cuerda nula.")

    x_norm = ((x_raw - x_min) / raw_chord) * chord
    y_norm = (y_raw / raw_chord) * chord
    return build_airfoil_geometry(x_norm, y_norm, name=header_name, chord=chord)
