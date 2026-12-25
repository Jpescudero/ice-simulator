# Handoff: Validación experimental y teoría paso a paso en el notebook

> **Estado:** Punto de control seguro (*work in progress*). No se ha modificado `src/icing/`, `web_contract/`, `tests/` ni `notebooks/01_icing_lab.ipynb`. Eliminar este archivo al fusionar el PR final en `main`.

## Objetivo pendiente (solicitud original)

1. Añadir una sección de **validación experimental** en `notebooks/01_icing_lab.ipynb` contra datos experimentales reales para los 4 bloques del solver.
2. Explicar la teoría de los **4 bloques del solver paso a paso y de forma muy intuitiva ("como a tontos")**, en español:
   - Flujo potencial (Laplace / Hess–Smith + condición de Kutta).
   - 2.ª ley de Newton sobre las gotas de agua (arrastre, Schiller–Naumann, $\tau_p$, truco $0 \cdot \infty$, $\beta(s)$ y Langmuir–Blodgett).
   - Transmisión de calor (capa límite laminar/turbulenta rugosa, $Re_k = 600$, balance 1D de Messinger y fracción de congelación $n_i$).
   - Acumulación de hielo (densidad según régimen, *runback*, extrusión por bisectriz, suavizado selectivo, *loop clipping*, re-panelizado y bucle multi-paso).
3. Exponer con claridad las **limitaciones del código** y las **hipótesis principales**, conectándolas con las discrepancias observadas en la validación.

## Qué ya está hecho y verificado en esta rama

- [`data/validation/nasa_benchmarks.json`](data/validation/nasa_benchmarks.json) (46.6 KB) — conjunto limpio y trazable con los 4 pilares experimentales verificados a partir de fuentes primarias NASA/ARC:
  1. **Flujo potencial:** Gregory & O'Reilly (1970, ARC R&M 3726, $C_p$ en extradós $\alpha=0^\circ,10^\circ,15^\circ$ y $C_L$) + Ladson (1988, NASA TM-4074, $C_L, C_D$ de $-4^\circ$ a $+19^\circ$, `80/120/180 grit`), vía NASA TMR (`tmbwg.github.io/turbmodels/NACA0012_validation/`).
  2. **Gotas y $\beta(s)$:** Papadakis et al. (1994, NASA CR-4636) — coordenadas `NLF(1)-0414` (Fig. 4.1, pp. 30–31; errata `.055194`→`.051940` en `x/c=0.720751` corregida) + 57 marcadores experimentales $\beta(s)$ extraídos de Fig. 7.12(A) (p. 84, pico `0.376` vs `0.373` impreso) + ajuste empírico de Wright (2005, NASA/CR-2005-213561, 117 ensayos IRT: `a=0.94`, `n=0.4765`, $R^2=0.84$).
  3. **Transferencia de calor $h_c(s)$:** Poinsatte, Van Fossen & De Witt (1989, NASA TM-102448) — NACA 0012 ($c = 0.533\text{ m}$), Tabla 1 (10 sensores $s/c \in [-0.024, +0.083]$), `Fr_c` liso (vuelo y túnel IRT, Fig. 8 y 14) y rugosidad `Dense 2` (hemisferios de 2 mm, $k = 1.0\text{ mm}$, Fig. 14, $Re_c \approx 2.4\times 10^6$).
  4. **Acreción de hielo:** Shin & Bond (1992, NASA TM-105743, Fig. 8) — NACA 0012 ($c = 0.533\text{ m}$, $\alpha = 4^\circ$, $V_\infty = 67.056\text{ m/s}$, $\text{LWC} = 1.0\text{ g/m}^3$, $\text{MVD} = 20\,\mu\text{m}$, $t = 6\text{ min}$), 4 contornos medidos (*Measured*, trazo continuo) rectificados por marcas de eje y verificados contra NACA 0012 (`max |dy| = 0.00008c`):
     - `a_28F` ($T_T = +28\,^\circ\text{F} / -2.2\,^\circ\text{C}$, glaze severo, 75 pts)
     - `c_22F` ($T_T = +22\,^\circ\text{F} / -5.6\,^\circ\text{C}$, glaze, 97 pts)
     - `e_12F` ($T_T = +12\,^\circ\text{F} / -11.1\,^\circ\text{C}$, mixto, 64 pts)
     - `g_m15F` ($T_T = -15\,^\circ\text{F} / -26.1\,^\circ\text{C}$, rime puro, 68 pts)
- [`data/validation/README.md`](data/validation/README.md) — documentación de fuentes, método de extracción y notas.

*(Nota: los PDFs públicos originales de NASA y las imágenes intermedias de verificación con OpenCV se guardaron en el directorio local temporal de la sesión y no se suben al repositorio.)*

## Resultados previos medidos con `src/icing/` (sin modificar el solver)

Estos números se obtuvieron ejecutando `src/icing/` directamente sobre `nasa_benchmarks.json`:

- **Pilar 1 (flujo potencial, NACA 0012, `n_panels=120`, usando `s_mid >= foil.s_le` para el extradós real):**
  - $\alpha = 0^\circ$: `RMSE Cp = 0.081` (`0.067` en $x/c \ge 0.04$), $C_{p,\min}$ `-0.42` exp vs `-0.41` pred.
  - $\alpha = 10^\circ$: `RMSE Cp = 0.419` (`0.130` en $x/c \ge 0.04$), $C_{p,\min}$ `-5.24` exp vs `-6.14` pred.
  - $\alpha = 15^\circ$: `RMSE Cp = 1.099` (`0.324` en $x/c \ge 0.04$), $C_{p,\min}$ `-10.18` exp vs `-12.83` pred.
  - Ladson `80 grit` ($|\alpha| \le 10.5^\circ$): `MAE CL = 0.065`; en entrada en pérdida ($\alpha = 18.02^\circ$): `0.997` exp vs `2.151` inviscido.
- **Pilar 2 (gotas, `NLF(1)-0414`, $\alpha = 0^\circ$, $V = 73.76\text{ m/s}$, $\text{MVD} = 20\,\mu\text{m}$):**
  - Monodisperso: $\beta_{\max} = 0.625$ (en línea con el LEWICE teórico de CR-4636 ≈ `0.58`), frente a `0.373` experimental con papel secante; límites desde highlight `[-22.6, +49.5] mm` vs `[-48, +28] mm` impreso.
  - Próximo paso en notebook: añadir también suma polidispersa **Langmuir-D (7 bins)** para ilustrar el impacto de la hipótesis monodispersa.
- **Pilar 3 (calor, `NACA 0012`, $c = 0.533\text{ m}$, $Re_c = 2.42\times 10^6$):**
  - Liso (`ks=0`): $Fr_d = 0.986$ ($Fr_c = 5.53$) en remanso vs Poinsatte IRT `0.806` (vuelo `4.28` / `4.30` impreso; cilindro Frössling `0.945`). Aguas abajo (`s/c = 0.012..0.048`): ajuste ~5–7%.
  - Rugoso `Dense 2` (`ks=1.0 mm`): el modelo salta enseguida al régimen turbulento completamente rugoso ($Fr_c = 8.6\text{–}10.4$) frente al pico experimental con hemisferios espaciados (`6.54` en `s/c = 0.036`, luego `~4.0`).
- **Pilar 4 (acreción, Shin & Bond Fig. 8, $T_s = T_T - V^2/(2 c_{p,a})$, `V^2/(2cp) = 2.24 K`, `ks=0.5 mm`):**
  - `a_28F` ($T_s = -4.46\,^\circ\text{C}$, Glaze): exp `x_min/c = -0.0174`, 1p `-0.0126`, 4p `-0.0097`.
  - `c_22F` ($T_s = -7.79\,^\circ\text{C}$, Glaze): exp `x_min/c = -0.0240`, 1p `-0.0308`, 4p `-0.0312`.
  - `e_12F` ($T_s = -13.35\,^\circ\text{C}$, Mixto): exp `x_min/c = -0.0284`, 1p `-0.0495`, 4p `-0.0435`.
  - `g_m15F` ($T_s = -28.35\,^\circ\text{C}$, Rime): exp `x_min/c = -0.0258`, 1p `-0.0515`, 4p `-0.0499`.
  - **Hallazgo clave para limitaciones:** `RHO_ICE_RIME = 500 kg/m³` fijo en `atmosphere.py` explica casi el doble de espesor en Rime; con la correlación de Macklin ($\rho \approx 878\text{ kg/m}^3$), el morro escalado pasa de `-0.0499c` a **`-0.0284c`** (frente a `-0.0258c` medido).

## Próximos pasos exactos para retomar

1. **Entorno:** usar `py -3.13` (tiene `numpy`, `scipy`, `matplotlib`, `ipywidgets`, `nbconvert`, `nbformat`, `ipykernel`, `pytest`). El `py` por defecto (3.14) no tiene los paquetes instalados.
2. **Reescribir celdas markdown de `notebooks/01_icing_lab.ipynb`** (celdas 0, 2, 4, 7, 9, 11 y pulir 13) en español claro, **paso a paso y con analogías intuitivas ("como a tontos")**, cubriendo los 4 bloques del solver y manteniendo intacto el código y los widgets de las secciones 1–6.
3. **Añadir Sección 7 (Validación contra datos experimentales NASA)** cargando `data/validation/nasa_benchmarks.json`:
   - 7.1 Flujo potencial ($C_p$ Gregory & O'Reilly + $C_L$ Ladson/Gregory).
   - 7.2 Gotas y $\beta(s)$ (Papadakis `NLF(1)-0414` mono vs Langmuir-D + ajuste empírico Wright 2005 vs Langmuir–Blodgett).
   - 7.3 Calor $h_c(s)$ (Poinsatte liso y `Dense 2` en número de Frössling).
   - 7.4 Acreción de hielo (Shin & Bond Fig. 8 en 1p vs 4p + tabla de errores + sensibilidad a densidad de Macklin en Rime).
4. **Añadir Sección 8 (Hipótesis principales y limitaciones del código)** con tabla resumen enlazada a cada módulo de `src/icing/` y a la evidencia de la Sección 7.
5. **Ejecutar el notebook** (`py -3.13 -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_icing_lab.ipynb`), convertir/inspeccionar visualmente las figuras renderizadas y correr `py -3.13 -m pytest -v`.
6. **Limpiar y fusionar:** eliminar `HANDOFF.md`, hacer commit, actualizar el PR (quitar estado *draft*) y fusionar en `main`.
