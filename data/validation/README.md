# Datos experimentales de validación (NASA / ARC)

Este directorio reúne datos experimentales públicos utilizados en la **Sección 7** del notebook [`notebooks/01_icing_lab.ipynb`](../../notebooks/01_icing_lab.ipynb) para validar los cuatro bloques del simulador `ice-simulator` sin inventar ni aproximar valores a mano.

## Fuentes incluidas en `nasa_benchmarks.json`

| Pilar del solver | Fuente primaria | Qué contiene | Método de obtención |
|---|---|---|---|
| **1. Flujo potencial ($C_p$, $C_L$)** | Gregory & O'Reilly (1970), *ARC R&M 3726* ($Re_c = 2.88\times 10^6$); Ladson (1988), *NASA TM-4074* ($Re_c = 6.0\times 10^6$, $M = 0.15$) | $C_p(x/c)$ en extradós ($\alpha = 0^\circ, 10^\circ, 15^\circ$) y polares $C_L(\alpha), C_D(\alpha)$ (`80/120/180 grit`) | Archivos ASCII directos del NASA Turbulence Modeling Resource (`tmbwg.github.io/turbmodels/NACA0012_validation/`) |
| **2. Gotas y captación $\beta(s)$** | Papadakis et al. (1994), *NASA CR-4636* (`DOT/FAA/CT-TN93/18`); Wright (2005), *NASA/CR-2005-213561* (117 casos IRT) | Coordenadas `NLF(1)-0414` (Fig. 4.1, pp. 30–31), 57 marcadores experimentales $\beta(s)$ en papel secante (Fig. 7.12(A), p. 84) + resumen impreso ($\bar{\beta}_{\max}=0.373$, $S_U=-48\text{ mm}$, $S_L=+28\text{ mm}$); ajuste empírico de Wright (`a=0.94`, `n=0.4765`, $R^2=0.84$) | Coordenadas transcritas y verificadas por suavidad (nota: en `x/c = 0.720751` se corrigió la errata de imprenta `.055194` a `.051940`). Marcadores $\beta(s)$ extraídos con OpenCV tras rectificación perspectiva de la Fig. 7.12(A) (error en pico: `0.376` vs `0.373` impreso) |
| **3. Transferencia de calor ($h_c$)** | Poinsatte, Van Fossen & De Witt (1989), *NASA TM-102448* (`AIAA 90-0199`) | Posiciones de sensores Tabla 1 (p. 12), número de Frössling $Fr_c = (h_c c / k_a)/\sqrt{Re_c}$ sobre **NACA 0012 ($c = 0.533\text{ m}$)** en superficie lisa (vuelo y túnel IRT, Fig. 8 y 14) y rugosidad `Dense 2` (hemisferios de 2 mm, $k = 1\text{ mm}$, Fig. 14, $Re_c \approx 2.4\times 10^6$) | Extracción por rectificación perspectiva de los TIFF a 300 dpi del informe y verificación visual de cada centroide sobre los símbolos originales (`Fr_c = 4.28` vuelo en remanso vs `4.30` impreso) |
| **4. Acreción de hielo** | Shin & Bond (1992), *NASA TM-105743* | 4 contornos experimentales medidos (*Measured*, trazo continuo) de la Fig. 8 (p. 8): NACA 0012 ($c = 0.533\text{ m}$, $\alpha = 4^\circ$, $V_\infty = 67.056\text{ m/s}$, $\text{LWC} = 1.0\text{ g/m}^3$, $\text{MVD} = 20\,\mu\text{m}$, $t = 6\text{ min}$) a $T_T = +28, +22, +12\text{ y }-15\,^\circ\text{F}$ | Escaneo a 300 dpi rectificado por marcas de eje (`x/c` y `y/c`), aislamiento por componente conexa del trazo continuo frente al trazo discontinuo `Predicted`, simplificación poligonal ($\varepsilon = 0.0005c$) y verificación visual contra el contorno limpio NACA 0012 (`max |dy| < 0.0001c`) |

## Notas de uso

- Todos los informes citados son documentos públicos del gobierno de EE. UU. obtenidos de **NASA NTRS** (`ntrs.nasa.gov`) y **NASA TMR** (`tmbwg.github.io/turbmodels`).
- La conversión de temperatura total a estática para Shin & Bond (1992) se aplica explícitamente en el notebook: $T_s = T_T - V_\infty^2 / (2 c_{p,a})$.
- Los valores de `Fr_c` extraídos de la Fig. 8 de Poinsatte (1989) en $s/c = 0$ corresponden al centroide de los símbolos superpuestos (vuelo y túnel IRT con/sin aire de pulverización).
