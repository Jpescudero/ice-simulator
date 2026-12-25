# ice-simulator

Simulador didáctico 2D de engelamiento y acreción de hielo sobre perfiles aerodinámicos (**«LEWICE ligero» v2**, single-step y multi-paso), escrito en Python con núcleo desacoplado del notebook y listo para portar a la web estática (`Jpescudero.github.io`, Astro + TypeScript + Web Worker).

## Características principales (v2)

- **Motor multi-paso acoplado (`run_multistep_icing`):** bucle `Laplace (Hess–Smith) → gotas (RK4 + bisección) → Messinger 1D → higiene geométrica` para `n_steps >= 1` (`n_steps = 1` es 100 % compatible con el solver v1).
- **Higiene geométrica determinista (`geometry_cleanup.py`):** extrusión por bisectriz, suavizado Laplaciano selectivo (Jacobi síncrono), recorte de auto-intersecciones (*loop clipping* `O(N²)`) y re-panelizado adaptativo por longitud de arco con control de razón entre paneles vecinos.
- **Densidad *rime* de Macklin (`v2.1`):** `rime_density_model="macklin"` por defecto (`macklin_rime_density` en `atmosphere.py`, validada frente a NASA TM-105743 Fig. 8); el modo legado `"fixed"` (`500 kg/m³`) sigue disponible para comparativa.
- **Contrato de validación para port a TypeScript (`web_contract/`):** 6 casos dorados (*golden tests*, `schema_version = 1.1.0`), presets recomendados y especificación exacta de portado.

## Estructura del proyecto

```text
ice-simulator/
├── pyproject.toml                   # Configuración de paquete src-layout y pytest
├── requirements.txt                 # Dependencias mínimas
├── README.md
├── src/
│   └── icing/
│       ├── __init__.py              # API pública
│       ├── atmosphere.py            # Atmósfera estándar ISA + Sutherland + Tetens
│       ├── airfoil.py               # NACA 4 dígitos (coseno) + lector .dat Selig + R_LE
│       ├── panel_method.py          # Flujo potencial 2D Hess-Smith + Kutta + get_velocity
│       ├── droplets.py              # Trayectorias RK4 (Schiller-Naumann) + bisección + beta(s) + LB
│       ├── messinger.py             # Convección rugosa + Messinger 1D + IPS + extrusión visual
│       ├── geometry_cleanup.py      # Extrusión, suavizado selectivo, loop clipping y re-panelizado
│       └── multistep.py             # Orquestador multi-paso y perfilado de tiempos
├── web_contract/
│   ├── export_web_contract.py       # Exportador reproducible del contrato de validación
│   ├── validation_cases.json        # 6 casos dorados + 5 presets para tests en TypeScript
│   └── PORTING_SPEC.md              # Guía exacta de portado (TS interfaces, correlaciones, tolerancias)
├── tests/
│   ├── test_icing.py                # Tests físicos unitarios v1 (pytest)
│   ├── test_multistep.py            # Tests de estrés, simetría y geometría v2 (pytest)
│   └── test_web_contract.py         # Verificación de integridad de validation_cases.json
├── data/
│   └── validation/
│       ├── README.md                # Fuentes NASA/ARC, extracción y notas
│       └── nasa_benchmarks.json     # 4 benchmarks experimentales verificados
└── notebooks/
    └── 01_icing_lab.ipynb           # Laboratorio didáctico (EN), validación e hipótesis (Secciones 1–7)
```

## Hipótesis y límites de validez del modelo

- **Compresibilidad (`M <= 0.35`):** el método de paneles de Hess–Smith resuelve Laplace 2D incompresible. Por encima de `M ≈ 0.35` (p. ej. el caso `naca0012_no_icing` a `120 m/s`), los picos de velocidad y succión subestiman el efecto real de compresibilidad.
- **Flujo adherido inviscido:** sin CFD viscoso ni separación de capa límite. Los ángulos de ataque moderados (`|α| <= 6°–8°`) y formas sin cuernos extremos entran bien en el dominio; los cuernos grandes en *glaze* severo introducen separación real que el modelo no captura.
- **Gotas esféricas Apéndice C:** arrastre de Schiller–Naumann con corte de Newton para `Re_d > 1000`, sin ruptura, deformación ni salpicadura de gotas supergrandes (SLD).
- **`r_le_override` constante entre capas:** en simulaciones multi-paso se conserva el radio de borde de ataque del perfil limpio (`1.1019 · t² · c`) para evaluar `h_stag` y la referencia de Langmuir–Blodgett de forma estable entre capas.
- **1 paso vs 4 pasos:** `n_steps = 1` sirve como aproximación rápida interactiva (y reproduce v1 exactamente), pero congela el flujo inicial durante toda la exposición. `n_steps = 4` realimenta la deformación geométrica sobre Laplace, `beta(s)` y los límites de impacto, capturando el crecimiento progresivo de cuernos.

## Instalación

```bash
python -m venv .venv
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
```

## Reproducir el contrato web (`web_contract/validation_cases.json`)

```bash
python web_contract/export_web_contract.py
```

(Si el paquete no está instalado en modo editable, añade `PYTHONPATH=src` en Linux/macOS o `$env:PYTHONPATH="src"` en PowerShell.)

## Ejecución de tests

```bash
pytest -v
```

Incluye:
- `tests/test_icing.py`: simetría, conservación de masa, Langmuir–Blodgett, regímenes *Rime*/*Glaze* y efecto del ángulo de ataque.
- `tests/test_multistep.py`: *loop clipping* sintético, compatibilidad exacta de `n_steps = 1`, robustez y simetría multi-paso.
- `tests/test_web_contract.py`: existencia, esquema y coincidencia numérica de `web_contract/validation_cases.json` frente a una ejecución en fresco del motor.

## Uso del notebook

```bash
jupyter notebook notebooks/01_icing_lab.ipynb
```

(O `jupyter lab notebooks/01_icing_lab.ipynb`. El notebook está en inglés, sin controles interactivos: cubre la teoría paso a paso en las secciones 1–4, multi-paso en la 5, validación experimental NASA en la 6 y la mejora de densidad de Macklin junto con las limitaciones restantes en la 7.)
