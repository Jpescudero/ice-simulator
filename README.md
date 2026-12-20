# ice-simulator

Simulador didáctico 2D de engelamiento y acreción de hielo sobre perfiles aerodinámicos (**«LEWICE ligero» de 1 solo paso temporal**), escrito en Python puro con módulos desacoplados del notebook para facilitar un futuro port a la web estática.

## Alcance (v1)

- Modelo **single-step**: no incluye remallado multi-paso sobre cuernos, CFD viscoso ni salpicadura de gotas supergrandes (SLD).
- Dependencias ligeras: `numpy`, `scipy`, `matplotlib`, `ipywidgets`, `jupyter`, `pytest`.

## Estructura del proyecto

```text
ice-simulator/
├── pyproject.toml           # Configuración de paquete src-layout y pytest
├── requirements.txt         # Dependencias mínimas
├── README.md
├── src/
│   └── icing/
│       ├── __init__.py      # API pública
│       ├── atmosphere.py    # Atmósfera estándar ISA + Sutherland + Tetens
│       ├── airfoil.py       # NACA 4 dígitos (coseno) + lector .dat Selig + R_LE
│       ├── panel_method.py  # Flujo potencial 2D Hess-Smith + Kutta + get_velocity
│       ├── droplets.py      # Trayectorias RK4 (Schiller-Naumann) + bisección + beta(s) + LB
│       └── messinger.py     # Convección rugosa + Messinger 1D + IPS + extrusión visual
├── tests/
│   └── test_icing.py        # Tests físicos unitarios (pytest)
└── notebooks/
    └── 01_icing_lab.ipynb   # Laboratorio didáctico e interactivo (5 secciones)
```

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

## Ejecución de tests

```bash
pytest -v
```

Los 5 tests físicos verifican (sobre un `NACA 0012`, `c = 0.533 m`, `V = 80 m/s`, `LWC = 1.0 g/m³`, `MVD = 25 µm`):

1. Simetría exacta a `alpha = 0°`, `Cp ≈ 1.0` en estancamiento y conservación de masa de agua.
2. Coherencia de `beta(0)` frente a Langmuir–Blodgett y ensanchamiento de límites al pasar de `MVD = 15` a `40 µm`.
3. Régimen *Rime* a `OAT = -25 °C` (`n ≈ 1.0`, sin *runback* relevante).
4. Régimen *Glaze* a `OAT = -5 °C` (`0 < n < 0.6`, *runback* activo, salto de `h_c` por rugosidad y picos laterales).
5. Desplazamiento físico del remanso y límite inferior hacia el intradós a `alpha = +6°`.

## Uso del notebook interactivo

```bash
jupyter notebook notebooks/01_icing_lab.ipynb
```

(O `jupyter lab notebooks/01_icing_lab.ipynb` para usar `ipywidgets` en la sección 5.)
