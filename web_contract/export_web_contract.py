"""Generate the reproducible web-port validation contract for Jpescudero.github.io.

Run from repository root:
    python web_contract/export_web_contract.py

Produces:
    web_contract/validation_cases.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from icing import get_air_properties, naca4, run_multistep_icing

SIG_DIGITS = 6
OUTPUT_PATH = Path(__file__).resolve().parent / "validation_cases.json"

DEFAULT_SOLVER_PARAMS: dict[str, Any] = {
    "altitude_m": 0.0,
    "ks_m": 0.5e-3,
    "n_panels": 100,
    "n_display_rays": 31,
    "n_beta_rays": 45,
    "bisect_steps": 8,
    "smooth_passes": 2,
    "smooth_weight": 0.30,
    "transition_neighbors": 2,
    "le_cluster_factor": 0.22,
    "te_cluster_factor": 0.65,
    "max_neighbor_ratio": 1.25,
    "rime_density_model": "macklin",
}

GOLDEN_CASES: list[dict[str, Any]] = [
    {
        "id": "naca0012_rime_1step",
        "description": "Pure Rime single-step NACA 0012 at alpha=0 deg (exact symmetry & fast interactive baseline).",
        "airfoil": "0012",
        "chord_m": 0.533,
        "alpha_deg": 0.0,
        "v_inf_m_s": 80.0,
        "oat_c": -25.0,
        "lwc_g_m3": 0.8,
        "mvd_um": 25.0,
        "time_total_s": 240.0,
        "n_steps": 1,
    },
    {
        "id": "naca0012_rime_4step",
        "description": "Pure Rime 4-step NACA 0012 at alpha=0 deg over 6 min.",
        "airfoil": "0012",
        "chord_m": 0.533,
        "alpha_deg": 0.0,
        "v_inf_m_s": 80.0,
        "oat_c": -25.0,
        "lwc_g_m3": 0.8,
        "mvd_um": 25.0,
        "time_total_s": 360.0,
        "n_steps": 4,
    },
    {
        "id": "naca0012_glaze_4step",
        "description": "Severe Glaze 4-step NACA 0012 stress test (runback, roughness transition, geometry cleanup).",
        "airfoil": "0012",
        "chord_m": 0.533,
        "alpha_deg": 0.0,
        "v_inf_m_s": 80.0,
        "oat_c": -4.0,
        "lwc_g_m3": 1.5,
        "mvd_um": 25.0,
        "time_total_s": 480.0,
        "n_steps": 4,
    },
    {
        "id": "naca2412_aoa_4step",
        "description": "Cambered NACA 2412 at +4 deg AoA, 4 steps (asymmetric stagnation & lower-surface impingement).",
        "airfoil": "2412",
        "chord_m": 0.533,
        "alpha_deg": 4.0,
        "v_inf_m_s": 80.0,
        "oat_c": -10.0,
        "lwc_g_m3": 1.0,
        "mvd_um": 25.0,
        "time_total_s": 300.0,
        "n_steps": 4,
    },
    {
        "id": "naca0012_mvd_small",
        "description": "Small droplet sensitivity check (MVD=15 um, single-step NACA 0012).",
        "airfoil": "0012",
        "chord_m": 0.533,
        "alpha_deg": 0.0,
        "v_inf_m_s": 80.0,
        "oat_c": -15.0,
        "lwc_g_m3": 1.0,
        "mvd_um": 15.0,
        "time_total_s": 240.0,
        "n_steps": 1,
    },
    {
        "id": "naca0012_no_icing",
        "description": "Aerodynamic heating regime (T_rec > 0 C, n=0, zero ice accretion).",
        "airfoil": "0012",
        "chord_m": 0.533,
        "alpha_deg": 0.0,
        "v_inf_m_s": 120.0,
        "oat_c": -1.0,
        "lwc_g_m3": 1.0,
        "mvd_um": 25.0,
        "time_total_s": 300.0,
        "n_steps": 1,
    },
]

PRESETS: list[dict[str, Any]] = [
    {
        "id": "rime_cold",
        "label": "Rime frío",
        "description": "Hielo seco y poroso en el borde de ataque (n ≈ 1, sin runback).",
        "validity": "inside",
        "validity_note": "M ≈ 0.25, flujo adherido, MVD dentro de Apéndice C.",
        "inputs": {
            "airfoil": "0012",
            "chord_m": 0.533,
            "altitude_m": 0.0,
            "alpha_deg": 0.0,
            "v_inf_m_s": 80.0,
            "oat_c": -25.0,
            "lwc_g_m3": 0.8,
            "mvd_um": 25.0,
            "time_total_s": 360.0,
            "n_steps": 4,
            "ks_m": 0.5e-3,
        },
    },
    {
        "id": "mixed_standard",
        "label": "Mixto",
        "description": "Transición intermedia entre Rime y Glaze con runback moderado.",
        "validity": "inside",
        "validity_note": "M ≈ 0.25, ángulo moderado, parámetros nominales de calibración.",
        "inputs": {
            "airfoil": "0012",
            "chord_m": 0.533,
            "altitude_m": 0.0,
            "alpha_deg": 0.0,
            "v_inf_m_s": 80.0,
            "oat_c": -10.0,
            "lwc_g_m3": 1.0,
            "mvd_um": 25.0,
            "time_total_s": 300.0,
            "n_steps": 4,
            "ks_m": 0.5e-3,
        },
    },
    {
        "id": "glaze_severe",
        "label": "Glaze severo",
        "description": "Alto LWC cerca de 0 °C con runback intenso y crecimiento de cuernos.",
        "validity": "limit",
        "validity_note": "En el límite: los cuernos grandes inducen separación real que el panelado inviscido no resuelve.",
        "inputs": {
            "airfoil": "0012",
            "chord_m": 0.533,
            "altitude_m": 0.0,
            "alpha_deg": 0.0,
            "v_inf_m_s": 80.0,
            "oat_c": -4.0,
            "lwc_g_m3": 1.5,
            "mvd_um": 25.0,
            "time_total_s": 480.0,
            "n_steps": 4,
            "ks_m": 0.5e-3,
        },
    },
    {
        "id": "no_icing",
        "label": "Sin congelación",
        "description": "Calentamiento aerodinámico suficiente para impedir congelación (T_rec > 0 °C).",
        "validity": "limit",
        "validity_note": "En el límite de compresibilidad (M ≈ 0.36 > 0.35); sirve para demostrar el corte térmico T_rec > 0 °C.",
        "inputs": {
            "airfoil": "0012",
            "chord_m": 0.533,
            "altitude_m": 0.0,
            "alpha_deg": 0.0,
            "v_inf_m_s": 120.0,
            "oat_c": -1.0,
            "lwc_g_m3": 1.0,
            "mvd_um": 25.0,
            "time_total_s": 300.0,
            "n_steps": 1,
            "ks_m": 0.5e-3,
        },
    },
    {
        "id": "cruise_aoa",
        "label": "Alta incidencia",
        "description": "Perfil con curvatura NACA 2412 a +4° con impacto desplazado al intradós.",
        "validity": "inside",
        "validity_note": "M ≈ 0.25, flujo potencial adherido válido a incidencia moderada (α = +4°).",
        "inputs": {
            "airfoil": "2412",
            "chord_m": 0.533,
            "altitude_m": 0.0,
            "alpha_deg": 4.0,
            "v_inf_m_s": 80.0,
            "oat_c": -10.0,
            "lwc_g_m3": 1.0,
            "mvd_um": 25.0,
            "time_total_s": 300.0,
            "n_steps": 4,
            "ks_m": 0.5e-3,
        },
    },
]


def round_sig(val: float, sig: int = SIG_DIGITS) -> float:
    """Round a finite float to `sig` significant digits (exact 0 stays 0.0)."""
    f = float(val)
    if f == 0.0:
        return 0.0
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value encountered during contract export: {val!r}")
    return float(f"{f:.{sig}g}")


def round_array(arr: np.ndarray, sig: int = SIG_DIGITS) -> list[float]:
    """Convert a 1D NumPy array to a list of floats rounded to `sig` significant digits."""
    return [round_sig(float(v), sig) for v in arr]


def run_case(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one golden case and return its JSON-serializable contract dict."""
    inputs = {
        "airfoil": spec["airfoil"],
        "chord_m": float(spec["chord_m"]),
        "altitude_m": float(DEFAULT_SOLVER_PARAMS["altitude_m"]),
        "alpha_deg": float(spec["alpha_deg"]),
        "v_inf_m_s": float(spec["v_inf_m_s"]),
        "oat_c": float(spec["oat_c"]),
        "lwc_g_m3": float(spec["lwc_g_m3"]),
        "mvd_um": float(spec["mvd_um"]),
        "time_total_s": float(spec["time_total_s"]),
        "n_steps": int(spec["n_steps"]),
        "ks_m": float(DEFAULT_SOLVER_PARAMS["ks_m"]),
        "n_panels": int(DEFAULT_SOLVER_PARAMS["n_panels"]),
        "n_display_rays": int(DEFAULT_SOLVER_PARAMS["n_display_rays"]),
        "n_beta_rays": int(DEFAULT_SOLVER_PARAMS["n_beta_rays"]),
        "bisect_steps": int(DEFAULT_SOLVER_PARAMS["bisect_steps"]),
        "smooth_passes": int(DEFAULT_SOLVER_PARAMS["smooth_passes"]),
        "smooth_weight": float(DEFAULT_SOLVER_PARAMS["smooth_weight"]),
        "transition_neighbors": int(DEFAULT_SOLVER_PARAMS["transition_neighbors"]),
        "le_cluster_factor": float(DEFAULT_SOLVER_PARAMS["le_cluster_factor"]),
        "te_cluster_factor": float(DEFAULT_SOLVER_PARAMS["te_cluster_factor"]),
        "max_neighbor_ratio": float(DEFAULT_SOLVER_PARAMS["max_neighbor_ratio"]),
        "rime_density_model": str(DEFAULT_SOLVER_PARAMS["rime_density_model"]),
    }

    foil = naca4(inputs["airfoil"], n_panels=inputs["n_panels"], chord=inputs["chord_m"])
    air = get_air_properties(altitude_m=inputs["altitude_m"], oat_c=inputs["oat_c"])

    ms = run_multistep_icing(
        foil=foil,
        air=air,
        alpha_deg=inputs["alpha_deg"],
        v_inf=inputs["v_inf_m_s"],
        mvd_um=inputs["mvd_um"],
        lwc_g_m3=inputs["lwc_g_m3"],
        time_total_s=inputs["time_total_s"],
        n_steps=inputs["n_steps"],
        ks_m=inputs["ks_m"],
        smooth_passes=inputs["smooth_passes"],
        smooth_weight=inputs["smooth_weight"],
        transition_neighbors=inputs["transition_neighbors"],
        n_panels=inputs["n_panels"],
        le_cluster_factor=inputs["le_cluster_factor"],
        te_cluster_factor=inputs["te_cluster_factor"],
        max_neighbor_ratio=inputs["max_neighbor_ratio"],
        n_display_rays=inputs["n_display_rays"],
        n_beta_rays=inputs["n_beta_rays"],
        bisect_steps=inputs["bisect_steps"],
        rime_density_model=inputs["rime_density_model"],
    )

    flow = ms.final_flow
    drops = ms.final_droplets
    mess = ms.final_messinger
    clip_count = int(sum(step.cleanup.n_loops_clipped for step in ms.steps))
    mach = inputs["v_inf_m_s"] / air.a_sound

    summary = {
        "cl": round_sig(flow.cl),
        "cp_min": round_sig(float(np.min(flow.cp))),
        "s_stag": round_sig(flow.s_stag),
        "s_lower": round_sig(drops.s_lower),
        "s_upper": round_sig(drops.s_upper),
        "beta_max": round_sig(float(np.max(drops.beta))),
        "n_stag": round_sig(mess.n_stag),
        "regime": mess.regime,
        "max_thickness_mm": round_sig(float(np.max(mess.thickness_m)) * 1000.0),
        "total_frozen_mass_kg_m": round_sig(ms.total_frozen_mass_kg_m),
        "p_ips_total_kw_m": round_sig(mess.p_ips_total_kw_m),
        "max_cond_number": round_sig(ms.max_cond_number),
        "clip_count": clip_count,
        "t_rec_lam_c": round_sig(mess.t_rec_lam_c),
        "mach": round_sig(mach),
    }

    distributions = {
        "s": round_array(mess.s_rel),
        "x": round_array(mess.x),
        "y": round_array(mess.y),
        "ue": round_array(flow.ue),
        "cp": round_array(flow.cp),
        "beta": round_array(drops.beta),
        "hc": round_array(mess.h_c),
        "n_freeze": round_array(mess.n_freeze),
        "thickness_mm": round_array(mess.thickness_m * 1000.0),
        "q_ips_kw_m2": round_array(mess.q_ips_kw_m2),
    }

    entry: dict[str, Any] = {
        "id": spec["id"],
        "description": spec["description"],
        "inputs": inputs,
        "summary": summary,
        "distributions": distributions,
    }

    if inputs["n_steps"] > 1:
        entry["multistep_layers"] = {
            "contours": [
                {
                    "step": k,
                    "x": round_array(cx),
                    "y": round_array(cy),
                }
                for k, (cx, cy) in enumerate(ms.contours)
            ],
            "impingement_limits": [
                [round_sig(lo), round_sig(hi)] for lo, hi in ms.impingement_limits_history
            ],
            "cond_numbers": [round_sig(c_val) for c_val in ms.cond_numbers],
        }

    return entry


def build_contract() -> dict[str, Any]:
    """Build the complete validation contract payload."""
    cases = [run_case(spec) for spec in GOLDEN_CASES]
    return {
        "schema_version": "1.1.0",
        "source_repo": "ice-simulator",
        "significant_digits": SIG_DIGITS,
        "defaults": DEFAULT_SOLVER_PARAMS,
        "presets": PRESETS,
        "cases": cases,
    }


def main() -> None:
    payload = build_contract()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    OUTPUT_PATH.write_text(text + "\n", encoding="utf-8")
    size_kb = OUTPUT_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUTPUT_PATH} ({size_kb:.1f} KiB, {len(payload['cases'])} cases, {len(payload['presets'])} presets)")
    for case in payload["cases"]:
        s = case["summary"]
        print(
            f"  - {case['id']}: regime={s['regime']}, n_stag={s['n_stag']}, "
            f"max_t={s['max_thickness_mm']} mm, mass={s['total_frozen_mass_kg_m']} kg/m, "
            f"cond={s['max_cond_number']}, clips={s['clip_count']}"
        )


if __name__ == "__main__":
    main()
