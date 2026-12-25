"""Verification tests for web_contract/validation_cases.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from icing import get_air_properties, naca4, run_multistep_icing

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "web_contract" / "validation_cases.json"

EXPECTED_CASE_IDS = {
    "naca0012_rime_1step",
    "naca0012_rime_4step",
    "naca0012_glaze_4step",
    "naca2412_aoa_4step",
    "naca0012_mvd_small",
    "naca0012_no_icing",
}

EXPECTED_SUMMARY_KEYS = {
    "cl",
    "cp_min",
    "s_stag",
    "s_lower",
    "s_upper",
    "beta_max",
    "n_stag",
    "regime",
    "max_thickness_mm",
    "total_frozen_mass_kg_m",
    "p_ips_total_kw_m",
    "max_cond_number",
    "clip_count",
}

EXPECTED_DIST_KEYS = {
    "s",
    "x",
    "y",
    "ue",
    "cp",
    "beta",
    "hc",
    "n_freeze",
    "thickness_mm",
    "q_ips_kw_m2",
}


def _load_contract() -> dict:
    assert CONTRACT_PATH.is_file(), f"Missing contract file: {CONTRACT_PATH}"
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_web_contract_schema_and_presets():
    data = _load_contract()
    assert data["schema_version"] == "1.1.0"
    assert len(data["cases"]) == 6
    assert {c["id"] for c in data["cases"]} == EXPECTED_CASE_IDS

    assert 4 <= len(data["presets"]) <= 5
    for preset in data["presets"]:
        assert preset["validity"] in {"inside", "limit"}
        assert "label" in preset and "inputs" in preset

    for case in data["cases"]:
        assert EXPECTED_SUMMARY_KEYS.issubset(case["summary"].keys())
        assert set(case["distributions"].keys()) == EXPECTED_DIST_KEYS
        n_panels = case["inputs"]["n_panels"]
        for key, arr in case["distributions"].items():
            assert len(arr) == n_panels, f"{case['id']}: {key} length mismatch"
            assert np.all(np.isfinite(arr)), f"{case['id']}: non-finite value in {key}"

        if case["inputs"]["n_steps"] > 1:
            layers = case["multistep_layers"]
            n_steps = case["inputs"]["n_steps"]
            assert len(layers["contours"]) == n_steps + 1
            assert len(layers["impingement_limits"]) == n_steps
            assert len(layers["cond_numbers"]) == n_steps
        else:
            assert "multistep_layers" not in case


@pytest.mark.parametrize(
    "case_id",
    ["naca0012_rime_1step", "naca2412_aoa_4step", "naca0012_no_icing"],
)
def test_web_contract_matches_fresh_engine_run(case_id: str):
    data = _load_contract()
    case = next(c for c in data["cases"] if c["id"] == case_id)
    inp = case["inputs"]
    summary = case["summary"]
    dist = case["distributions"]

    foil = naca4(inp["airfoil"], n_panels=inp["n_panels"], chord=inp["chord_m"])
    air = get_air_properties(altitude_m=inp["altitude_m"], oat_c=inp["oat_c"])

    ms = run_multistep_icing(
        foil=foil,
        air=air,
        alpha_deg=inp["alpha_deg"],
        v_inf=inp["v_inf_m_s"],
        mvd_um=inp["mvd_um"],
        lwc_g_m3=inp["lwc_g_m3"],
        time_total_s=inp["time_total_s"],
        n_steps=inp["n_steps"],
        ks_m=inp["ks_m"],
        smooth_passes=inp["smooth_passes"],
        smooth_weight=inp["smooth_weight"],
        transition_neighbors=inp["transition_neighbors"],
        n_panels=inp["n_panels"],
        le_cluster_factor=inp["le_cluster_factor"],
        te_cluster_factor=inp["te_cluster_factor"],
        max_neighbor_ratio=inp["max_neighbor_ratio"],
        n_display_rays=inp["n_display_rays"],
        n_beta_rays=inp["n_beta_rays"],
        bisect_steps=inp["bisect_steps"],
        rime_density_model=inp["rime_density_model"],
    )

    flow = ms.final_flow
    drops = ms.final_droplets
    mess = ms.final_messinger
    clip_count = sum(step.cleanup.n_loops_clipped for step in ms.steps)

    # 6 significant digits rounding => max relative error <= ~1e-5
    assert summary["regime"] == mess.regime
    assert summary["clip_count"] == clip_count
    assert summary["cl"] == pytest.approx(flow.cl, rel=1e-5, abs=1e-6)
    assert summary["cp_min"] == pytest.approx(float(np.min(flow.cp)), rel=1e-5, abs=1e-6)
    assert summary["s_stag"] == pytest.approx(flow.s_stag, rel=1e-5, abs=1e-6)
    assert summary["s_lower"] == pytest.approx(drops.s_lower, rel=1e-5, abs=1e-6)
    assert summary["s_upper"] == pytest.approx(drops.s_upper, rel=1e-5, abs=1e-6)
    assert summary["beta_max"] == pytest.approx(float(np.max(drops.beta)), rel=1e-5, abs=1e-6)
    assert summary["n_stag"] == pytest.approx(mess.n_stag, rel=1e-5, abs=1e-6)
    assert summary["max_thickness_mm"] == pytest.approx(float(np.max(mess.thickness_m)) * 1000.0, rel=1e-5, abs=1e-6)
    assert summary["total_frozen_mass_kg_m"] == pytest.approx(ms.total_frozen_mass_kg_m, rel=1e-5, abs=1e-6)
    assert summary["p_ips_total_kw_m"] == pytest.approx(mess.p_ips_total_kw_m, rel=1e-5, abs=1e-6)
    assert summary["max_cond_number"] == pytest.approx(ms.max_cond_number, rel=1e-5, abs=1e-6)

    np.testing.assert_allclose(dist["s"], mess.s_rel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["ue"], flow.ue, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["cp"], flow.cp, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["beta"], drops.beta, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["hc"], mess.h_c, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["n_freeze"], mess.n_freeze, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["thickness_mm"], mess.thickness_m * 1000.0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dist["q_ips_kw_m2"], mess.q_ips_kw_m2, rtol=1e-5, atol=1e-6)

    if inp["n_steps"] > 1:
        layers = case["multistep_layers"]
        for k, (cx, cy) in enumerate(ms.contours):
            np.testing.assert_allclose(layers["contours"][k]["x"], cx, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(layers["contours"][k]["y"], cy, rtol=1e-5, atol=1e-6)
