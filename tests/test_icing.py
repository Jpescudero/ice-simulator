"""Tests unitarios físicos del simulador 2D de engelamiento (single-step).

Caso base de referencia:
  NACA 0012, c = 0.533 m, V = 80 m/s, LWC = 1.0 g/m³, MVD = 25 µm.
"""

from __future__ import annotations

import numpy as np
import pytest

from icing import (
    compute_droplet_impingement,
    get_air_properties,
    langmuir_blodgett_beta0,
    load_selig_dat,
    naca4,
    parse_selig_text,
    solve_messinger,
    solve_potential_flow,
)

CHORD = 0.533
V_INF = 80.0
LWC = 1.0
MVD = 25.0
EXPOSURE_S = 360.0  # 6 minutos
KS_ROUGH = 0.5e-3   # 0.5 mm


def _run_case(
    alpha_deg: float = 0.0,
    oat_c: float = -5.0,
    mvd_um: float = MVD,
    lwc_g_m3: float = LWC,
    ks_m: float = KS_ROUGH,
    exposure_s: float = EXPOSURE_S,
    altitude_m: float = 0.0,
    n_panels: int = 100,
):
    foil = naca4("0012", n_panels=n_panels, chord=CHORD)
    air = get_air_properties(altitude_m=altitude_m, oat_c=oat_c)
    flow = solve_potential_flow(foil, alpha_deg=alpha_deg, v_inf=V_INF)
    drops = compute_droplet_impingement(flow, air, mvd_um=mvd_um, lwc_g_m3=lwc_g_m3)
    mess = solve_messinger(flow, drops, air, exposure_s=exposure_s, ks_m=ks_m)
    return foil, air, flow, drops, mess


def test_1_symmetry_naca0012_alpha0():
    """Simetría exacta a alpha = 0°: s_upper ≈ -s_lower, beta y espesor simétricos, Cp ≈ 1.0 en remanso."""
    foil, _, flow, drops, mess = _run_case(alpha_deg=0.0, oat_c=-5.0)

    # Estancamiento exactamente en el borde de ataque (0, 0)
    assert abs(flow.x_stag) < 1e-4 * CHORD
    assert abs(flow.y_stag) < 1e-4 * CHORD
    assert abs(flow.cl) < 1e-10

    # Cp en estancamiento evaluado con el campo de velocidad potencial y en paneles adyacentes
    u_ahead, v_ahead = flow.get_velocity(-1e-3 * CHORD, 0.0)
    cp_ahead = 1.0 - (u_ahead**2 + v_ahead**2) / (V_INF**2)
    i_le_panels = np.argsort(np.abs(foil.s_mid - flow.s_stag))[:2]
    cp_panel_le = float(np.max(flow.cp[i_le_panels]))
    assert cp_ahead > 0.90
    assert cp_panel_le > 0.85

    # Simetría de límites de impacto
    assert abs(drops.s_upper + drops.s_lower) < 5e-4 * CHORD
    assert drops.s_upper > 0.0 and drops.s_lower < 0.0

    # Simetría de beta(s) y espesor de hielo panel a panel (panel i vs panel M-1-i)
    beta_diff = float(np.max(np.abs(drops.beta - drops.beta[::-1])))
    thick_diff = float(np.max(np.abs(mess.thickness_m - mess.thickness_m[::-1])))
    hc_diff = float(np.max(np.abs(mess.h_c - mess.h_c[::-1])))
    assert beta_diff < 1e-3, f"Asimetría en beta: {beta_diff}"
    assert thick_diff < 5e-6, f"Asimetría en espesor: {thick_diff} m"
    assert hc_diff < 1e-2, f"Asimetría en h_c: {hc_diff} W/(m²·K)"

    # Conservación exacta de masa de agua integrada: sum(beta * ds) == y0_upper - y0_lower
    captured_width = float(np.sum(drops.beta * foil.ds))
    assert captured_width == pytest.approx(drops.y0_upper - drops.y0_lower, rel=1e-6)


def test_2_collection_coherence_and_mvd_scaling():
    """beta(0) coherente con Langmuir–Blodgett y límites de impacto más anchos al subir MVD de 15 a 40 µm."""
    foil, air, flow, drops_25, _ = _run_case(alpha_deg=0.0, oat_c=-5.0, mvd_um=25.0)
    drops_15 = compute_droplet_impingement(flow, air, mvd_um=15.0, lwc_g_m3=LWC)
    drops_40 = compute_droplet_impingement(flow, air, mvd_um=40.0, lwc_g_m3=LWC)

    beta0_lb = langmuir_blodgett_beta0(25.0, V_INF, foil.r_le, air)
    assert drops_25.beta0_lb == pytest.approx(beta0_lb, rel=1e-12)
    # En un NACA 0012 real, beta(0) queda en el mismo orden de magnitud que el cilindro equivalente
    assert 0.35 < drops_25.beta_stag < 0.98
    assert 0.50 * beta0_lb <= drops_25.beta_stag <= 1.35 * beta0_lb

    # Al aumentar la inercia (MVD 15 -> 25 -> 40 µm), aumentan beta_0 y los límites de impacto
    assert drops_15.beta_stag < drops_25.beta_stag < drops_40.beta_stag
    assert drops_15.s_upper < drops_25.s_upper < drops_40.s_upper
    assert drops_15.s_lower > drops_25.s_lower > drops_40.s_lower


def test_3_rime_regime_minus25c():
    """Régimen Rime a OAT = -25 °C: n ≈ 1.0 en estancamiento y prácticamente sin runback."""
    _, _, _, _, mess = _run_case(alpha_deg=0.0, oat_c=-25.0)

    assert mess.regime == "Rime"
    assert mess.n_stag > 0.98

    # Runback despreciable respecto al caudal total impactado
    total_imp = float(np.sum(mess.m_imp * mess.ds))
    total_rb = float(np.sum(mess.m_runback * mess.ds))
    assert total_imp > 0.0
    assert total_rb / total_imp < 0.02

    # Espesor máximo localizado en el entorno del remanso (sin cuernos laterales)
    i_max = int(np.argmax(mess.thickness_m))
    assert abs(mess.s_over_c[i_max]) < 0.02


def test_4_glaze_regime_minus5c():
    """Régimen Glaze a OAT = -5 °C: 0 < n < 0.6 en remanso, runback real y salto de h_c por rugosidad."""
    _, _, _, _, mess = _run_case(alpha_deg=0.0, oat_c=-5.0, ks_m=0.5e-3)

    assert mess.regime == "Glaze"
    assert 0.0 < mess.n_stag < 0.6

    # Existencia real de runback hacia paneles posteriores
    assert float(np.max(mess.m_runback)) > 0.01

    # Salto claro de convección por rugosidad frente al caso liso (k_s = 0)
    assert np.any(mess.turb_mask)
    assert float(np.max(mess.h_c)) > 1.5 * float(np.max(mess.h_c_smooth))
    assert mess.s_tr_upper is not None and mess.s_tr_lower is not None

    # Pico de espesor desplazado hacia los laterales al activarse h_c turbulento rugoso
    i_max = int(np.argmax(mess.thickness_m))
    assert abs(mess.s_rel[i_max]) > abs(mess.s_rel[int(np.argmin(np.abs(mess.s_rel)))]) + 1e-4

    # Conservación exacta de masa líquida/congelada en todo el perfil
    total_imp = float(np.sum(mess.m_imp * mess.ds))
    total_frozen = float(np.sum(mess.n_freeze * mess.m_in * mess.ds))
    te_leak = float(mess.m_runback[0] * mess.ds[0] + mess.m_runback[-1] * mess.ds[-1])
    assert total_frozen + te_leak == pytest.approx(total_imp, rel=1e-9)

    # Potencia antihielo positiva y en orden de magnitud realista [kW/m] para c = 0.533 m
    assert 0.5 < mess.p_ips_total_kw_m < 80.0


def test_5_angle_of_attack_plus6deg():
    """A alpha = +6° el remanso y el límite de impacto inferior se desplazan hacia el intradós."""
    _, _, flow0, drops0, _ = _run_case(alpha_deg=0.0, oat_c=-5.0)
    _, _, flow6, drops6, mess6 = _run_case(alpha_deg=6.0, oat_c=-5.0)

    # Sustentación inviscida positiva razonable (~2*pi*sin(6°) con corrección de espesor)
    assert 0.62 < flow6.cl < 0.85

    # El punto de estancamiento baja al intradós (y < 0, s_stag < s_stag_0)
    assert flow6.y_stag < flow0.y_stag - 0.005 * CHORD
    assert flow6.s_stag < flow0.s_stag - 0.005 * CHORD

    # El límite inferior se desplaza claramente hacia atrás en el intradós (x_lower aumenta, s_lower más negativo)
    assert drops6.x_lower > drops0.x_lower + 0.05 * CHORD
    assert drops6.s_lower < drops0.s_lower - 0.05 * CHORD
    # La zona impactada en extradós queda más próxima al borde de ataque que en intradós
    assert abs(drops6.s_upper) < abs(drops6.s_lower)
    assert np.all(np.isfinite(mess6.x_ice)) and np.all(np.isfinite(mess6.y_ice))


def test_selig_parser_roundtrip(tmp_path):
    """El cargador Selig admite formato estándar CCW (TE superior -> LE -> TE inferior)."""
    foil = naca4("2412", n_panels=80, chord=1.0)
    # Invertir para simular archivo Selig clásico (CCW)
    lines = ["NACA 2412"]
    for xi, yi in zip(foil.x[::-1], foil.y[::-1]):
        lines.append(f"{xi:.6f} {yi:.6f}")
    dat_path = tmp_path / "naca2412.dat"
    dat_path.write_text("\n".join(lines), encoding="utf-8")

    loaded = load_selig_dat(dat_path, chord=CHORD)
    assert loaded.name == "NACA 2412"
    assert loaded.chord == pytest.approx(CHORD)
    assert loaded.n_panels == foil.n_panels
    assert loaded.r_le > 0.002

    parsed_txt = parse_selig_text("\n".join(lines), chord=CHORD)
    assert parsed_txt.n_nodes == loaded.n_nodes


def test_drag_ratio_newton_cap():
    """El factor C_D * Re_d / 24 usa Schiller-Naumann hasta Re_d = 1000 y Newton (C_D = 0.44) por encima."""
    from icing.droplets import _stokes_drag_ratio

    assert _stokes_drag_ratio(0.0) == pytest.approx(1.0)
    assert _stokes_drag_ratio(1000.0) == pytest.approx(1.0 + 0.15 * (1000.0 ** 0.687))
    assert _stokes_drag_ratio(1500.0) == pytest.approx(0.44 * 1500.0 / 24.0)

    re_vec = np.array([0.0, 100.0, 1000.0, 2000.0])
    out = _stokes_drag_ratio(re_vec)
    expected = np.array([
        1.0,
        1.0 + 0.15 * (100.0 ** 0.687),
        1.0 + 0.15 * (1000.0 ** 0.687),
        0.44 * 2000.0 / 24.0,
    ])
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_macklin_rime_density_model():
    """Macklin (1962) produce rime poroso a baja velocidad/frío extremo y compacto cerca de 0 °C o alta velocidad."""
    from icing import macklin_rime_density
    from icing.atmosphere import RHO_ICE_GLAZE, RHO_ICE_RIME, RHO_ICE_RIME_MIN

    # Baja velocidad, gota pequeña, muy frío => rime esponjoso (< 500 kg/m³)
    rho_fluffy = macklin_rime_density(mvd_um=12.0, v_inf=35.0, t_surface_c=-30.0)
    assert RHO_ICE_RIME_MIN <= rho_fluffy < RHO_ICE_RIME

    # Condición Shin & Bond g_m15F (MVD=20 µm, V=67.056 m/s, T=-28.35 °C) => ~878 kg/m³
    rho_sb = macklin_rime_density(mvd_um=20.0, v_inf=67.056, t_surface_c=-28.35)
    assert 850.0 < rho_sb < 900.0

    # Alta velocidad o cerca de 0 °C => saturado en hielo compacto (917 kg/m³)
    assert macklin_rime_density(mvd_um=25.0, v_inf=80.0, t_surface_c=-25.0) == pytest.approx(RHO_ICE_GLAZE)
    assert macklin_rime_density(mvd_um=20.0, v_inf=40.0, t_surface_c=0.0) == pytest.approx(RHO_ICE_GLAZE)

    # Modo 'macklin' es el valor por defecto y 'fixed' conserva exactamente RHO_ICE_RIME = 500 kg/m³
    _, _, _, _, mess_mack = _run_case(alpha_deg=0.0, oat_c=-25.0)
    foil = naca4("0012", n_panels=100, chord=CHORD)
    air = get_air_properties(altitude_m=0.0, oat_c=-25.0)
    flow = solve_potential_flow(foil, alpha_deg=0.0, v_inf=V_INF)
    drops = compute_droplet_impingement(flow, air, mvd_um=MVD, lwc_g_m3=LWC)
    mess_fix = solve_messinger(flow, drops, air, exposure_s=EXPOSURE_S, ks_m=KS_ROUGH, rime_density_model="fixed")

    assert mess_mack.rime_density_model == "macklin"
    assert mess_fix.rime_density_model == "fixed"
    assert float(np.max(mess_mack.rho_ice)) > float(np.max(mess_fix.rho_ice))
    assert float(np.max(mess_mack.thickness_m)) < float(np.max(mess_fix.thickness_m))

    with pytest.raises(ValueError, match="rime_density_model"):
        solve_messinger(flow, drops, air, rime_density_model="invalid")
