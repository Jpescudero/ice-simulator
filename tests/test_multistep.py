"""Tests de estrés, simetría y robustez geométrica del motor multi-paso v2."""

from __future__ import annotations

import numpy as np
import pytest

from icing import (
    cleanup_ice_contour,
    compute_droplet_impingement,
    get_air_properties,
    naca4,
    run_multistep_icing,
    solve_messinger,
    solve_potential_flow,
    validate_contour,
)

CHORD = 0.533
V_INF = 80.0
MVD = 25.0
KS_ROUGH = 0.5e-3


def test_1_synthetic_loop_clipping():
    """Recorta un lazo/pajarita forzado en un valle cóncavo y devuelve un contorno válido con 0 cruces."""
    foil = naca4("0012", n_panels=100, chord=CHORD)
    x_bad = foil.x.copy()
    y_bad = foil.y.copy()

    # Forzar un lazo («pajarita») en la zona cóncava del borde de ataque (índices simétricos alrededor de i_le=50)
    i_le = 50
    x_bad[i_le - 2 : i_le + 3] = np.array([-0.015, -0.028, -0.008, -0.028, -0.015]) * CHORD
    # Invertir el signo de y en los vértices interiores para generar un cruce neto en (x, 0)
    y_bad[i_le - 2 : i_le + 3] = np.array([+0.014, +0.020, 0.000, -0.020, -0.014]) * CHORD

    val_before = validate_contour(x_bad, y_bad)
    assert not val_before.is_valid
    assert val_before.n_self_intersections >= 1

    res = cleanup_ice_contour(x_bad, y_bad, de_panel=np.zeros(foil.n_panels), n_panels=foil.n_panels)
    assert res.n_loops_clipped >= 1
    assert res.validation.n_self_intersections == 0
    assert res.validation.is_valid, f"Contorno inválido tras cleanup: {res.validation.issues}"
    assert res.validation.orientation == "cw"
    assert res.validation.n_degenerate_segments == 0
    # Comprobar simetría del recorte y razón de longitudes controlada entre vecinos
    np.testing.assert_allclose(res.x, res.x[::-1], atol=1e-10 * CHORD)
    np.testing.assert_allclose(res.y, -res.y[::-1], atol=1e-10 * CHORD)
    assert res.validation.max_neighbor_ratio < 1.8

    # Segundo caso sintético: doble bucle anidado para verificar convergencia iterativa
    x_dbl = foil.x.copy()
    y_dbl = foil.y.copy()
    x_dbl[i_le - 3 : i_le + 4] = np.array([-0.010, -0.020, -0.032, -0.005, -0.032, -0.020, -0.010]) * CHORD
    y_dbl[i_le - 3 : i_le + 4] = np.array([+0.010, +0.022, +0.012, 0.000, -0.012, -0.022, -0.010]) * CHORD
    assert validate_contour(x_dbl, y_dbl).n_self_intersections >= 1
    res_dbl = cleanup_ice_contour(x_dbl, y_dbl, de_panel=np.zeros(foil.n_panels), n_panels=foil.n_panels)
    assert res_dbl.n_loops_clipped >= 1
    assert res_dbl.validation.is_valid, f"Doble bucle inválido tras cleanup: {res_dbl.validation.issues}"
    assert res_dbl.validation.n_self_intersections == 0


def test_2_backward_compatibility_n_steps_1():
    """n_steps=1 reproduce exactamente los resultados del solver single-step actual."""
    foil = naca4("0012", n_panels=100, chord=CHORD)
    air = get_air_properties(altitude_m=0.0, oat_c=-5.0)
    exposure_s = 360.0

    # Flujo single-step de referencia
    flow_ref = solve_potential_flow(foil, alpha_deg=0.0, v_inf=V_INF)
    drops_ref = compute_droplet_impingement(flow_ref, air, mvd_um=MVD, lwc_g_m3=1.0)
    mess_ref = solve_messinger(flow_ref, drops_ref, air, exposure_s=exposure_s, ks_m=KS_ROUGH)

    # Motor multi-paso con n_steps = 1
    ms = run_multistep_icing(
        foil,
        air,
        alpha_deg=0.0,
        v_inf=V_INF,
        mvd_um=MVD,
        lwc_g_m3=1.0,
        time_total_s=exposure_s,
        n_steps=1,
        ks_m=KS_ROUGH,
    )

    assert len(ms.contours) == 2
    assert len(ms.steps) == 1
    assert ms.dt_s == pytest.approx(exposure_s, rel=1e-12)
    assert all(v.is_valid for v in ms.validations)

    flow_ms = ms.final_flow
    drops_ms = ms.final_droplets
    mess_ms = ms.final_messinger

    np.testing.assert_allclose(flow_ms.ue, flow_ref.ue, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(flow_ms.cp, flow_ref.cp, rtol=1e-12, atol=1e-12)
    assert flow_ms.cl == pytest.approx(flow_ref.cl, abs=1e-12)

    np.testing.assert_allclose(drops_ms.beta, drops_ref.beta, rtol=1e-12, atol=1e-12)
    assert drops_ms.s_upper == pytest.approx(drops_ref.s_upper, rel=1e-12, abs=1e-12)
    assert drops_ms.s_lower == pytest.approx(drops_ref.s_lower, rel=1e-12, abs=1e-12)

    np.testing.assert_allclose(mess_ms.n_freeze, mess_ref.n_freeze, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mess_ms.thickness_m, mess_ref.thickness_m, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mess_ms.q_ips_kw_m2, mess_ref.q_ips_kw_m2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mess_ms.x_ice, mess_ref.x_ice, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mess_ms.y_ice, mess_ref.y_ice, rtol=1e-12, atol=1e-12)
    assert mess_ms.p_ips_total_kw_m == pytest.approx(mess_ref.p_ips_total_kw_m, rel=1e-12)
    assert mess_ms.regime == mess_ref.regime

    # Verificar que la masa congelada coincide exactamente con la integral del single-step
    mass_ref = float(np.sum(mess_ref.n_freeze * mess_ref.m_in * mess_ref.ds) * exposure_s)
    assert ms.total_frozen_mass_kg_m == pytest.approx(mass_ref, rel=1e-12)

    # Perfilado de tiempos poblado y positivo
    tt = ms.total_timing
    assert tt.t_laplace > 0.0 and tt.t_droplets > 0.0 and tt.t_messinger > 0.0 and tt.t_cleanup > 0.0


def test_3_multistep_symmetry():
    """NACA 0012 (c=0.533 m, alpha=0°, V=80 m/s, n_steps=4) conserva simetría en las 4 capas."""
    foil = naca4("0012", n_panels=100, chord=CHORD)
    air = get_air_properties(altitude_m=0.0, oat_c=-5.0)

    ms = run_multistep_icing(
        foil,
        air,
        alpha_deg=0.0,
        v_inf=V_INF,
        mvd_um=MVD,
        lwc_g_m3=1.0,
        time_total_s=360.0,
        n_steps=4,
        ks_m=KS_ROUGH,
    )

    assert len(ms.contours) == 5
    for k in range(1, 5):
        xk, yk = ms.contours[k]
        step = ms.steps[k - 1]
        assert ms.validations[k].is_valid, f"Capa {k} inválida: {ms.validations[k].issues}"

        # Simetría geométrica de nodos (nodo i vs N-1-i)
        x_asym = float(np.max(np.abs(xk - xk[::-1])))
        y_asym = float(np.max(np.abs(yk + yk[::-1])))
        assert x_asym < 5e-4 * CHORD, f"Capa {k} asimetría en x: {x_asym:.3e} m"
        assert y_asym < 5e-4 * CHORD, f"Capa {k} asimetría en y: {y_asym:.3e} m"

        # Simetría aerodinámica y de impacto
        assert abs(step.flow.cl) < 1e-4, f"Capa {k} CL no nulo: {step.flow.cl:.3e}"
        s_lo, s_hi = step.impingement_limits
        assert abs(s_hi + s_lo) < 1e-3 * CHORD, f"Capa {k} límites asimétricos: [{s_lo:.5f}, {s_hi:.5f}]"

        beta_asym = float(np.max(np.abs(step.droplets.beta - step.droplets.beta[::-1])))
        assert beta_asym < 5e-3, f"Capa {k} asimetría en beta: {beta_asym:.3e}"


def test_4_rime_multistep():
    """Rime (-22 °C, LWC=1.0, MVD=25 µm, 6 min, 4 pasos): crece hacia la corriente, sin cruces y masa coherente."""
    foil = naca4("0012", n_panels=100, chord=CHORD)
    air = get_air_properties(altitude_m=0.0, oat_c=-22.0)

    ms1 = run_multistep_icing(
        foil, air, alpha_deg=0.0, v_inf=V_INF, mvd_um=MVD, lwc_g_m3=1.0,
        time_total_s=360.0, n_steps=1, ks_m=KS_ROUGH,
    )
    ms4 = run_multistep_icing(
        foil, air, alpha_deg=0.0, v_inf=V_INF, mvd_um=MVD, lwc_g_m3=1.0,
        time_total_s=360.0, n_steps=4, ks_m=KS_ROUGH,
    )

    assert len(ms4.contours) == 5
    nose_x = [float(np.min(xc)) for xc, _ in ms4.contours]
    for k in range(1, 5):
        assert ms4.validations[k].is_valid, f"Rime capa {k} inválida: {ms4.validations[k].issues}"
        assert ms4.validations[k].n_self_intersections == 0
        # Crecimiento continuo hacia aguas arriba (x del borde de ataque cada vez más negativo)
        assert nose_x[k] < nose_x[k - 1] - 1e-4, f"Rime capa {k} no avanzó hacia la corriente: {nose_x}"
        step_m = ms4.steps[k - 1].messinger
        # A -22 °C y 80 m/s (T_rec ≈ -19.3 °C), n_stag queda en el umbral Rime/Mixto (~0.85–0.89) ya desde v1
        assert step_m.regime in {"Rime", "Mixto"}
        assert step_m.n_stag > 0.80, f"Fracción de congelación inesperadamente baja en capa {k}: {step_m.n_stag:.3f}"
        # Espesor máximo centrado en el borde de ataque (crecimiento frontal, sin cuernos marcados)
        i_max = int(np.argmax(step_m.thickness_m))
        assert abs(step_m.s_rel[i_max]) < 0.03 * CHORD

    # Masa total congelada coherente con el caso de 1 paso
    rel_mass_diff = abs(ms4.total_frozen_mass_kg_m - ms1.total_frozen_mass_kg_m) / ms1.total_frozen_mass_kg_m
    print(
        f"\n[Rime 6 min] m1={ms1.total_frozen_mass_kg_m:.5f} kg/m, m4={ms4.total_frozen_mass_kg_m:.5f} kg/m "
        f"(diff={rel_mass_diff*100:.2f}%), n_stag={[round(s.messinger.n_stag, 3) for s in ms4.steps]}, "
        f"conds={[round(c, 1) for c in ms4.cond_numbers]}"
    )
    assert rel_mass_diff < 0.25


@pytest.mark.parametrize("minutes", [8, 10])
def test_5_severe_glaze_stress(minutes: int):
    """Prueba de fuego en Glaze severo (-4 °C, LWC=1.5, MVD=25 µm, 8 y 10 min, 4 pasos)."""
    foil = naca4("0012", n_panels=100, chord=CHORD)
    air = get_air_properties(altitude_m=0.0, oat_c=-4.0)

    ms = run_multistep_icing(
        foil,
        air,
        alpha_deg=0.0,
        v_inf=V_INF,
        mvd_um=MVD,
        lwc_g_m3=1.5,
        time_total_s=minutes * 60.0,
        n_steps=4,
        ks_m=KS_ROUGH,
    )

    assert len(ms.steps) == 4
    assert len(ms.contours) == 5

    cond_0 = ms.cond_numbers[0]
    for k, step in enumerate(ms.steps, start=1):
        val = ms.validations[k]
        assert val.is_valid, f"Glaze {minutes} min capa {k} inválida: {val.issues}"
        assert val.n_self_intersections == 0
        assert val.max_neighbor_ratio < 1.5, f"Glaze {minutes} min capa {k}: ratio vecinos alto ({val.max_neighbor_ratio:.2f})"

        assert np.isfinite(step.cond_number)
        assert step.cond_number < 2.0e3, f"Glaze {minutes} min paso {k}: cond(A) demasiado alto ({step.cond_number:.1f})"
        assert step.cond_number < 20.0 * cond_0, (
            f"Glaze {minutes} min paso {k}: cond(A) creció demasiado ({step.cond_number:.1f} vs {cond_0:.1f})"
        )

        # Sin valores absurdos en Ue ni Cp
        ue_ratio_max = float(np.max(step.flow.ue_mag) / V_INF)
        cp_min = float(np.min(step.flow.cp))
        cp_max = float(np.max(step.flow.cp))
        assert np.all(np.isfinite(step.flow.ue)) and np.all(np.isfinite(step.flow.cp))
        assert ue_ratio_max < 6.0, f"Glaze {minutes} min paso {k}: pico Ue/V_inf={ue_ratio_max:.2f}"
        assert cp_min > -35.0 and cp_max <= 1.05, (
            f"Glaze {minutes} min paso {k}: Cp fuera de rango [{cp_min:.2f}, {cp_max:.2f}]"
        )

    tt = ms.total_timing
    pct_drop = 100.0 * tt.t_droplets / max(tt.t_total, 1e-12)
    clips = [st.cleanup.n_loops_clipped for st in ms.steps]
    print(
        f"\n[Glaze {minutes} min] max_cond={ms.max_cond_number:.1f} "
        f"(conds={[round(c, 1) for c in ms.cond_numbers]}), clips={clips}, "
        f"max_ratio={max(v.max_neighbor_ratio for v in ms.validations[1:]):.2f}, "
        f"out_ds=[{ms.validations[-1].min_segment_length*1e3:.2f}, {ms.validations[-1].max_segment_length*1e3:.2f}] mm, "
        f"total={tt.t_total*1e3:.1f} ms (drop={pct_drop:.1f}%), "
        f"max_Ue/V={max(float(np.max(s.flow.ue_mag)/V_INF) for s in ms.steps):.2f}, "
        f"min_Cp={min(float(np.min(s.flow.cp)) for s in ms.steps):.2f}"
    )
