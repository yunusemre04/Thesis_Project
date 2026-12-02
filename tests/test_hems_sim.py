"""Automated verification tests for ISO 7730 PMV/PPD and 2R2C thermal physics."""

import numpy as np

from hems_sim.comfort_pmv import compute_pmv_ppd, solve_comfort_setpoint
from hems_sim.evaluate_hems import run_hems_evaluation
from hems_sim.thermal_model import BuildingThermalParams, ThermalZone2R2C


def test_iso7730_pmv_reference_point():
    # ISO 7730 Annex D standard benchmark:
    # Ta=Tr=22°C, RH=50%, v=0.1m/s, met=1.2, clo=1.0 -> PMV approx +0.05 (PPD ~5%)
    pmv, ppd = compute_pmv_ppd(t_air=22.0, t_rad=22.0, rh=50.0, v_air=0.1, met=1.2, clo=1.0)
    assert -0.15 <= pmv <= 0.25
    assert 5.0 <= ppd <= 7.0

    # Cold condition should produce strongly negative PMV
    pmv_cold, ppd_cold = compute_pmv_ppd(t_air=16.0, t_rad=16.0, rh=50.0, v_air=0.1, met=1.1, clo=0.5)
    assert pmv_cold < -2.0
    assert ppd_cold > 75.0


def test_comfort_setpoint_monotonic_with_metabolism():
    # Higher metabolic rate must require a cooler indoor temperature for the same target PMV
    t_sit = solve_comfort_setpoint(met=1.1, clo=0.5, target_pmv=0.0)
    t_walk = solve_comfort_setpoint(met=2.4, clo=0.5, target_pmv=0.0)
    assert t_sit > t_walk


def test_2r2c_thermal_inertia_no_instant_jump():
    zone = ThermalZone2R2C(BuildingThermalParams(), t_in_init=26.0, t_env_init=26.0, dt_sec=60.0)
    st1 = zone.step(t_out=34.0, t_set=22.0, q_met_w=115.0, q_sol_w=500.0, mode="cooling")
    # Thermal inertia must prevent instant drop to 22°C in 1 minute
    assert abs(st1["t_in"] - 26.0) < 0.5
    assert st1["p_hvac_kw"] > 0.0


def test_hems_evaluation_end_to_end():
    res = run_hems_evaluation(fl_results_path=None, days=2, seed=42)
    for season in ("cooling", "heating"):
        s = res["seasons"][season]
        assert s["secada_fedhar"]["hvac_kwh_per_day"] < s["static_baseline"]["hvac_kwh_per_day"]
        assert s["secada_fedhar"]["ashrae_cat_b_compliance_pct"] >= 75.0
        assert s["secada_fedhar"]["sedentary_cat_b_compliance_pct"] >= 85.0
        assert s["secada_fedhar"]["mean_ppd_pct"] <= s["static_baseline"]["mean_ppd_pct"] + 0.5
