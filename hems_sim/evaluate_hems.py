"""
7-Day Physics-Based HEMS Thermal & Comfort Evaluation with HAR Misclassification Propagation.

Compares four residential HVAC control strategies across Summer Cooling and Winter Heating
seasons under realistic 2R2C thermal dynamics and ISO 7730 / ASHRAE 55 PMV/PPD bounds:
  1. Static Schedule Baseline (conventional fixed setpoint thermostat)
  2. Oracle HAR-HEMS (100% ground-truth activity — upper bound)
  3. Centralized DL HAR-HEMS (uses actual test-set confusion matrix from Centralized HARNet-1D)
  4. Proposed SecAda-FedHAR HEMS (uses actual test-set confusion matrix from SecAda-FedHAR)

Usage:
  python -m hems_sim.evaluate_hems --fl-results results/uci_har_summary.json --output results/hems_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from hems_sim.comfort_pmv import (
    ACTIVITY_METABOLIC_RATES,
    compute_pmv_ppd,
    metabolic_heat_watts,
    solve_comfort_setpoint,
)
from hems_sim.thermal_model import BuildingThermalParams, ThermalZone2R2C

DEFAULT_ACTIVITIES: List[str] = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


def generate_weather_profile(days: int = 7, season: str = "cooling", seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic 1-minute resolution outdoor temperature T_out (°C) and solar irradiance
    gain Q_sol (W) over `days` days with day-to-day synoptic variation.
    """
    rng = np.random.RandomState(seed)
    steps_per_day = 1440
    total_steps = days * steps_per_day
    t_hours = np.arange(total_steps) / 60.0
    hour_of_day = t_hours % 24.0

    # Smooth day-to-day weather offset
    day_offsets = rng.uniform(-2.5, 2.5, size=days + 1)
    daily_shift = np.interp(t_hours / 24.0, np.arange(days + 1), day_offsets)

    if season == "cooling":
        # Mediterranean summer (e.g., Manisa/Izmir residential climate): 24°C night -> 35°C afternoon
        t_out = 29.0 + 5.5 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0) + daily_shift
        q_sol = np.maximum(0.0, np.sin(np.pi * (hour_of_day - 6.0) / 13.0)) * 750.0
    else:
        # Mild-to-cold winter: 2°C night -> 11°C afternoon
        t_out = 6.5 + 4.5 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0) + daily_shift
        q_sol = np.maximum(0.0, np.sin(np.pi * (hour_of_day - 7.5) / 9.5)) * 320.0

    return t_out.astype(np.float64), q_sol.astype(np.float64)


def generate_occupant_activity_schedule(days: int = 7, seed: int = 42) -> np.ndarray:
    """
    Generate realistic 1-minute residential activity index sequence over `days` days:
      0: WALKING, 1: WALKING_UPSTAIRS, 2: WALKING_DOWNSTAIRS,
      3: SITTING, 4: STANDING, 5: LAYING
    """
    rng = np.random.RandomState(seed)
    steps_per_day = 1440
    seq = np.full(days * steps_per_day, 3, dtype=np.int64)

    for d in range(days):
        base = d * steps_per_day
        # 00:00 - 07:00 Sleeping (LAYING)
        seq[base + 0 : base + 420] = 5
        # 07:00 - 08:30 Morning routine (STANDING / WALKING / STAIRS)
        seq[base + 420 : base + 465] = 4
        seq[base + 465 : base + 495] = 0
        seq[base + 495 : base + 510] = 1
        # 08:30 - 12:30 Remote work / desk study (SITTING with brief standing breaks)
        seq[base + 510 : base + 750] = 3
        seq[base + 620 : base + 635] = 4
        # 12:30 - 13:30 Lunch prep & movement (STANDING / WALKING)
        seq[base + 750 : base + 790] = 4
        seq[base + 790 : base + 810] = 0
        # 13:30 - 17:30 Afternoon desk work / reading (SITTING)
        seq[base + 810 : base + 1050] = 3
        seq[base + 920 : base + 935] = 0
        # 17:30 - 18:45 Indoor workout / household chores (WALKING / STAIRS)
        seq[base + 1050 : base + 1095] = 0
        seq[base + 1095 : base + 1110] = 1
        seq[base + 1110 : base + 1125] = 2
        # 18:45 - 20:00 Cooking & dinner (STANDING / SITTING)
        seq[base + 1125 : base + 1170] = 4
        seq[base + 1170 : base + 1200] = 3
        # 20:00 - 23:00 Evening TV / relaxation (SITTING / LAYING)
        seq[base + 1200 : base + 1320] = 3
        seq[base + 1320 : base + 1380] = 5
        # 23:00 - 24:00 Sleeping (LAYING)
        seq[base + 1380 : base + 1440] = 5

        # Slight daily schedule jitter (+/- 15 min)
        shift = int(rng.randint(-15, 16))
        if shift != 0:
            day_slice = seq[base : base + steps_per_day].copy()
            seq[base : base + steps_per_day] = np.roll(day_slice, shift)

    return seq


def corrupt_schedule_with_confusion_matrix(
    true_seq: np.ndarray,
    confusion_mat: Optional[np.ndarray],
    seed: int = 42,
) -> np.ndarray:
    """
    Propagate empirical HAR test-set classification errors into the HEMS control loop
    by sampling predicted activity P(y_hat | y_true) from the model's row-normalized
    confusion matrix.
    """
    if confusion_mat is None:
        return true_seq.copy()

    rng = np.random.RandomState(seed)
    cm = np.asarray(confusion_mat, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    probs = np.divide(cm, np.maximum(row_sums, 1.0))

    pred_seq = np.empty_like(true_seq)
    for idx, true_c in enumerate(true_seq):
        if true_c < len(probs):
            p = probs[true_c]
            p = p / p.sum()
            pred_seq[idx] = rng.choice(len(p), p=p)
        else:
            pred_seq[idx] = true_c
    return pred_seq


def simulate_control_strategy(
    true_seq: np.ndarray,
    inferred_seq: np.ndarray,
    t_out: np.ndarray,
    q_sol: np.ndarray,
    season: str = "cooling",
    adaptive: bool = True,
    class_names: List[str] = DEFAULT_ACTIVITIES,
    ema_tau_minutes: float = 10.0,
) -> Dict:
    """
    Simulate the 2R2C building zone over the full multi-day horizon.

    Physics guarantees:
      - Actual indoor metabolic heat Q_met and actual occupant PMV/PPD ALWAYS use the
        GROUND-TRUTH occupant activity `true_seq[t]` (the human body's real metabolism!).
      - The HEMS thermostat setpoint uses ONLY `inferred_seq[t]`, smoothed with an exponential
        moving average (`ema_tau_minutes = 10 min`) so transient movements/misclassifications
        never cause erratic HVAC hunting.
    """
    params = BuildingThermalParams()
    t_init = 24.0 if season == "cooling" else 20.5
    zone = ThermalZone2R2C(params, t_in_init=t_init, t_env_init=t_init, dt_sec=60.0)

    n = len(true_seq)
    rh = 50.0
    v_air = 0.12 if season == "cooling" else 0.08
    # ISO 7730 / Lin & Deng (2008) residential clothing + bedding insulation (clo)
    clo_awake = 0.50 if season == "cooling" else 1.00
    clo_sleep = 1.25 if season == "cooling" else 2.60

    # Radiant-compensated ASHRAE 55 comfort-optimal setpoints:
    # Target +/-0.15 PMV to retain a 0.35 PMV margin inside Category B (|PMV| <= 0.50)
    # against 2R2C envelope radiant offsets, PI deadband, and thermal lag.
    target_pmv_eco = 0.15 if season == "cooling" else -0.15

    t_in_hist = np.zeros(n, dtype=np.float64)
    t_set_hist = np.zeros(n, dtype=np.float64)
    p_hvac_hist = np.zeros(n, dtype=np.float64)
    p_total_hist = np.zeros(n, dtype=np.float64)
    pmv_hist = np.zeros(n, dtype=np.float64)
    ppd_hist = np.zeros(n, dtype=np.float64)

    alpha_ema = 1.0 - np.exp(-1.0 / max(1.0, ema_tau_minutes))
    smoothed_setpoint = 24.5 if season == "cooling" else 21.0

    for t in range(n):
        hour = (t % 1440) / 60.0
        is_night = (hour < 7.0) or (hour >= 23.0)

        true_act = class_names[int(true_seq[t])]
        inf_act = class_names[int(inferred_seq[t])]

        true_met = ACTIVITY_METABOLIC_RATES.get(true_act, 1.10)
        inf_met = ACTIVITY_METABOLIC_RATES.get(inf_act, 1.10)
        clo_now = clo_sleep if (is_night and true_act == "LAYING") else clo_awake
        clo_inf = clo_sleep if (is_night and inf_act == "LAYING") else clo_awake

        if not adaptive:
            # Conventional Static Schedule Thermostat:
            # Fixed aggressive setpoint during daytime (07:00-23:00), moderate overnight
            if season == "cooling":
                raw_set = 22.5 if not is_night else 25.0
            else:
                raw_set = 22.5 if not is_night else 20.5
            t_set = raw_set
        else:
            # Radiant-compensated ISO 7730 comfort-optimal setpoint with 10-min EMA smoothing
            t_rad_est = 0.65 * zone.t_env + 0.35 * zone.t_in
            raw_set = solve_comfort_setpoint(
                met=inf_met,
                clo=clo_inf,
                rh=rh,
                v_air=v_air,
                target_pmv=target_pmv_eco,
                t_rad=t_rad_est,
                t_min=17.5 if season == "heating" else 21.0,
                t_max=23.0 if season == "heating" else 26.8,
            )
            smoothed_setpoint = (1.0 - alpha_ema) * smoothed_setpoint + alpha_ema * raw_set
            t_set = smoothed_setpoint

        q_met = metabolic_heat_watts(true_act, num_occupants=1)
        state = zone.step(
            t_out=float(t_out[t]),
            t_set=float(t_set),
            q_met_w=q_met,
            q_sol_w=float(q_sol[t]),
            mode=season,
        )

        # True physical occupant thermal comfort (evaluated against TRUE metabolism!)
        pmv, ppd = compute_pmv_ppd(
            t_air=state["t_in"],
            t_rad=state["t_rad"],
            rh=rh,
            v_air=v_air,
            met=true_met,
            clo=clo_now,
        )

        t_in_hist[t] = state["t_in"]
        t_set_hist[t] = t_set
        p_hvac_hist[t] = state["p_hvac_kw"]
        p_total_hist[t] = state["p_total_kw"]
        pmv_hist[t] = pmv
        ppd_hist[t] = ppd

    days = n / 1440.0
    hvac_kwh_total = float(np.sum(p_hvac_hist) / 60.0)
    total_kwh_total = float(np.sum(p_total_hist) / 60.0)
    comfort_cat_b = float(np.mean(np.abs(pmv_hist) <= 0.50) * 100.0)
    comfort_cat_c = float(np.mean(np.abs(pmv_hist) <= 0.70) * 100.0)
    # Steady-state ISO 7730 regime (sedentary/light occupancy: LAYING, SITTING, STANDING; met <= 1.5)
    steady_mask = np.isin(true_seq, [3, 4, 5])
    sedentary_cat_b = float(np.mean(np.abs(pmv_hist[steady_mask]) <= 0.50) * 100.0)

    # Store Day-4 (middle representative 24h) at 5-min downsample (288 pts) for plotting
    d4_start = min(3 * 1440, max(0, n - 1440))
    sl = slice(d4_start, d4_start + 1440, 5)

    return {
        "season": season,
        "adaptive": adaptive,
        "days": days,
        "hvac_kwh_total": round(hvac_kwh_total, 3),
        "hvac_kwh_per_day": round(hvac_kwh_total / days, 3),
        "total_kwh_per_day": round(total_kwh_total / days, 3),
        "peak_hvac_kw": round(float(np.max(p_hvac_hist)), 3),
        "mean_hvac_kw": round(float(np.mean(p_hvac_hist)), 3),
        "mean_t_in_c": round(float(np.mean(t_in_hist)), 2),
        "mean_abs_pmv": round(float(np.mean(np.abs(pmv_hist))), 3),
        "mean_ppd_pct": round(float(np.mean(ppd_hist)), 2),
        "ashrae_cat_b_compliance_pct": round(comfort_cat_b, 2),
        "sedentary_cat_b_compliance_pct": round(sedentary_cat_b, 2),
        "ashrae_cat_c_compliance_pct": round(comfort_cat_c, 2),
        "sample_day_profile": {
            "hours": np.round(np.arange(0, 1440, 5) / 60.0, 3).tolist(),
            "t_out_c": np.round(t_out[sl], 2).tolist(),
            "t_in_c": np.round(t_in_hist[sl], 2).tolist(),
            "t_set_c": np.round(t_set_hist[sl], 2).tolist(),
            "p_hvac_kw": np.round(p_hvac_hist[sl], 3).tolist(),
            "pmv": np.round(pmv_hist[sl], 3).tolist(),
            "true_activity_idx": true_seq[sl].tolist(),
        },
    }


def run_hems_evaluation(
    fl_results_path: Optional[Path] = None,
    days: int = 7,
    seed: int = 42,
) -> Dict:
    """Run full seasonal HEMS evaluation coupling real FL/DL confusion matrices into 2R2C physics."""
    cm_dl = None
    cm_fl = None
    if fl_results_path and fl_results_path.exists():
        data = json.loads(fl_results_path.read_text(encoding="utf-8"))
        suite_a = data.get("suite_a_main_comparison", {})
        if "centralized_dl" in suite_a and suite_a["centralized_dl"]["runs"]:
            cm_dl = np.array(suite_a["centralized_dl"]["runs"][0]["test_metrics"]["confusion_matrix"])
        if "secada_fedhar" in suite_a and suite_a["secada_fedhar"]["runs"]:
            cm_fl = np.array(suite_a["secada_fedhar"]["runs"][0]["test_metrics"]["confusion_matrix"])

    # Fallback realistic confusion matrices ONLY if run standalone before FL training
    if cm_dl is None:
        cm_dl = np.diag([96, 95, 95, 88, 92, 99]) + np.full((6, 6), 1)
    if cm_fl is None:
        cm_fl = np.diag([95, 94, 94, 87, 91, 99]) + np.full((6, 6), 1)

    true_seq = generate_occupant_activity_schedule(days=days, seed=seed)
    dl_seq = corrupt_schedule_with_confusion_matrix(true_seq, cm_dl, seed=seed + 1)
    fl_seq = corrupt_schedule_with_confusion_matrix(true_seq, cm_fl, seed=seed + 2)

    all_seasons = {}
    for season in ["cooling", "heating"]:
        t_out, q_sol = generate_weather_profile(days=days, season=season, seed=seed)

        res_static = simulate_control_strategy(true_seq, true_seq, t_out, q_sol, season=season, adaptive=False)
        res_oracle = simulate_control_strategy(true_seq, true_seq, t_out, q_sol, season=season, adaptive=True)
        res_dl = simulate_control_strategy(true_seq, dl_seq, t_out, q_sol, season=season, adaptive=True)
        res_fl = simulate_control_strategy(true_seq, fl_seq, t_out, q_sol, season=season, adaptive=True)

        base_kwh = res_static["hvac_kwh_per_day"]
        for name, r in [("oracle_har", res_oracle), ("centralized_dl_har", res_dl), ("secada_fedhar", res_fl)]:
            saved = base_kwh - r["hvac_kwh_per_day"]
            r["hvac_savings_kwh_per_day"] = round(saved, 3)
            r["hvac_savings_pct"] = round((saved / max(1e-6, base_kwh)) * 100.0, 2)

        all_seasons[season] = {
            "static_baseline": res_static,
            "oracle_har": res_oracle,
            "centralized_dl_har": res_dl,
            "secada_fedhar": res_fl,
        }

    return {
        "simulation_days": days,
        "used_empirical_confusion_matrices": bool(fl_results_path and fl_results_path.exists()),
        "seasons": all_seasons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2R2C Physics HEMS & PMV/PPD Evaluation.")
    parser.add_argument("--fl-results", type=str, default=None, help="Path to uci_har_summary.json")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--output", type=str, default="results/hems_results.json")
    args = parser.parse_args()

    fl_path = Path(args.fl_results) if args.fl_results else None
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = run_hems_evaluation(fl_results_path=fl_path, days=args.days)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Saved HEMS Physics Evaluation] {out_path}")
    for season, sdata in results["seasons"].items():
        base = sdata["static_baseline"]
        fl = sdata["secada_fedhar"]
        print(
            f"  [{season.upper()}] Static: {base['hvac_kwh_per_day']:.2f} kWh/day | "
            f"SecAda-FedHAR: {fl['hvac_kwh_per_day']:.2f} kWh/day "
            f"({fl['hvac_savings_pct']:.2f}% saved, |PMV|={fl['mean_abs_pmv']:.2f}, "
            f"ASHRAE Cat-B={fl['ashrae_cat_b_compliance_pct']:.1f}%)"
        )


if __name__ == "__main__":
    main()
