"""
ISO 7730 / ASHRAE Standard 55 Thermal Comfort Model (Fanger PMV & PPD)
coupled with Activity-Specific Metabolic Rates (met -> Watts).

Reference:
  ISO 7730:2005 — Ergonomics of the thermal environment — Analytical determination
  and interpretation of thermal comfort using calculation of the PMV and PPD indices.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

# ISO 7730 / ASHRAE 55 metabolic rates (1 met = 58.15 W/m^2, DuBois area A_Du = 1.8 m^2)
ACTIVITY_METABOLIC_RATES: Dict[str, float] = {
    "LAYING": 0.80,             # Reclining / resting (~83.7 W)
    "SITTING": 1.10,            # Seated quiet / office work (~115.1 W)
    "STANDING": 1.40,           # Standing relaxed / light household (~146.5 W)
    "WALKING": 2.40,            # Indoor walking (~251.2 W)
    "WALKING_DOWNSTAIRS": 2.80, # Descending stairs (~293.1 W)
    "WALKING_UPSTAIRS": 3.60,   # Ascending stairs (~376.8 W)
    "JOGGING": 4.20,            # Vigorous exercise (~439.6 W)
}

DUBOIS_AREA_M2: float = 1.80
WATTS_PER_MET_M2: float = 58.15


def metabolic_heat_watts(activity: str, num_occupants: int = 1) -> float:
    """Convert recognized activity into sensible + latent occupant heat gain (Watts)."""
    met = ACTIVITY_METABOLIC_RATES.get(activity.upper(), 1.10)
    return met * WATTS_PER_MET_M2 * DUBOIS_AREA_M2 * num_occupants


def compute_pmv_ppd(
    t_air: float,
    t_rad: float,
    rh: float = 50.0,
    v_air: float = 0.10,
    met: float = 1.10,
    clo: float = 0.50,
    wme: float = 0.0,
) -> Tuple[float, float]:
    """
    Exact ISO 7730 Fanger PMV and PPD calculation.

    Args:
        t_air: Indoor dry-bulb air temperature (°C)
        t_rad: Mean radiant temperature (°C) — linked to building envelope node T_e in 2R2C
        rh:    Relative humidity (%)
        v_air: Relative air velocity (m/s)
        met:   Metabolic rate (met)
        clo:   Clothing insulation (clo; ~0.5 summer, ~1.0 winter, ~2.0 sleeping bedding)
        wme:   External mechanical work (met; 0 for standard indoor activities)

    Returns:
        (pmv, ppd): PMV in [-3, +3] (unclamped if extreme) and PPD in [5%, 100%]
    """
    # Water vapor partial pressure in Pascals (ISO 7730 Antoine approximation)
    pa = rh * 10.0 * math.exp(16.6536 - 4030.183 / (t_air + 235.0))

    icl = 0.155 * clo                    # Thermal insulation of clothing (m^2 K / W)
    m = met * WATTS_PER_MET_M2           # Metabolic rate (W / m^2)
    w = wme * WATTS_PER_MET_M2           # External work (W / m^2)
    mw = m - w                           # Internal heat production in human body

    fcl = 1.00 + 1.290 * icl if icl <= 0.078 else 1.05 + 0.645 * icl

    # Forced convective heat transfer coefficient
    hcf = 12.1 * math.sqrt(max(v_air, 1e-4))
    taa = t_air + 273.15
    tra = t_rad + 273.15

    # Initial guess for clothing surface temperature (K)
    tcla = taa + (35.5 - t_air) / (3.5 * icl + 0.1)
    p1 = icl * fcl
    p2 = p1 * 3.96
    p3 = p1 * 100.0
    p4 = p1 * taa
    p5 = 308.7 - 0.028 * mw + p2 * ((tra / 100.0) ** 4)

    xn = tcla / 100.0
    xf = xn
    hc = hcf

    for _ in range(150):
        xf = 0.5 * (xf + xn)
        hcn = 2.38 * (abs(100.0 * xf - taa) ** 0.25)
        hc = hcf if hcf > hcn else hcn
        xn = (p5 + p4 * hc - p2 * (xf ** 4)) / (100.0 + p3 * hc)
        if abs(xn - xf) < 1e-5:
            break

    tcl = 100.0 * xn - 273.15

    # Six ISO 7730 heat loss terms (W / m^2)
    hl1 = 3.05e-3 * (5733.0 - 6.99 * mw - pa)          # Skin diffusion
    hl2 = 0.42 * (mw - 58.15) if mw > 58.15 else 0.0   # Sweating
    hl3 = 1.7e-5 * m * (5867.0 - pa)                   # Latent respiration
    hl4 = 0.0014 * m * (34.0 - t_air)                  # Dry respiration
    hl5 = 3.96 * fcl * ((xn ** 4) - ((tra / 100.0) ** 4))  # Radiation
    hl6 = fcl * hc * (tcl - t_air)                     # Convection

    ts = 0.303 * math.exp(-0.036 * m) + 0.028
    pmv = ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6)
    ppd = 100.0 - 95.0 * math.exp(-0.03353 * (pmv ** 4) - 0.2179 * (pmv ** 2))
    return float(pmv), float(ppd)


def solve_comfort_setpoint(
    met: float,
    clo: float,
    rh: float = 50.0,
    v_air: float = 0.10,
    target_pmv: float = 0.0,
    t_rad: float | None = None,
    t_min: float = 17.5,
    t_max: float = 27.5,
) -> float:
    """
    Solve via bisection for the indoor air temperature setpoint T_set yielding `target_pmv`
    under the occupant's current metabolic rate `met`, clothing `clo`, and optional
    mean radiant temperature `t_rad` (radiant-compensated ASHRAE 55 control).

    Clamped to realistic residential bounds [t_min, t_max] to guarantee safety and prevent
    extreme HVAC swings during brief high-metabolic bursts.
    """
    lo, hi = 12.0, 34.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        tr = mid if t_rad is None else t_rad
        pmv, _ = compute_pmv_ppd(mid, tr, rh=rh, v_air=v_air, met=met, clo=clo)
        if pmv < target_pmv:
            lo = mid
        else:
            hi = mid
    return float(min(max(0.5 * (lo + hi), t_min), t_max))
