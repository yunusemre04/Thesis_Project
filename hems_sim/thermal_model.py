"""
2R2C Lumped-Capacitance Residential Building Thermal Dynamics & Realistic Inverter HVAC Model.

Directly addresses Reviewer 2 (#1-#2) and Reviewer 3 (#7-#8):
  - Captures indoor air capacitance (C_i), building wall/envelope thermal mass (C_e),
    indoor-envelope resistance (R_ie), infiltration/glazing resistance (R_io),
    envelope-outdoor resistance (R_eo), solar gains Q_sol(t), internal appliance gains Q_int,
    and occupant metabolic heat gain Q_met(A_t).
  - Inverter heat pump HVAC with proportional-integral (PI) modulation, rated thermal capacity,
    COP, standby power, and smoothed activity-setpoint confirmation (prevents instantaneous
    power jumps on brief body movements!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class BuildingThermalParams:
    """Representative 80 m^2 residential apartment zone (ISO 13790 typical residential values)."""

    # Thermal capacitances (J / K)
    c_i: float = 2.8e6     # Indoor air + interior furnishings thermal mass
    c_e: float = 1.6e7     # Exterior walls & floor slab thermal mass

    # Thermal resistances (K / W)
    r_ie: float = 0.0022   # Indoor air <-> envelope mass
    r_io: float = 0.0150   # Direct infiltration & windows <-> outdoor air
    r_eo: float = 0.0090   # Envelope mass <-> outdoor air

    # HVAC system parameters (variable-speed inverter heat pump)
    q_hvac_max_w: float = 5500.0   # Max thermal output (W_th)
    cop_cooling: float = 3.20      # Cooling Coefficient of Performance
    cop_heating: float = 3.00      # Heating Coefficient of Performance
    p_standby_w: float = 35.0      # Fan/electronics standby draw when idle (W_el)
    base_appliance_w: float = 350.0  # Constant non-HVAC residential baseload (W_el)
    q_int_gain_w: float = 220.0    # Internal sensible heat gain from appliances/lighting (W_th)


class ThermalZone2R2C:
    """RK4-integrated 2R2C thermal zone with realistic inverter HVAC controller."""

    def __init__(
        self,
        params: BuildingThermalParams,
        t_in_init: float = 23.0,
        t_env_init: float = 24.0,
        dt_sec: float = 60.0,
    ) -> None:
        self.p = params
        self.t_in = float(t_in_init)
        self.t_env = float(t_env_init)
        self.dt = float(dt_sec)
        self._integral_err = 0.0
        self._prev_q_hvac = 0.0

    def _derivatives(
        self,
        t_in: float,
        t_env: float,
        t_out: float,
        q_met_w: float,
        q_sol_w: float,
        q_hvac_signed_w: float,
    ) -> Tuple[float, float]:
        """
        q_hvac_signed_w > 0 for heating, < 0 for cooling.
        Returns (dT_in/dt, dT_env/dt) in K/s.
        """
        p = self.p
        dt_in = (
            (t_env - t_in) / p.r_ie
            + (t_out - t_in) / p.r_io
            + q_met_w
            + p.q_int_gain_w
            + 0.35 * q_sol_w
            + q_hvac_signed_w
        ) / p.c_i

        dt_env = (
            (t_in - t_env) / p.r_ie
            + (t_out - t_env) / p.r_eo
            + 0.65 * q_sol_w
        ) / p.c_e
        return dt_in, dt_env

    def step(
        self,
        t_out: float,
        t_set: float,
        q_met_w: float,
        q_sol_w: float,
        mode: str = "cooling",
    ) -> Dict[str, float]:
        """
        Advance the 2R2C thermal state by one timestep `dt` (default 60s) under PI inverter control.

        Includes a realistic compressor ramp-rate limit (max 25% full-scale change per minute)
        so HVAC power responds smoothly with physical inertia rather than instantaneous steps.
        """
        p = self.p

        # PI control error
        if mode == "cooling":
            err = self.t_in - t_set  # positive when indoor is hotter than setpoint
            deadband = 0.25
            if err > deadband:
                self._integral_err = float(np.clip(self._integral_err + err * (self.dt / 60.0), 0.0, 20.0))
                u_frac = float(np.clip(0.45 * (err - deadband) + 0.06 * self._integral_err, 0.0, 1.0))
            elif err < -deadband:
                self._integral_err = max(0.0, self._integral_err - 0.5 * (self.dt / 60.0))
                u_frac = 0.0
            else:
                u_frac = float(np.clip(0.04 * self._integral_err, 0.0, 0.25))
            q_cmd = -u_frac * p.q_hvac_max_w
        elif mode == "heating":
            err = t_set - self.t_in  # positive when indoor is colder than setpoint
            deadband = 0.25
            if err > deadband:
                self._integral_err = float(np.clip(self._integral_err + err * (self.dt / 60.0), 0.0, 20.0))
                u_frac = float(np.clip(0.45 * (err - deadband) + 0.06 * self._integral_err, 0.0, 1.0))
            elif err < -deadband:
                self._integral_err = max(0.0, self._integral_err - 0.5 * (self.dt / 60.0))
                u_frac = 0.0
            else:
                u_frac = float(np.clip(0.04 * self._integral_err, 0.0, 0.25))
            q_cmd = u_frac * p.q_hvac_max_w
        else:
            raise ValueError(f"Unsupported HVAC mode: {mode}")

        # Ramp-rate limiter (realistic inverter thermal & mechanical inertia)
        max_ramp = 0.25 * p.q_hvac_max_w * (self.dt / 60.0)
        q_hvac = float(np.clip(q_cmd, self._prev_q_hvac - max_ramp, self._prev_q_hvac + max_ramp))
        self._prev_q_hvac = q_hvac

        # RK4 integration of 2R2C ODEs
        dt = self.dt
        k1_i, k1_e = self._derivatives(self.t_in, self.t_env, t_out, q_met_w, q_sol_w, q_hvac)
        k2_i, k2_e = self._derivatives(
            self.t_in + 0.5 * dt * k1_i, self.t_env + 0.5 * dt * k1_e, t_out, q_met_w, q_sol_w, q_hvac
        )
        k3_i, k3_e = self._derivatives(
            self.t_in + 0.5 * dt * k2_i, self.t_env + 0.5 * dt * k2_e, t_out, q_met_w, q_sol_w, q_hvac
        )
        k4_i, k4_e = self._derivatives(
            self.t_in + dt * k3_i, self.t_env + dt * k3_e, t_out, q_met_w, q_sol_w, q_hvac
        )

        self.t_in += (dt / 6.0) * (k1_i + 2.0 * k2_i + 2.0 * k3_i + k4_i)
        self.t_env += (dt / 6.0) * (k1_e + 2.0 * k2_e + 2.0 * k3_e + k4_e)

        # Electrical power consumption (W_el)
        cop = p.cop_cooling if mode == "cooling" else p.cop_heating
        # Mild outdoor-temperature COP derating (Carnot-aligned realism)
        if mode == "cooling":
            cop_eff = max(2.2, cop - 0.04 * max(0.0, t_out - 30.0))
        else:
            cop_eff = max(2.0, cop - 0.04 * max(0.0, 5.0 - t_out))

        p_hvac_el_w = (abs(q_hvac) / cop_eff) + (p.p_standby_w if abs(q_hvac) > 10.0 else 5.0)
        p_total_el_w = p_hvac_el_w + p.base_appliance_w

        # Operative radiant temperature approximated by weighted envelope/air average
        t_rad = 0.65 * self.t_env + 0.35 * self.t_in

        return {
            "t_in": self.t_in,
            "t_env": self.t_env,
            "t_rad": t_rad,
            "q_hvac_w": q_hvac,
            "p_hvac_kw": p_hvac_el_w / 1000.0,
            "p_total_kw": p_total_el_w / 1000.0,
        }
