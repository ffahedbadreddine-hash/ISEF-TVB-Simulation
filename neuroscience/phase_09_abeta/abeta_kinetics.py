"""Regional Aβ42 primary/secondary nucleation and fibril-elongation kinetics.

All molecular concentrations are represented internally in mol/L and time in
seconds. The neural-activity modulation only changes the monomer source term.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

CONFIG = json.loads(Path(__file__).with_name("CONFIG.json").read_text())
AB = CONFIG["abeta42_kinetics"]
LINK = CONFIG["activity_to_amyloid_link"]


def rate_terms(state: np.ndarray, activity_fraction: float, k2_scale: float,
               activity_gain: float | None = None) -> dict[str, float]:
    """Return process rates in mol/L/s for one region."""
    gain = LINK["activity_supply_gain"] if activity_gain is None else activity_gain
    m, fibril_mass, p_primary, p_secondary = np.maximum(
        np.asarray(state, dtype=float), 0.0
    )
    nc = AB["primary_nucleation_order_nc"]
    n2 = AB["secondary_nucleation_order_n2"]
    kn = AB["k_n_M_minus_1_s_minus_1"]
    k2 = AB["k_2_M_minus_2_s_minus_1"] * k2_scale
    kplus = AB["k_plus_M_minus_1_s_minus_1"]

    primary = kn * m**nc
    secondary = k2 * m**n2 * fibril_mass
    elongation = 2.0 * kplus * m * (p_primary + p_secondary)

    half_life_s = LINK["monomer_clearance_half_life_hours"] * 3600.0
    clearance = np.log(2.0) / half_life_s
    target_monomer = LINK["base_monomer_target_uM"] * 1e-6
    source = clearance * target_monomer * (1.0 + gain * float(activity_fraction))

    # Count the nc / n2 monomers incorporated into each newly formed nucleus
    # in fibril mass. This keeps the monomer + aggregate mass balance explicit.
    nuclei_mass = nc * primary + n2 * secondary
    fibril_growth = elongation + nuclei_mass
    return {
        "primary_nucleation": float(primary),
        "secondary_nucleation": float(secondary),
        "elongation": float(elongation),
        "fibril_growth": float(fibril_growth),
        "monomer_source": float(source),
        "monomer_clearance": float(clearance * m),
    }


def rhs(_time_s: float, state: np.ndarray, activity_fraction: float,
        k2_scale: float, activity_gain: float | None = None) -> np.ndarray:
    """State order: free monomer, fibril mass, primary-born fibrils, secondary-born fibrils."""
    m, fibril_mass, p_primary, p_secondary = np.maximum(
        np.asarray(state, dtype=float), 0.0
    )
    rates = rate_terms(state, activity_fraction, k2_scale, activity_gain)
    dm = rates["monomer_source"] - rates["monomer_clearance"] - rates["fibril_growth"]
    dmass = rates["fibril_growth"]
    return np.array([
        dm,
        dmass,
        rates["primary_nucleation"],
        rates["secondary_nucleation"],
    ], dtype=float)


def simulate_region(activity_fraction: float, k2_scale: float, *,
                    duration_hours: float | None = None,
                    sample_interval_hours: float | None = None,
                    activity_gain: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Integrate one regional kinetic system; return seconds and 4-state trajectory."""
    if not np.isfinite(activity_fraction) or not 0.0 <= activity_fraction <= 1.0:
        raise ValueError("activity_fraction must be finite and between 0 and 1")
    if not np.isfinite(k2_scale) or k2_scale < 0:
        raise ValueError("k2_scale must be finite and nonnegative")
    if activity_gain is not None and (not np.isfinite(activity_gain) or activity_gain < 0):
        raise ValueError("activity_gain must be finite and nonnegative")

    duration_h = AB["duration_hours"] if duration_hours is None else duration_hours
    sample_h = AB["sample_interval_hours"] if sample_interval_hours is None else sample_interval_hours
    if duration_h <= 0 or sample_h <= 0:
        raise ValueError("duration and sample interval must be positive")

    duration_s = duration_h * 3600.0
    sample_count = int(round(duration_h / sample_h))
    if sample_count < 1 or not np.isclose(sample_count * sample_h, duration_h):
        raise ValueError("duration_hours must be an integer multiple of sample_interval_hours")
    times_s = np.linspace(0.0, duration_s, sample_count + 1)

    initial = np.array([
        AB["initial_monomer_uM"] * 1e-6,
        AB["initial_fibril_mass_uM"] * 1e-6,
        AB["initial_primary_fibril_concentration_M"],
        AB["initial_secondary_fibril_concentration_M"],
    ], dtype=float)

    solution = solve_ivp(
        lambda t, y: rhs(t, y, activity_fraction, k2_scale, activity_gain),
        (0.0, duration_s),
        initial,
        method="BDF",
        t_eval=times_s,
        rtol=AB["relative_tolerance"],
        atol=np.asarray(AB["absolute_tolerance_M"], dtype=float),
    )
    if not solution.success:
        raise RuntimeError(f"BDF integration failed: {solution.message}")
    if not np.isfinite(solution.y).all():
        raise FloatingPointError("Nonfinite Aβ kinetic state encountered")
    if np.min(solution.y) < -1e-10:
        raise FloatingPointError("Aβ kinetic integration produced a materially negative concentration")
    return times_s, np.maximum(solution.y.T, 0.0)


def simulate_scenarios(activity_fraction: np.ndarray, labels: np.ndarray) -> dict:
    """Run k2 sensitivity cases plus a uniform-activity control across all regions."""
    activity = np.asarray(activity_fraction, dtype=float)
    labels = np.asarray(labels)
    if activity.ndim != 1 or len(activity) != len(labels) or len(activity) == 0:
        raise ValueError("One activity value and one label are required per region")
    if not np.isfinite(activity).all() or np.any((activity < 0) | (activity > 1)):
        raise ValueError("All regional activity values must be finite and in [0, 1]")

    scenarios = [
        (f"k2_x{scale:g}_activity", scale, None)
        for scale in AB["secondary_nucleation_multipliers"]
    ]
    if CONFIG["abeta42_kinetics"]["additional_uniform_activity_control"]:
        scenarios.append(("k2_x1_uniform_activity", 1.0, 0.0))

    output = {}
    time_hours = None
    for name, k2_scale, activity_gain in scenarios:
        state_by_region = []
        for activity_value in activity:
            t, states = simulate_region(
                float(activity_value), float(k2_scale),
                activity_gain=activity_gain,
            )
            if time_hours is None:
                time_hours = t / 3600.0
            state_by_region.append(states)
        # [time, region, state], concentrations converted to micromolar.
        trajectories = np.stack(state_by_region, axis=1) * 1e6
        m, mass, p_primary, p_secondary = (trajectories[:, :, i] for i in range(4))
        primary_flux = np.empty_like(mass)
        secondary_flux = np.empty_like(mass)
        for j, activity_value in enumerate(activity):
            for i in range(len(time_hours)):
                y_m = m[i, j] * 1e-6
                y_mass = mass[i, j] * 1e-6
                primary_flux[i, j] = (
                    AB["k_n_M_minus_1_s_minus_1"] * y_m ** AB["primary_nucleation_order_nc"]
                    * 1e6 * 3600.0
                )
                secondary_flux[i, j] = (
                    AB["k_2_M_minus_2_s_minus_1"] * k2_scale
                    * y_m ** AB["secondary_nucleation_order_n2"] * y_mass
                    * 1e6 * 3600.0
                )
        share = np.divide(
            p_secondary, p_primary + p_secondary,
            out=np.zeros_like(p_secondary),
            where=(p_primary + p_secondary) > 0,
        )
        output[name] = {
            "k2_scale": float(k2_scale),
            "activity_gain": float(LINK["activity_supply_gain"] if activity_gain is None else activity_gain),
            "monomer_uM": m,
            "fibril_mass_uM": mass,
            "primary_fibril_concentration_uM": p_primary,
            "secondary_fibril_concentration_uM": p_secondary,
            "primary_nucleation_flux_uM_per_hour": primary_flux,
            "secondary_nucleation_flux_uM_per_hour": secondary_flux,
            "secondary_fibril_number_fraction": share,
        }
    return {"time_hours": time_hours, "activity_fraction": activity, "labels": labels, "scenarios": output}
