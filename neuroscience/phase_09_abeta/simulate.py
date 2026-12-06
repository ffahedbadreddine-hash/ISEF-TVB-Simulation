"""Run the TVB Jansen-Rit network, then regional Aβ42 aggregation kinetics.

This is a sequential, one-way multiscale coupling:
regional TVB activity -> phenomenological Aβ monomer supply -> slow aggregation.
It does not feed fibril burden back into the neural-mass equations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE08A = HERE.parent / "phase_08a"
sys.path.insert(0, str(PHASE08A))

from network import ASSET_HASH, CONFIG as TVB_CONFIG, asset, run  # noqa: E402
from abeta_kinetics import CONFIG, simulate_scenarios  # noqa: E402


def run_tvb_activity() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run the existing 76-region TVB Jansen-Rit model and derive activity indices."""
    net = CONFIG["tvb"]
    weights, lengths, labels, centres = asset()
    row_norm = float(weights.sum(axis=1).max())
    time_ms, states, metadata = run(
        weights / row_norm,
        lengths,
        labels,
        centres,
        midpoint=net["midpoint_mV"],
        speed=net["conduction_speed_m_per_s"],
        strength=net["global_coupling_strength"],
        dt=net["integration_step_ms"],
        cadence=net["output_interval_ms"],
        duration=net["duration_ms"],
    )

    keep = (time_ms >= net["discard_initial_ms"]) & (time_ms < net["duration_ms"])
    if not np.any(keep):
        raise RuntimeError("No TVB samples remain after the configured burn-in interval")

    # TVB JansenRit's pyramidal transfer is
    # 2*nu_max / (1 + exp(r*(v0 - (y1-y2)))).
    # Divide by its maximum 2*nu_max to obtain a dimensionless 0..1 activity proxy.
    model = TVB_CONFIG["model"]
    output = states[:, 1, :] - states[:, 2, :]
    transfer_fraction = 1.0 / (
        1.0 + np.exp(np.clip(model["r"] * (net["midpoint_mV"] - output), -60.0, 60.0))
    )
    activity_fraction = transfer_fraction[keep].mean(axis=0)
    if not np.isfinite(activity_fraction).all():
        raise FloatingPointError("Nonfinite regional TVB activity index")
    if np.any((activity_fraction < 0.0) | (activity_fraction > 1.0)):
        raise ValueError("Normalized Jansen-Rit transfer activity escaped [0, 1]")

    delay_steps = np.asarray(metadata.pop("delays_steps"))
    metadata["maximum_delay_steps"] = int(delay_steps.max())
    metadata["normalization_divisor"] = row_norm
    return time_ms[keep], labels, centres, weights / row_norm, activity_fraction, metadata


def write_results(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    net = CONFIG["tvb"]
    time_ms, labels, centres, normalized_weights, activity, network_metadata = run_tvb_activity()
    result = simulate_scenarios(activity, labels)
    time_hours = result["time_hours"]
    scenarios = result["scenarios"]

    arrays = {
        "time_hours": time_hours,
        "labels": labels,
        "tvb_activity_fraction": activity,
        "tvb_retained_time_ms": time_ms,
        "region_centres": centres,
        "normalized_structural_weights": normalized_weights,
    }
    rows = []
    scenario_summary = {}
    for name, item in scenarios.items():
        arrays[f"{name}_monomer_uM"] = item["monomer_uM"]
        arrays[f"{name}_fibril_mass_uM"] = item["fibril_mass_uM"]
        arrays[f"{name}_primary_fibril_concentration_uM"] = item["primary_fibril_concentration_uM"]
        arrays[f"{name}_secondary_fibril_concentration_uM"] = item["secondary_fibril_concentration_uM"]
        arrays[f"{name}_primary_nucleation_flux_uM_per_hour"] = item["primary_nucleation_flux_uM_per_hour"]
        arrays[f"{name}_secondary_nucleation_flux_uM_per_hour"] = item["secondary_nucleation_flux_uM_per_hour"]
        arrays[f"{name}_secondary_fibril_number_fraction"] = item["secondary_fibril_number_fraction"]

        final_mass = item["fibril_mass_uM"][-1]
        final_secondary_share = item["secondary_fibril_number_fraction"][-1]
        final_primary = item["primary_fibril_concentration_uM"][-1]
        final_secondary = item["secondary_fibril_concentration_uM"][-1]
        scenario_summary[name] = {
            "k2_multiplier": item["k2_scale"],
            "activity_supply_gain": item["activity_gain"],
            "final_fibril_mass_uM_mean": float(np.mean(final_mass)),
            "final_fibril_mass_uM_median": float(np.median(final_mass)),
            "final_fibril_mass_uM_10th_percentile": float(np.quantile(final_mass, 0.1)),
            "final_fibril_mass_uM_90th_percentile": float(np.quantile(final_mass, 0.9)),
            "mean_secondary_born_fibril_fraction": float(np.mean(final_secondary_share)),
            "mean_primary_born_fibril_concentration_uM": float(np.mean(final_primary)),
            "mean_secondary_born_fibril_concentration_uM": float(np.mean(final_secondary)),
            "pearson_activity_vs_final_fibril_mass": (
                float(np.corrcoef(activity, final_mass)[0, 1])
                if np.std(activity) > 0 and np.std(final_mass) > 0 else None
            ),
        }
        for index, label in enumerate(labels):
            rows.append({
                "scenario": name,
                "region": str(label),
                "tvb_activity_fraction": float(activity[index]),
                "final_free_monomer_uM": float(item["monomer_uM"][-1, index]),
                "final_fibril_mass_uM": float(final_mass[index]),
                "final_primary_born_fibrils_uM": float(final_primary[index]),
                "final_secondary_born_fibrils_uM": float(final_secondary[index]),
                "final_secondary_fibril_number_fraction": float(final_secondary_share[index]),
            })

    np.savez_compressed(output_dir / "abeta_network_timeseries.npz", **arrays)
    with (output_dir / "regional_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    config_bytes = (HERE / "CONFIG.json").read_bytes()
    summary = {
        "project": "TVB Jansen-Rit network with regional Aβ42 aggregation kinetics",
        "coupling_direction": "TVB regional activity -> Aβ monomer source term",
        "feedback_to_jansen_rit": False,
        "region_count": len(labels),
        "region_labels_in_original_TVB_order": [str(x) for x in labels],
        "region_centres_source": "Region centroid coordinates packaged with TVB connectivity_76; not a cortical surface mesh.",
        "tvb": {
            "parameters": net,
            "activity_proxy": "time average of sigmoid(r*(y1-y2-v0)) after burn-in",
            "activity_fraction_mean": float(np.mean(activity)),
            "activity_fraction_min": float(np.min(activity)),
            "activity_fraction_max": float(np.max(activity)),
            "network_run_metadata": network_metadata,
            "connectivity_asset_sha256": ASSET_HASH,
            "tvb_library_version": version("tvb-library"),
            "tvb_data_version": version("tvb-data"),
        },
        "abeta_kinetics": {
            "parameters": CONFIG["abeta42_kinetics"],
            "activity_link": CONFIG["activity_to_amyloid_link"],
            "time_points": len(time_hours),
            "duration_hours": float(time_hours[-1]),
            "scenarios": scenario_summary,
        },
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "limitations": CONFIG["limitations"],
        "outputs": [
            "abeta_network_timeseries.npz",
            "regional_summary.csv",
            "summary.json",
            "abeta_dynamics.png (after running figures.py)",
            "brain_network.png (after running figures.py)",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    write_results(args.output)


if __name__ == "__main__":
    main()
