"""Plot results from the Phase 09 TVB–Aβ multiscale simulation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results
    data = np.load(root / "abeta_network_timeseries.npz", allow_pickle=False)
    summary = __import__("json").loads((root / "summary.json").read_text())

    labels = data["labels"].astype(str)
    activity = data["tvb_activity_fraction"]
    time = data["time_hours"]
    colors = {
        "k2_x0_activity": "#777777",
        "k2_x1_activity": "#2166ac",
        "k2_x10_activity": "#1b7837",
        "k2_x100_activity": "#b2182b",
        "k2_x1_uniform_activity": "#762a83",
    }
    display = {
        "k2_x0_activity": "No secondary nucleation",
        "k2_x1_activity": "Reference k₂",
        "k2_x10_activity": "10× k₂ sensitivity",
        "k2_x100_activity": "100× k₂ sensitivity",
        "k2_x1_uniform_activity": "Uniform Aβ supply control",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    for name, color in colors.items():
        key = f"{name}_fibril_mass_uM"
        if key not in data:
            continue
        values = data[key]
        mean = values.mean(axis=1)
        lo, hi = np.quantile(values, [0.1, 0.9], axis=1)
        ax.plot(time, mean, color=color, label=display[name])
        ax.fill_between(time, lo, hi, color=color, alpha=0.12)
    ax.set(title="Regional fibril mass (mean and 10–90% range)",
           xlabel="Aggregation time (hours)", ylabel="Aβ-equivalent concentration (µM)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for name in ("k2_x1_activity", "k2_x10_activity", "k2_x100_activity"):
        share = data[f"{name}_secondary_fibril_number_fraction"]
        ax.plot(time, share.mean(axis=1), color=colors[name], label=display[name])
    ax.set(title="Fraction of new fibrils born through secondary nucleation",
           xlabel="Aggregation time (hours)", ylabel="Secondary-born fraction", ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    for name in ("k2_x0_activity", "k2_x1_activity", "k2_x10_activity", "k2_x100_activity"):
        primary = data[f"{name}_primary_nucleation_flux_uM_per_hour"].mean(axis=1)
        secondary = data[f"{name}_secondary_nucleation_flux_uM_per_hour"].mean(axis=1)
        if name == "k2_x1_activity":
            ax.plot(time, primary, color="#2166ac", label="Primary nucleation flux")
            ax.plot(time, secondary, color="#b2182b", label="Secondary nucleation flux")
    ax.set(title="Mean nucleation flux (reference k₂)",
           xlabel="Aggregation time (hours)", ylabel="µM-equivalent per hour")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    mass = data["k2_x1_activity_fibril_mass_uM"][-1]
    ax.scatter(activity, mass, s=24, alpha=0.75, label="Activity-driven source", color="#2166ac")
    uniform = data["k2_x1_uniform_activity_fibril_mass_uM"][-1]
    ax.scatter(activity, uniform, s=24, alpha=0.55, label="Uniform-source control", color="#762a83")
    ax.set(title="Regional activity proxy vs final fibril mass (reference k₂)",
           xlabel="TVB normalized activity fraction", ylabel="Final fibril mass (µM)")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Exploratory TVB–Aβ42 multiscale model (not a validated disease model)", fontsize=12)
    fig.savefig(root / "abeta_dynamics.png", dpi=180, facecolor="white")
    plt.close(fig)

    figures = summary["outputs"]
    if "abeta_dynamics.png (after running figures.py)" in figures:
        summary["outputs"] = [
            "abeta_network_timeseries.npz", "regional_summary.csv", "summary.json",
            "abeta_dynamics.png",
        ]
        (root / "summary.json").write_text(
            __import__("json").dumps(summary, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
