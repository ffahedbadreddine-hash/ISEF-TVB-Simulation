"""Plot Aβ kinetics and actual TVB 76-region centroid/connectivity views."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_brain_network(data, root: Path) -> None:
    """Draw orthogonal projections of TVB region centroids with strong structural edges."""
    centres = np.asarray(data["region_centres"], dtype=float)
    weights = np.asarray(data["normalized_structural_weights"], dtype=float)
    labels = data["labels"].astype(str)
    mass = np.asarray(data["k2_x1_activity_fibril_mass_uM"][-1], dtype=float)

    if centres.shape != (len(labels), 3) or weights.shape != (len(labels), len(labels)):
        raise ValueError("Region coordinates, labels, and connectivity matrix do not align")

    upper = np.triu(weights, 1)
    nonzero = upper[upper > 0]
    threshold = float(np.quantile(nonzero, 0.90)) if nonzero.size else np.inf
    edge_i, edge_j = np.where(upper >= threshold)
    projections = ((0, 1, "XY projection"), (0, 2, "XZ projection"), (1, 2, "YZ projection"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, (x, y, title) in zip(axes, projections):
        for i, j in zip(edge_i, edge_j):
            ax.plot(
                [centres[i, x], centres[j, x]],
                [centres[i, y], centres[j, y]],
                color="0.55", alpha=0.20, linewidth=0.45, zorder=1,
            )
        points = ax.scatter(
            centres[:, x], centres[:, y], c=mass, cmap="viridis",
            s=42, edgecolors="black", linewidths=0.35, zorder=2,
        )
        ax.set_title(title)
        ax.set_xlabel(f"Coordinate {('X', 'Y', 'Z')[x]} (dataset units)")
        ax.set_ylabel(f"Coordinate {('X', 'Y', 'Z')[y]} (dataset units)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.12)

    colorbar = fig.colorbar(points, ax=axes, shrink=0.80, pad=0.02)
    colorbar.set_label("Modeled final Aβ fibril mass (µM; reference k₂ scenario)")
    fig.suptitle(
        f"TVB connectivity_76: {len(labels)} region centroids and strongest 10% of edges\n"
        "Node colours show modeled Aβ fibril mass; this is not a cortical surface rendering",
        fontsize=12,
    )
    fig.savefig(root / "brain_network.png", dpi=190, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results
    data = np.load(root / "abeta_network_timeseries.npz", allow_pickle=False)
    summary = json.loads((root / "summary.json").read_text())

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
        values = data[f"{name}_fibril_mass_uM"]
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
    name = "k2_x1_activity"
    ax.plot(time, data[f"{name}_primary_nucleation_flux_uM_per_hour"].mean(axis=1),
            color="#2166ac", label="Primary nucleation flux")
    ax.plot(time, data[f"{name}_secondary_nucleation_flux_uM_per_hour"].mean(axis=1),
            color="#b2182b", label="Secondary nucleation flux")
    ax.set(title="Mean nucleation flux (reference k₂)",
           xlabel="Aggregation time (hours)", ylabel="µM-equivalent per hour")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    mass = data["k2_x1_activity_fibril_mass_uM"][-1]
    ax.scatter(activity, mass, s=24, alpha=0.75,
               label="Activity-driven source", color="#2166ac")
    uniform = data["k2_x1_uniform_activity_fibril_mass_uM"][-1]
    ax.scatter(activity, uniform, s=24, alpha=0.55,
               label="Uniform-source control", color="#762a83")
    ax.set(title="Regional activity proxy vs final fibril mass (reference k₂)",
           xlabel="TVB normalized activity fraction", ylabel="Final fibril mass (µM)")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Exploratory TVB–Aβ42 multiscale model (not a validated disease model)", fontsize=12)
    fig.savefig(root / "abeta_dynamics.png", dpi=180, facecolor="white")
    plt.close(fig)

    make_brain_network(data, root)
    summary["outputs"] = [
        "abeta_network_timeseries.npz",
        "regional_summary.csv",
        "summary.json",
        "abeta_dynamics.png",
        "brain_network.png",
    ]
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
