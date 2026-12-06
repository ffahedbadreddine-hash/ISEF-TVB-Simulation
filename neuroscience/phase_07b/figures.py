"""Plot local model waveforms, spectra and integration errors."""
from pathlib import Path
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
import numpy as np

from benchmark import DISCARD, DURATION, SAMPLE_STEP, psd

root = Path(sys.argv[1])
data = np.genfromtxt(root/"reference_timeseries.csv.gz",delimiter=",",names=True)
summary = json.loads((root/"summary.json").read_text())
t = data["seconds"]
steady = (t >= DISCARD) & (t < DURATION)
zoom = (t >= 20) & (t <= 21)
cases = {"standard":("Standard midpoint 6.0 mV","#196881"),
         "tvb_default":("TVB midpoint 5.52 mV","#a34937")}
fig, axes = plt.subplots(1,3, figsize=(12,3.6),layout="constrained")
for case, (label,color) in cases.items():
    output = data[f"{case}_output_mV"]
    axes[0].plot(t[zoom],output[zoom],label=label,color=color)
    f,spectrum = psd(output[steady],SAMPLE_STEP)
    band = (f>=1)&(f<=45)
    axes[1].plot(f[band],spectrum[band],label=label,color=color)
    rows = [row for row in summary["convergence"] if row["case"]==case]
    axes[2].loglog([row["step_ms"] for row in rows],
                   [row["max_output_error_mV"] for row in rows],"o-",label=label,color=color)
axes[0].set(title="Local reference waveform",xlabel="Time (s)",ylabel="y₁ − y₂ (mV)")
axes[1].legend(frameon=False,fontsize=8,loc="upper right")
axes[1].set(title="Welch power spectral density",xlabel="Frequency (Hz)",ylabel="Model power (mV²/Hz)",yscale="log")
axes[2].set(title="Fixed-step RK4 convergence",xlabel="Step (ms)",ylabel="Maximum output error (mV)")
axes[2].set_xticks([.5, 1, 2, 4], labels=["0.5", "1", "2", "4"])
axes[2].xaxis.set_minor_locator(NullLocator())
axes[2].xaxis.set_minor_formatter(NullFormatter())
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.2)
fig.savefig(root/"spectra.png",dpi=180,facecolor="white")
