"""Render input, simulated regional and convergence panels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from network import CONFIG, asset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
parser.add_argument("full", type=Path)
args = parser.parse_args()
root = args.results
summary = json.loads((root/"summary.json").read_text())
arrays = np.load(root/"regional_summary.npz", allow_pickle=False)
weights, length, labels, _ = asset()
colors = {"v6p0":"#16667e","v5p52":"#a04b38"}
names = {"v6p0":"6.0 mV midpoint","v5p52":"5.52 mV midpoint"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})

fig, axes = plt.subplots(1,2,figsize=(9.2,4.3),layout="constrained")
for ax, matrix, title, unit in zip(axes,(weights,length/CONFIG["speed_m_per_s"]),
        ("Input · Structural weights","Input · Physical delays"),("Arbitrary units","Milliseconds")):
    im=ax.imshow(matrix,interpolation="nearest",cmap="viridis")
    ax.set(title=title,xlabel="Sender index (0–75)",ylabel="Receiver index (0–75)")
    fig.colorbar(im,ax=ax,label=unit,shrink=.82)
fig.savefig(root/"input_matrices.png",dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2,3,figsize=(12,6.5),layout="constrained")
for row,(case,color) in enumerate(colors.items()):
    ax=axes[row]
    with np.load(args.full/f"{case}_dt0.25.npz",allow_pickle=False) as d:
        t=d["time_ms"]/1000
        show=(t>=20)&(t<=21)
        trace=d["output_mV"][show]
        for j in (0,25,50):
            ax[0].plot(t[show], trace[:,j], label=labels[j],linewidth=1)
    ax[0].set(title=f"Simulated · {names[case]}",xlabel="Time (s)",ylabel="Regional y₁ − y₂ (mV)")
    ax[0].margins(y=.17)
    ax[0].legend(frameon=False,fontsize=8,ncol=3,loc="upper center")
    f=arrays[f"{case}_f"]
    psd=arrays[f"{case}_psd"]
    low,mid,high=np.quantile(psd,[.1,.5,.9],axis=1)
    ax[1].plot(f,mid,color=color)
    ax[1].fill_between(f,low,high,color=color,alpha=.22,label="10th–90th percentile")
    ax[1].set(title="Simulated · Regional spectra",xlabel="Frequency (Hz)",ylabel="Model PSD (mV²/Hz)",yscale="log")
    ax[1].legend(frameon=False,fontsize=8)
    im=ax[2].imshow(arrays[f"{case}_fc"],vmin=-1,vmax=1,cmap="RdBu_r",interpolation="nearest")
    ax[2].set(title="Simulated · Functional connectivity",xlabel="Region index",ylabel="Region index")
    fig.colorbar(im,ax=ax[2],label="Pearson r",shrink=.8)
fig.savefig(root/"regional_dynamics.png",dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1,3,figsize=(10.5,3.3),layout="constrained")
for ax,key,title in zip(axes,("output_rms_mV","median_psd_relative_l1","median_absolute_fc_delta"),
                        ("First-second trajectory RMSE (mV)","Median relative PSD error","Median absolute FC error")):
    for case,color in colors.items():
        values=summary["cases"][case]["convergence"]
        ax.plot([.5,1],[values["0.5"][key],values["1.0"][key]],"o-",color=color,label=names[case])
    ax.set(title=title,xlabel="Step (ms) against 0.25 ms reference",xticks=[.5,1],yscale="log")
axes[0].legend(frameon=False,fontsize=8)
fig.suptitle("Numerical verification · Step-size sensitivity",fontsize=12)
fig.savefig(root/"step_sensitivity.png",dpi=150)
plt.close(fig)
