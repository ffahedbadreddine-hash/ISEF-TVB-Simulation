"""Run the Phase 8A benchmark and summarize regional model outputs."""
import argparse
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import platform

import numpy as np
from scipy import signal

from network import ASSET_HASH, CONFIG, asset, controls, run
from tvb.simulator import simulator, coupling, history, integrators, monitors
from tvb.datatypes import connectivity
from tvb.simulator.models import jansen_rit


def metrics(time, output):
    dt = (time[1]-time[0])/1000
    fs = 1/dt
    data = output[(time >= CONFIG["discard_ms"]) & (time < CONFIG["duration_ms"])]
    segment = round(8*fs)
    f, s = signal.welch(data, fs=fs, window="hann", nperseg=segment,
                        noverlap=segment//2, detrend="constant", axis=0)
    band = (f >= 1) & (f <= 45)
    f, s = f[band], s[band]
    sd = data.std(axis=0)
    if np.any(sd < 1e-9):
        raise ValueError("Near-constant trace makes correlation undefined")
    fc = np.corrcoef(data.T)
    # Synchrony uses instantaneous phase from a common 4–20 Hz passband.
    sos = signal.butter(4, [4,20], fs=fs, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, data, axis=0)
    phase = np.angle(signal.hilbert(filtered, axis=0))
    synchrony = np.abs(np.exp(1j*phase).mean(axis=1))
    trim = round(fs)
    edge = np.triu_indices_from(fc, 1)
    return dict(f=f, psd=s, peaks=f[np.argmax(s, axis=0)], sd=sd, fc=fc,
                fc_mean=float(fc[edge].mean()), fc_sd=float(fc[edge].std()),
                synchrony_mean=float(synchrony[trim:-trim].mean()))


def compare(time, fine_out, fine, coarse_out, coarse):
    short = time <= CONFIG["convergence_diagnostics_finest_pair"]["short_window_ms"]
    error = coarse_out[short]-fine_out[short]
    edges = np.triu_indices_from(fine["fc"],1)
    fc_delta = abs(coarse["fc"][edges]-fine["fc"][edges])
    relative_l1 = abs(coarse["psd"]-fine["psd"]).sum(0)/fine["psd"].sum(0)
    return dict(output_rms_mV=float(np.sqrt(np.mean(error**2))),
                output_max_mV=float(np.max(abs(error))),
                median_absolute_fc_delta=float(np.median(fc_delta)),
                max_absolute_fc_delta=float(fc_delta.max()),
                median_psd_relative_l1=float(np.median(relative_l1)),
                max_psd_relative_l1=float(relative_l1.max()),
                median_peak_shift_hz=float(np.median(abs(coarse["peaks"]-fine["peaks"]))),
                max_peak_shift_hz=float(np.max(abs(coarse["peaks"]-fine["peaks"]))),
                synchrony_delta=float(coarse["synchrony_mean"]-fine["synchrony_mean"]))


def save(root, full):
    root.mkdir(parents=True, exist_ok=True)
    full.mkdir(parents=True, exist_ok=True)
    unit = controls()
    weights,lengths,labels,centres = asset()
    normalization = weights.sum(axis=1).max()
    time_step = CONFIG["steps_ms"]
    speed = CONFIG["speed_m_per_s"]
    perf = []
    numerical = dict(
        config_sha256=hashlib.sha256(Path(__file__).with_name("CONFIG.json").read_bytes()).hexdigest(),
        versions={k:version(k) for k in ("tvb-library","tvb-data","numpy","scipy","matplotlib","numba")},
        source_sha256={m.__name__:hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()
                       for m in (simulator,coupling,history,integrators,monitors,connectivity,jansen_rit)},
        asset_sha256=ASSET_HASH, ordered_labels=labels.tolist(),
        original_nonzero=int(np.count_nonzero(weights)),
        original_nonzero_diagonal=int(np.count_nonzero(weights.diagonal())),
        original_diagonal_weight_total=float(weights.diagonal().sum()),
        original_asymmetric_edges=int(np.count_nonzero(weights != weights.T)),
        normalization_divisor=float(normalization), physical_max_delay_ms=float(lengths.max()/speed),
        controls=unit, cases={})
    arrays = {"labels":labels}
    for midpoint in CONFIG["midpoints_mV"]:
        label = f"v{str(midpoint).replace('.','p')}"
        by_step = {}
        for step in time_step:
            t,y,meta = run(weights/normalization,lengths,labels,centres,
                           midpoint=midpoint,speed=speed,strength=CONFIG["coupling"]["strength"],
                           dt=step,cadence=CONFIG["output_ms"],duration=CONFIG["duration_ms"])
            out = y[:,1]-y[:,2]
            path = full/f"{label}_dt{step:g}.npz"
            np.savez_compressed(path, time_ms=t, states=y, output_mV=out, labels=labels)
            d = metrics(t,out)
            delays = meta.pop("delays_steps")
            np.testing.assert_array_equal(delays,np.rint(lengths/speed/step))
            perf.append(dict(case=label,dt_ms=step,elapsed_sec=meta.pop("elapsed_sec"),
                             process_peak_rss_native=meta.pop("peak_rss_native")))
            by_step[step] = (out,d)
            numerical["cases"].setdefault(label,{"runs":{},"convergence":{}})["runs"][str(step)] = dict(
                **meta, first_sample_ms=float(t[0]), last_sample_ms=float(t[-1]),
                actual_sample_interval_ms=float(np.diff(t).mean()), samples=len(t),
                state_shape=list(y.shape), nonfinite_retained=0, max_state_abs=float(abs(y).max()),
                max_delay_steps=int(delays.max()),
                max_delay_error_ms=float(np.max(abs(delays*step-lengths/speed))),
                mean_fc=d["fc_mean"], sd_fc=d["fc_sd"], mean_phase_order=d["synchrony_mean"],
                regional_peak_hz=d["peaks"].tolist(), regional_sd_mV=d["sd"].tolist(),
                full_output_sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest())
            if step==min(time_step):
                arrays.update({f"{label}_{k}":d[k] for k in ("f","psd","fc")})
                # Retain 20 consecutive complete saved samples in Git as a compact excerpt.
                keep = (t>=20000)&(t<20080)
                arrays.update({f"{label}_time_ms":t[keep],f"{label}_states":y[keep],
                               f"{label}_output_mV":out[keep]})
        fine_out, fine = by_step[min(time_step)]
        case = numerical["cases"][label]
        for step in sorted(time_step)[1:]:
            case["convergence"][str(step)] = compare(t,fine_out,fine,*by_step[step])
        finest_pair = case["convergence"][str(sorted(time_step)[1])]
        case["finest_pair_diagnostic_pass"] = {
            k:finest_pair[k] <= threshold
            for name,threshold in CONFIG["convergence_diagnostics_finest_pair"].items()
            if name.endswith("_at_most") for k in [name.removesuffix("_at_most")]}
    np.savez_compressed(root/"regional_summary.npz",**arrays)
    (root/"summary.json").write_text(json.dumps(numerical,indent=2,allow_nan=False)+"\n")
    (root/"performance.json").write_text(json.dumps(dict(platform=platform.platform(),
        python=platform.python_version(),rss_unit="bytes on macOS, KiB on Linux",
        runs=perf),indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("full", type=Path)
    args = p.parse_args()
    save(args.output, args.full)
