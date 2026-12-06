"""Deterministic single-column Jansen–Rit benchmark, in seconds and mV."""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
from importlib.metadata import version
import inspect
import io
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import welch
from scipy.special import expit


@dataclass(frozen=True)
class Parameters:
    A: float = 3.25
    B: float = 22.0
    a: float = 100.0
    b: float = 50.0
    e0: float = 2.5
    v0: float = 6.0
    r: float = 0.56
    C1: float = 135.0
    C2: float = 108.0
    C3: float = 33.75
    C4: float = 33.75
    drive: float = 220.0


STANDARD = Parameters()
TVB_DEFAULT = replace(STANDARD, v0=5.52)
ZERO = np.zeros(6)
PERTURBED = np.array([0., .1, 0., 0., 0., 0.])
SAMPLE_STEP = .004
DURATION = 24
DISCARD = 4
UNIT = np.array([1., 1., 1., 1000., 1000., 1000.])


def rhs(state, p):
    y0, y1, y2, y3, y4, y5 = state
    rates = 2*p.e0*expit(p.r*(np.array([y1-y2, p.C1*y0, p.C3*y0])-p.v0))
    return np.array([
        y3, y4, y5,
        p.A*p.a*rates[0] - 2*p.a*y3 - p.a**2*y0,
        p.A*p.a*(p.drive + p.C2*rates[1]) - 2*p.a*y4 - p.a**2*y1,
        p.B*p.b*p.C4*rates[2] - 2*p.b*y5 - p.b**2*y2,
    ])


def fixed_grid(field, initial, step, n_steps, method):
    if method not in ("rk4", "heun"):
        raise ValueError("Unknown fixed-step integrator")
    states = np.empty((n_steps+1, 6))
    states[0] = initial
    for i, y in enumerate(states[:-1]):
        k1 = field(y)
        if method == "heun":
            states[i+1] = y + step*(k1+field(y+step*k1))/2
        else:
            k2 = field(y+step*k1/2)
            k3 = field(y+step*k2/2)
            k4 = field(y+step*k3)
            states[i+1] = y + step*(k1+2*k2+2*k3+k4)/6
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite trajectory")
    return states


def adaptive(p, initial, grid, rtol, atol):
    sol = solve_ivp(lambda t, y: rhs(y, p), (0, grid[-1]), initial, t_eval=grid,
                    method="DOP853", rtol=rtol, atol=atol)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ValueError(sol.message)
    return sol.y.T


def psd(values, step):
    fs = 1 / step
    segment = round(8*fs)
    return welch(values, fs=fs, window="hann", nperseg=segment,
                 noverlap=segment//2, detrend="constant", scaling="density")


def spectral_summary(values, step):
    f, s = psd(values, step)
    keep = (f >= 1) & (f <= 45)
    peak = int(np.argmax(s[keep]))
    # A nearly steady trace has no meaningful peak.
    oscillation = float(np.std(values)) > 1e-6
    return dict(peak_hz=float(f[keep][peak]) if oscillation else None,
                peak_density=float(s[keep][peak]) if oscillation else None,
                sd_mV=float(np.std(values)), mean_mV=float(np.mean(values)),
                peak_to_peak_mV=float(np.ptp(values)))


def tvb_case(p):
    from tvb.simulator.models.jansen_rit import JansenRit

    return JansenRit(v0=np.array([p.v0]))


def compare_tvb(p):
    from tvb.simulator.integrators import HeunDeterministic

    tvb = tvb_case(p)
    step = .001
    n_steps = round(8/step)
    official_heun = HeunDeterministic(dt=step*1000)
    coupling = np.zeros((1, 1, 1))
    stimulus = np.zeros((6, 1, 1))
    selected = [ZERO, PERTURBED, np.array([.24, 19., 14., 28., -120., 75.])]
    checks = []
    for state in selected:
        tvb_state = (state/UNIT).reshape(6, 1, 1)
        # d(position)/dt and d(velocity)/dt have different conversion factors.
        official = tvb.dfun(tvb_state, coupling).reshape(6)*UNIT*1000
        checks.append(float(np.max(np.abs(official-rhs(state, p)))))
    our_states = fixed_grid(lambda y: rhs(y, p), PERTURBED, step, n_steps, "heun")
    official_states = np.empty_like(our_states)
    state = (PERTURBED/UNIT).reshape(6,1,1)
    official_states[0] = state.ravel()*UNIT
    for i in range(n_steps):
        state = official_heun.scheme(state, tvb.dfun, coupling, 0., stimulus)
        official_states[i+1] = state.ravel()*UNIT
    difference = our_states-official_states
    return dict(derivative_max_by_component_units=max(checks),
                state_max_by_component=np.max(np.abs(difference), axis=0).tolist(),
                projected_max_mV=float(np.max(np.abs(difference[:, 1]-difference[:, 2]))))


def generate(dest):
    from tvb.simulator.models.jansen_rit import JansenRit

    dest.mkdir(parents=True, exist_ok=True)
    grid_full = np.arange(round(DURATION/.001)+1, dtype=float)*.001
    # The shared grid for convergence includes 4 ms steps exactly.
    grid = grid_full[::4]
    post = (grid >= DISCARD) & (grid < DURATION)
    spectra = {}
    trajectories = {}
    comparison = {}
    convergence = []
    for label,p in (("standard",STANDARD),("tvb_default",TVB_DEFAULT)):
        ref = adaptive(p, ZERO, grid, 1e-11, 1e-12)
        tight = adaptive(p, ZERO, grid, 2.5e-13, 2.5e-14)
        variant = adaptive(p, PERTURBED, grid, 1e-11, 1e-12)
        observable = ref[:,1]-ref[:,2]
        perturbed_output = variant[:,1]-variant[:,2]
        drift = (ref[:,1]-ref[:,2])-(tight[:,1]-tight[:,2])
        trajectories[label] = ref
        spectra[label] = dict(base=spectral_summary(observable[post], SAMPLE_STEP),
                              perturbed=spectral_summary(perturbed_output[post], SAMPLE_STEP),
                              initial_condition_rms_mV=float(np.sqrt(np.mean((observable[post]-perturbed_output[post])**2))))
        comparison[label] = compare_tvb(p)
        comparison[label]["adaptive_tolerance_max_mV"] = float(np.max(np.abs(drift)))
        for step_ms in (4., 2., 1., .5):
            step = step_ms/1000
            numeric = fixed_grid(lambda y: rhs(y,p), ZERO, step, round(DURATION/step), "rk4")
            aligned = numeric[::round(SAMPLE_STEP/step)]
            error = aligned-tight
            observed_error = error[:,1]-error[:,2]
            convergence.append(dict(case=label, step_ms=step_ms,
                                    max_output_error_mV=float(np.max(np.abs(observed_error))),
                                    rms_output_error_mV=float(np.sqrt(np.mean(observed_error**2))),
                                    max_psp_error_mV=float(np.max(np.abs(error[:,:3]))),
                                    max_velocity_error_mV_per_s=float(np.max(np.abs(error[:,3:]))),
                                    peak_hz=spectral_summary((aligned[:,1]-aligned[:,2])[post], SAMPLE_STEP)["peak_hz"]))
    module_sha = hashlib.sha256(Path(inspect.getfile(JansenRit)).read_bytes()).hexdigest()
    report = dict(parameters={k:asdict(p) for k,p in (("standard",STANDARD),("tvb_default",TVB_DEFAULT))},
                  versions={k:version(k) for k in ("tvb-library","scipy","numpy","matplotlib","numba")},
                  tvb_source_sha256=module_sha, spectra=spectra, comparison=comparison, convergence=convergence)
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (dest/"reference_timeseries.csv.gz").open("wb") as file:
        with gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as stream:
                writer = csv.writer(stream,lineterminator="\n")
                writer.writerow(["seconds"]+[f"{label}_{name}" for label in trajectories
                                              for name in ["y0_mV","y1_mV","y2_mV","y3_mV_s","y4_mV_s","y5_mV_s","output_mV"]])
                for i,t in enumerate(grid):
                    row = [f"{t:.3f}"]
                    for values in trajectories.values():
                        y = values[i]
                        row.extend(f"{x:.12e}" for x in [*y,y[1]-y[2]])
                    writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    generate(parser.parse_args().output)
