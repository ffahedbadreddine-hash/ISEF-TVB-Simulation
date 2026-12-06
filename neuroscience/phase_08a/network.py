"""Phase 8A deterministic regional TVB runs and analytic controls."""
import hashlib
from importlib.metadata import version
from importlib.resources import files
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, simulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"phase_07b"))
from benchmark import STANDARD, TVB_DEFAULT, UNIT, fixed_grid, rhs

CONFIG = json.loads(Path(__file__).with_name("CONFIG.json").read_text())
ASSET_HASH = "8b856d5fa80a8593e01dc18b95efff829ca98d2daf43cea38fd3309fed726b2e"


def asset():
    if version("tvb-library") != "2.10.0" or version("tvb-data") != "3.0.0":
        raise ValueError("Use the pinned TVB releases")
    path = files("tvb_data").joinpath("connectivity/connectivity_76.zip")
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != ASSET_HASH:
        raise ValueError("Official connectivity hash mismatch")
    with ZipFile(io.BytesIO(original)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid ZIP checksum")
        weight, length = (np.loadtxt(io.BytesIO(archive.read(f"{name}.txt")))
                          for name in ("weights", "tract_lengths"))
        centres = [row.split() for row in archive.read("centres.txt").decode().splitlines()]
        labels = [row[0] for row in centres]
        info = archive.read("info.txt").decode()
    if (weight.shape != (76, 76) or length.shape != weight.shape
            or not np.isfinite(weight).all() or not np.isfinite(length).all()
            or min(weight.min(), length.min()) < 0 or len(set(labels)) != 76
            or 'length_unit = "mm"' not in info):
        raise ValueError("Unusable connectivity or label order")
    return weight, length, np.array(labels), np.array([row[1:] for row in centres], float)


def run(weights, lengths, labels, centres, *, midpoint, speed, strength, dt, cadence,
        duration, perturb_node=None):
    start = perf_counter()
    conn = Connectivity(weights=weights.copy(), tract_lengths=lengths.copy(),
                        region_labels=labels.copy(), centres=centres.copy(),
                        speed=np.array([speed]))
    model_kwargs = {key: np.array([value]) for key, value in CONFIG["model"].items() if key != "v0"}
    model = models.JansenRit(v0=np.array([midpoint]),
                             variables_of_interest=tuple(f"y{i}" for i in range(6)),
                             **model_kwargs)
    horizon = int(np.rint(lengths/speed/dt).max())+1
    history = np.zeros((horizon, 6, len(labels), 1))
    if perturb_node is not None:
        history[-1, 1, perturb_node, 0] = CONFIG["controls"]["two_node_perturbation_mV"]
    drive = CONFIG["coupling"]
    sim = simulator.Simulator(connectivity=conn, model=model,
                              coupling=coupling.SigmoidalJansenRit(
                                  a=np.array([strength]), cmin=np.array([drive["cmin"]]),
                                  cmax=np.array([drive["cmax_per_ms"]]),
                                  r=np.array([drive["r_per_mV"]]), midpoint=np.array([midpoint])),
                              integrator=integrators.HeunDeterministic(dt=dt),
                              monitors=(monitors.Raw(),), initial_conditions=history).configure()
    start_step = sim.current_step
    np.testing.assert_array_equal(sim.current_state, history[-1])
    stride = round(cadence/dt)
    steps = round(duration/dt)
    if stride < 1 or not np.isclose(stride*dt, cadence) or steps % stride:
        raise ValueError("Requested sampling grid is not a multiple of dt")
    result = np.empty((steps//stride, 6, len(labels)))
    time = np.empty(steps//stride)
    for count, ((timestamp, state),) in enumerate(sim(n_steps=steps), 1):
        if count % stride == 0:
            index = count//stride-1
            result[index] = state[:, :, 0]
            time[index] = timestamp-start_step*dt
    np.testing.assert_allclose(time, np.arange(1, len(time)+1)*cadence, atol=1e-9, rtol=0)
    if not np.isfinite(result).all() or not np.isfinite(sim.current_state).all():
        raise ValueError("Nonfinite state")
    return time, result, dict(
        horizon=horizon, start_step=int(start_step), raw_first_ms=float((start_step+1)*dt),
        elapsed_sec=perf_counter()-start, peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        delays_steps=conn.idelays, includes_initial=False)


def controls():
    cfg = CONFIG["controls"]
    errors = {}
    for p in (STANDARD, TVB_DEFAULT):
        t, y, _ = run(np.zeros((1,1)), np.zeros((1,1)), np.array(["alone"]), np.zeros((1,3)),
                      midpoint=p.v0, speed=3, strength=0, dt=1, cadence=1,
                      duration=cfg["isolated_duration_ms"])
        ref = fixed_grid(lambda y: rhs(y,p), np.zeros(6), .001, len(t), "heun")[1:]/UNIT
        error = abs(y[:,:,0]-ref)
        np.testing.assert_allclose(y[:,:,0], ref, rtol=0, atol=cfg["isolated_max_error_mV"])
        errors[str(p.v0)] = error.max(axis=0).tolist()
    w = np.array([[0.,0.],[1.,0.]])
    length = np.array([[0.,0.],[cfg["two_node_length_mm"],0.]])
    kwargs = dict(midpoint=6, speed=cfg["two_node_speed_m_per_s"], dt=cfg["two_node_dt_ms"],
                  cadence=cfg["two_node_dt_ms"], duration=30)
    def two(strength, perturb):
        return run(w,length,np.array(["sender","receiver"]),np.zeros((2,3)),
                   strength=strength,perturb_node=perturb,**kwargs)

    time, baseline, timing = two(1,None)
    _, from_sender, _ = two(1,0)
    _, from_receiver, _ = two(1,1)
    _, disabled, _ = two(0,0)
    independent = fixed_grid(lambda y: rhs(y,STANDARD), np.array([0,.1,0,0,0,0]),
                             .001,len(time),"heun")[1:]/UNIT
    independent_receiver = fixed_grid(lambda y: rhs(y,STANDARD), np.zeros(6),
                                      .001,len(time),"heun")[1:]/UNIT
    threshold = cfg["two_node_signal_threshold_mV"]
    hit = np.flatnonzero(abs(from_sender[:,1,1]-baseline[:,1,1]) > threshold)
    assert int(timing["delays_steps"][1,0]) == 5
    assert hit.size and time[hit[0]] == 6.0
    np.testing.assert_array_equal(from_receiver[:,:,0],baseline[:,:,0])
    np.testing.assert_allclose(disabled[:,:,0],independent,atol=1e-8,rtol=0)
    np.testing.assert_allclose(disabled[:,:,1],independent_receiver,atol=1e-8,rtol=0)
    return dict(isolated_max_error_by_component=errors, expected_delay_ms=5.3,
                actual_delay_steps=int(timing["delays_steps"][1,0]), first_receiver_sample_ms=float(time[hit[0]]),
                sender_delta_on_receiver_perturbation=0, disabled_agreement=True)
