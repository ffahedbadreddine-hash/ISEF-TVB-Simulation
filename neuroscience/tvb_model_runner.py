"""Run one built-in TVB model with a reproducible minimal network setup.

This is an execution harness, not a claim that every model has been scientifically
validated with the same parameters. Model-specific parameterization must be supplied
and justified for research use.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
from pathlib import Path

import numpy as np
import tvb
from tvb.simulator import models
from tvb.simulator.simulator import Simulator
from tvb.simulator.lab import connectivity, coupling, integrators, monitors

MODEL_NAMES = [
    "WilsonCowan", "ReducedWongWang", "ReducedWongWangExcInh",
    "DecoBalancedExcInh", "ZerlautAdaptationFirstOrder",
    "ZerlautAdaptationSecondOrder", "MontbrioPazoRoxin", "CoombesByrne",
    "CoombesByrne2D", "GastSchmidtKnosche_SD", "GastSchmidtKnosche_SF",
    "DumontGutkin", "Generic2dOscillator", "Kuramoto", "SupHopf", "Linear",
    "Hopfield", "ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose",
    "Epileptor", "Epileptor2D", "EpileptorRestingState", "EpileptorCodim3",
    "EpileptorCodim3SlowMod", "JansenRit", "ZetterbergJansen",
    "LarterBreakspear", "KIonEx",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--duration-ms", type=float, default=1000.0)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--output", default="tvb-model-results")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "model": args.model,
        "duration_ms": args.duration_ms,
        "dt_ms": args.dt_ms,
        "python": sys.version,
        "platform": platform.platform(),
        "tvb_version": getattr(tvb, "__version__", "not exposed"),
        "status": "failed",
    }

    try:
        model_class = getattr(models, args.model)
        model = model_class()
        conn = connectivity.Connectivity.from_file()
        conn.configure()
        sim = Simulator(
            model=model,
            connectivity=conn,
            coupling=coupling.Linear(a=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=args.dt_ms),
            monitors=(monitors.Raw(period=args.dt_ms),),
        )
        sim.configure()
        samples = []
        times = []
        for time, data in sim(simulation_length=args.duration_ms):
            if data is not None:
                times.append(float(time))
                samples.append(np.asarray(data))
        if not samples:
            raise RuntimeError("TVB completed without producing monitor samples.")
        signal = np.asarray(samples)
        np.savez_compressed(
            out / f"{args.model}.npz",
            time_ms=np.asarray(times),
            state=np.squeeze(signal),
        )
        result.update({
            "status": "success",
            "model_class": f"{model_class.__module__}.{model_class.__name__}",
            "state_variables": list(model.state_variables),
            "state_variable_count": len(model.state_variables),
            "sample_count": len(times),
            "output_shape": list(signal.shape),
            "output_file": f"{args.model}.npz",
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        (out / f"{args.model}-error.txt").write_text(result["traceback"], encoding="utf-8")
    (out / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
