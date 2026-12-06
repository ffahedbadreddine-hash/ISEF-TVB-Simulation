# ISEF TVB Simulation

A reproducible research-code workspace for two deterministic **The Virtual Brain (TVB)** / Jansen–Rit neural-mass benchmarks:

- **Phase 7B — single neural mass:** checks an independent Jansen–Rit implementation against TVB, evaluates integration accuracy, and generates waveform / spectral summaries.
- **Phase 8A — 76-region network:** runs a deterministic regional network using TVB's public 76-region demonstration connectivity, with physical tract-length delays, then evaluates regional dynamics and step-size sensitivity.
- **Phase 09 — Aβ42 extension:** links regional Jansen–Rit activity to a slow-time Aβ42 monomer-supply model with primary nucleation, fibril elongation, and fibril-surface secondary nucleation.

This repository is a numerical simulation and reproducibility project. The configurations are **generic mathematical benchmarks**, not validated healthy, Alzheimer's disease, patient-specific, EEG, or therapeutic models. The reported outputs do not establish a biological or clinical effect.

## Repository map

~~~text
.
├── README.md
├── SOURCE_PROVENANCE.md
├── .gitignore
└── neuroscience/
    ├── phase_07b/
    │   ├── benchmark.py
    │   ├── figures.py
    │   ├── requirements.txt
    │   └── test_benchmark.py
    ├── phase_08a/
    │   ├── CONFIG.json
    │   ├── analyze.py
    │   ├── figures.py
    │   ├── network.py
    │   ├── requirements.txt
    │   └── test_phase_08a.py
    └── phase_09_abeta/
        ├── CONFIG.json
        ├── README.md
        ├── abeta_kinetics.py
        ├── simulate.py
        ├── figures.py
        └── test_abeta_kinetics.py
~~~

Generated result folders are intentionally excluded from Git. The regional network stores full arrays locally because they are large; they are not committed to this repository.

## 1. Environment and installation

### Supported environment

The source benchmark was recorded with **Python 3.14.6 on macOS arm64**. Linux is also the intended platform. The regional runner imports Python's Unix-specific resource module, so on Windows use **WSL 2 with Ubuntu**, not native Windows Python.

The package versions are pinned in the requirements files. The Phase 8A requirements include the packages required by both phases and additionally install TVB's public demonstration data.

### Clone and install

Run these commands in a terminal:

~~~bash
git clone https://github.com/ffahedbadreddine-hash/ISEF-TVB-Simulation.git
cd ISEF-TVB-Simulation

python3.14 --version
python3.14 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r neuroscience/phase_08a/requirements.txt
python -m pip check
~~~

The version check should report Python 3.14.x; the exact recorded version is 3.14.6. If your system names the interpreter differently, first verify that it is Python 3.14 before creating the environment. Do not silently replace pinned packages or Python versions. Record any unavoidable environment difference as part of the reproduction log.

To activate the environment in a later terminal session:

~~~bash
cd ISEF-TVB-Simulation
source .venv/bin/activate
~~~

To capture the installed environment for your lab notes:

~~~bash
python --version
python -m pip freeze > environment-freeze.txt
python -m pip check
~~~

Do not commit virtual environments, caches, or generated simulation outputs.

## 2. What the simulations represent

### Jansen–Rit neural mass

The Jansen–Rit model is a population-level model of interacting excitatory and inhibitory neural populations. It has six state variables, represented in the code as y0 through y5. In the model implementation, y0, y1, and y2 are synaptic-potential state variables; y3, y4, and y5 are their corresponding rates of change.

The primary observable used in both phases is:

~~~python
output_mV = y1 - y2
~~~

This is a model-level postsynaptic-potential proxy. It is **not** a scalp EEG signal or a direct measurement from a real brain.

### Phase 7B: isolated neural mass

Phase 7B implements the model equations independently in Python and compares them with TVB's Jansen–Rit implementation. It also checks analytic filter behavior, known spectral peaks, and numerical integration convergence.

Two sigmoid midpoint settings are evaluated:

- **6.0 mV:** the project's standard benchmark midpoint.
- **5.52 mV:** the midpoint used by TVB's default Jansen–Rit model configuration in this benchmark.

The comparison is an implementation and numerical verification exercise, not evidence that either setting corresponds to a particular person, disease state, or biological condition.

### Phase 8A: 76-region network

Phase 8A couples 76 Jansen–Rit neural masses using TVB's public demonstration connectivity. Structural weights are normalized by one global divisor: the maximum raw incoming row sum. Physical tract lengths are converted to conduction delays using the configured conduction speed. The code preserves the diagonal and the original region order.

The simulation is deterministic: it uses zero initial history over the full delay horizon and does not add stochastic drive or an external stimulus. The output is sampled every 4 ms. Analysis excludes the initial 4 seconds and uses the subsequent time window.

## 3. Run Phase 7B — single-region benchmark

From the repository root, with the virtual environment activated:

~~~bash
cd neuroscience/phase_07b

# Run the unit and numerical verification tests.
python -m unittest -v

# Generate the benchmark time series and summary.
python benchmark.py results

# Generate the figure from those results.
python figures.py results

cd ../..
~~~

The benchmark writes:

| Output | Contents |
| --- | --- |
| neuroscience/phase_07b/results/summary.json | Parameters, package versions, TVB source hash, spectral summaries, TVB comparison, and integration-convergence metrics |
| neuroscience/phase_07b/results/reference_timeseries.csv.gz | Compressed time series for the six states and y1 − y2 observable in both midpoint cases |
| neuroscience/phase_07b/results/spectra.png | Waveform, power spectral density, and fixed-step convergence plots |

The tests validate the independent equations against analytic cases, validate a known spectral peak and PSD density, compare derivatives and trajectories with TVB's pinned implementation, and check RK4 convergence. The replay test is skipped unless its environment variable is set; see Section 6.

## 4. Run Phase 8A — 76-region network benchmark

Run this phase after installing the Phase 8A requirements. From the repository root:

~~~bash
cd neuroscience/phase_08a

# Runs isolated and two-node controls, then all six network simulations.
python analyze.py results full_output

# Generate input, dynamics, and numerical-sensitivity figures.
python figures.py results full_output

# Run the tests. These expect the results produced above.
python -m unittest -v

cd ../..
~~~

The analysis runs controls before the six full regional simulations. It writes results locally:

| Output | Contents |
| --- | --- |
| results/summary.json | Configuration hash, package and TVB-source hashes, asset hash, region order, per-run metrics, and convergence diagnostics |
| results/regional_summary.npz | Compact regional summaries, spectra, functional-connectivity matrices, labels, and short waveform excerpts |
| results/performance.json | Platform, Python version, runtime, and process peak-RSS readings |
| results/input_matrices.png | Structural-weight and physical-delay matrices |
| results/regional_dynamics.png | Example regional traces, regional spectra, and Pearson-correlation matrices |
| results/step_sensitivity.png | Numerical sensitivity comparisons |

The full simulation arrays are written to the separate full_output folder, one compressed NPZ file for each midpoint / step-size combination. Each file contains:

- time_ms — saved timestamps in milliseconds.
- states — an array with shape 6000 × 6 × 76 (time × state variable × region).
- output_mV — y1 − y2 for each saved time and region.
- labels — the 76 region labels in the exact dataset order.

There are two midpoint settings and three integration steps (1.0, 0.5, and 0.25 ms), so six full-output arrays are produced. The original runs used roughly 137 MiB for the six arrays; leave additional room for the Python environment and plots.

**Important:** run figures.py after analyze.py, and run the Phase 8A tests only after the baseline results exist. The test suite reads the local results folder.

## Phase 09 — Aβ42 aggregation extension

Phase 09 connects the existing TVB Jansen–Rit network to a slow-time regional Aβ42 kinetic model. Read [the full Phase 09 guide](neuroscience/phase_09_abeta/README.md) before interpreting outputs.

~~~bash
cd neuroscience/phase_09_abeta
python -m unittest -v test_abeta_kinetics.py
python simulate.py results
python figures.py results
~~~

The simulation first runs the 76-region TVB model, derives a normalized regional activity index from the Jansen–Rit pyramidal sigmoid, and then uses that index to modulate an Aβ monomer-supply term. The molecular model includes primary nucleation, elongation, and fibril-surface secondary nucleation over a separate 24-hour time window. It evaluates secondary-nucleation multipliers of 0×, 1×, 10×, and 100× plus a uniform-activity control. The output includes `brain_network.png`, a projection of the real TVB region centroids and structural connections, coloured by modeled Aβ fibril mass.

This is a **one-way, exploratory multiscale model**. Fibril mass is not fed back into Jansen–Rit parameters. The in-vitro aggregation reference parameters, assumed monomer clearance, activity-to-supply gain, and public demonstration connectome are not calibrated to human brain tissue or an Alzheimer's cohort. See the Phase 09 guide for equations, assumptions, tests, and limitations. A GitHub Actions workflow is included to run this phase and retain its result bundle as an artifact.

## 5. Configuration and analysis definitions

The Phase 8A simulation settings are centralized in neuroscience/phase_08a/CONFIG.json. The single-region constants and fixed analysis conventions are defined in neuroscience/phase_07b/benchmark.py.

| Setting | Benchmark configuration |
| --- | --- |
| Neural-mass model | Jansen–Rit |
| Network size | 76 regions |
| Excitatory gain A | 3.25 mV |
| Inhibitory gain B | 22 mV |
| Response rates a and b | 0.1/ms and 0.05/ms in Phase 8A |
| Sigmoid midpoint | 6.0 mV or 5.52 mV |
| Sigmoid slope r | 0.56 per mV |
| Maximum sigmoid rate | 0.0025 per ms |
| Global coupling strength | 1.0 |
| Conduction speed | 3 m/s |
| Integrator | Deterministic Heun |
| Network integration steps | 1.0, 0.5, and 0.25 ms |
| Duration | 24,000 ms |
| Saved interval | 4 ms (250 Hz) |
| Discarded initial interval | 4,000 ms |
| Coupling history | Zero over the full quantized delay horizon |
| External stochastic drive | None |
| External stimulus | None |

### Metrics

- **Power spectral density (PSD):** estimated with Welch's method, a Hann window, 8-second segments, and 50% overlap. The analyzed frequency band is 1–45 Hz.
- **Regional peak frequency:** the frequency of the maximum PSD within that band for each regional time series.
- **Functional connectivity (FC):** Pearson correlation between regional output time series. It is a statistical relationship between simulated signals, not the structural connection matrix.
- **Phase order / synchrony:** the mean magnitude of the across-region average phase vector after band-pass filtering the regional outputs from 4–20 Hz.
- **Step-size sensitivity:** compares the 1.0 ms and 0.5 ms simulations with the 0.25 ms simulation. Diagnostics include trajectory error over a 1-second window, median absolute FC difference, median relative PSD error, and median peak-frequency shift.

A stable-looking plot or similar peak frequencies do not by themselves demonstrate numerical convergence. Interpret the full set of diagnostics in summary.json.

## 6. Optional replay / reproducibility checks

Replay creates a second run in a different output folder and compares the generated artifacts against the first run. Keep the original results folder intact.

### Phase 7B replay

From neuroscience/phase_07b:

~~~bash
python benchmark.py replay
python figures.py replay
PHASE07B_REPLAY="$PWD/replay" python -m unittest -v
~~~

### Phase 8A replay

From neuroscience/phase_08a:

~~~bash
python analyze.py replay replay_full
python figures.py replay replay_full

PHASE08A_REPLAY="$PWD/replay" \
PHASE08A_REPLAY_FULL="$PWD/replay_full" \
python -m unittest -v
~~~

These checks compare a replay with the first run on the same environment; they do not compare against private historical artifacts. Exact file-byte equality may depend on platform, numerical libraries, and plotting dependencies.

## 7. Historical reference values

The public source instructions recorded the following preliminary Phase 7B and Phase 8A values. They are **historical reference values**, not results generated or independently verified by the act of copying this repository. Your own run's summary files are the primary record of what your environment produced.

### Phase 7B

| Case | Historical spectral peak |
| --- | ---: |
| 6.0 mV midpoint | 11.00 Hz |
| 5.52 mV midpoint | 6.75 Hz |

In the recorded 1 ms Heun comparison with TVB, maximum projected differences were approximately 2.98 × 10⁻¹³ mV and 3.60 × 10⁻¹² mV for the respective cases. These are numerical agreement figures, not biological accuracy measures.

### Phase 8A at 0.25 ms

| Metric | 6.0 mV midpoint | 5.52 mV midpoint |
| --- | ---: | ---: |
| Regional peak range | 10.875–11.000 Hz | 6.750–7.250 Hz |
| Median regional SD | 1.042 model mV | 3.231 model mV |
| Mean off-diagonal FC | 0.169 | −0.0003 |
| Mean phase order | 0.347 | 0.203 |

The recorded 6.0 mV case passed the four predefined aggregate diagnostics comparing the 0.5 ms and 0.25 ms settings. The 5.52 mV case did not pass the recorded spectral and functional-connectivity thresholds (median relative PSD error 0.11393; median absolute FC difference 0.07319). This does not establish a disease effect or show that every individual FC edge has converged.

## 8. Troubleshooting

**The tvb_data module or connectivity asset cannot be found.**  
Activate the virtual environment and install the Phase 8A requirements file. Phase 8A needs both tvb-library and tvb-data. Confirm the active interpreter with python --version and the packages with python -m pip show tvb-library tvb-data.

**The connectivity asset hash check fails.**  
Do not bypass the check or edit ASSET_HASH to make the run proceed. Confirm that the pinned package versions are installed, then reinstall the pinned requirements in a clean environment. The check protects against silently changing the public dataset input.

**The regional script fails importing resource.**  
Use macOS or Linux, or run the project inside WSL 2 with Ubuntu. The regional benchmark uses resource to record peak process memory.

**A figure script reports that a file is missing.**  
Run the corresponding analysis command first. For Phase 7B, run benchmark.py results before figures.py results. For Phase 8A, run analyze.py results full_output before figures.py results full_output.

**The Phase 8A artifact test fails or cannot find results.**  
Run the baseline analysis and figure commands from the Phase 8A directory. Do not run the test against an empty or partial results folder.

**A numerical result differs from a historical value.**  
Record the OS, architecture, Python version, package versions, and the generated summary.json. Check that the pinned package versions and TVB asset hash match. Do not modify parameters merely to force agreement with a historical number.

**Installation fails because a pinned wheel is unavailable.**  
Do not silently upgrade or downgrade packages. Capture the full error, Python version, and platform. A changed dependency set is a separate reproduction environment and must be documented as such.

## 9. Execution checklist for an AI coding agent

An AI assistant with access to a terminal and this repository can use the following runbook. It is intentionally explicit so the experiment is reproducible and project files are not changed accidentally.

1. Inspect the repository root and read this README, SOURCE_PROVENANCE.md, both requirements files, Phase 8A CONFIG.json, and the simulation / test scripts.
2. Check the operating system and Python version. Use Python 3.14 and an isolated virtual environment. If the required interpreter or pinned dependencies are unavailable, stop and report the exact blocker rather than silently substituting versions.
3. Install the pinned environment using the Phase 8A requirements file and run python -m pip check.
4. From neuroscience/phase_07b, run the unit tests, then benchmark.py results, then figures.py results. Inspect summary.json and confirm the figure and compressed time series exist.
5. From neuroscience/phase_08a, run analyze.py results full_output, then figures.py results full_output, then the unit tests. Inspect summary.json, performance.json, regional_summary.npz, the three figures, and all six full-output arrays.
6. Report the exact commands, OS / architecture, Python and package versions, test outcomes, runtime, and paths of generated files. Distinguish values produced by the current run from historical reference values in this README.
7. Do not change the model, configuration, dependency pins, random / initial conditions, analysis window, region order, or asset hash during a baseline reproduction. If an experiment requires a change, make it separately, state the hypothesis, change one factor at a time, preserve the baseline outputs, and rerun the relevant tests and convergence checks.
8. Do not describe the outputs as patient data, measured EEG, a validated Alzheimer's model, an inhibitor simulation, a treatment result, or a biological prediction. The current repository does not implement those claims.

## 10. Provenance, citations, and scientific limitations

The project code was copied from the public instruction repository at https://github.com/advik09-beep/ISEF-TVB-Instructions. See SOURCE_PROVENANCE.md for original source snapshot information and original Git blob hashes. The public TVB libraries and demonstration connectivity are installed from their pinned packages rather than redistributed here.

Useful primary references:

- [The Virtual Brain documentation](https://docs.thevirtualbrain.org/)
- [TVB library 2.10.0 on PyPI](https://pypi.org/project/tvb-library/2.10.0/)
- [TVB data 3.0.0 on PyPI](https://pypi.org/project/tvb-data/3.0.0/)
- Jansen and Rit (1995), *Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns*, [Biological Cybernetics](https://doi.org/10.1007/BF00199471).
- Sanz-Leon et al. (2013), *The Virtual Brain: a simulator of primate brain network dynamics*, [Frontiers in Neuroinformatics](https://doi.org/10.3389/fninf.2013.00010).

The current project models generic neural-mass dynamics and deterministic network coupling. A future amyloid-to-neural model would require evidence-based links from molecular processes to neural parameters and a suitable observation model before simulated regional activity could be related to scalp EEG. Those links are not implemented here. There is no therapeutic inhibitor in these simulations.

The source instructions disclose substantial Codex assistance in development. Preserve accurate records of human contributions and AI assistance, and confirm applicable ISEF / school / sponsor attribution and disclosure requirements before submitting or presenting results.
