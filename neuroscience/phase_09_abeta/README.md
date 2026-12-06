# Phase 09 — TVB Jansen–Rit + Aβ42 fibril kinetics

## Purpose

This phase adds a regional, multiscale amyloid aggregation layer to the existing 76-region **The Virtual Brain (TVB)** Jansen–Rit network.

It uses a **one-way coupling**:

1. TVB simulates the 76-region Jansen–Rit network on its millisecond time scale.
2. A dimensionless regional activity index is calculated from the time-averaged Jansen–Rit pyramidal sigmoid output.
3. The activity index modulates the regional supply term for soluble Aβ42 monomer.
4. A separate slow-time kinetic system simulates primary nucleation, fibril elongation, and fibril-surface secondary nucleation in each region.

**Important scientific boundary:** this code does not feed fibril burden back into Jansen–Rit parameters. Aβ fibril mass is not treated as a validated direct cause of changes in neural-mass gain or EEG. The activity-to-monomer-supply relationship is a phenomenological assumption motivated by experimental evidence that synaptic activity regulates interstitial-fluid Aβ; its numerical gain is not fitted to patient or brain-region measurements.

The public TVB 76-region connectome is a demonstration dataset. This is an exploratory computational model, not a validated Alzheimer's disease model, patient-specific simulation, clinical predictor, or measured EEG reconstruction.

## Quick start

Install the repository's pinned Phase 8A environment from the repository root:

~~~bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r neuroscience/phase_08a/requirements.txt
python -m pip check
~~~

Run the Aβ kinetic unit tests (these do not require TVB):

~~~bash
cd neuroscience/phase_09_abeta
python -m unittest -v test_abeta_kinetics.py
~~~

Run the full TVB-to-Aβ simulation and make its figures:

~~~bash
python simulate.py results
python figures.py results
~~~

The full simulation requires the pinned `tvb-library` and `tvb-data` packages. Run on macOS or Linux; the existing regional TVB runner imports the Unix `resource` module, so Windows users should use WSL 2 with Ubuntu.

## Model coupling

### Neural activity index from Jansen–Rit

The Phase 8A runner supplies the TVB Jansen–Rit model and public 76-region connectivity. For region \(i\), define the model output:

\[
v_i(t)=y_{1,i}(t)-y_{2,i}(t)
\]

The activity proxy is the normalized pyramidal sigmoid:

\[
a_i = \left\langle
\frac{1}{1+\exp[-r(v_i(t)-v_0)]}
\right\rangle_{t\in\text{retained window}}
\]

where the brackets denote the time average after the configured 4-second burn-in. Thus \(a_i\) is dimensionless and lies in [0, 1]. It is not a directly measured firing rate.

### Aβ42 aggregation reactions

For each region, the kinetic state is:

- \(m\): soluble Aβ42 monomer concentration (M).
- \(M\): aggregated Aβ42 mass concentration expressed in monomer equivalents (M).
- \(P_n\): concentration of fibrils born through primary nucleation (M).
- \(P_2\): concentration of fibrils born through surface-catalyzed secondary nucleation (M).

The process rates are:

\[
J_n=k_n m^{n_c}
\]

\[
J_2=k_2 m^{n_2}M
\]

\[
J_+=2k_+m(P_n+P_2)
\]

Primary nucleation creates the first fibril seeds. Elongation adds soluble monomers at fibril ends. Secondary nucleation creates new growth-competent fibrils catalytically on existing fibril surfaces, so it depends on both monomer concentration and existing fibril mass.

The implemented mass-balanced system is:

\[
\frac{dP_n}{dt}=J_n, \qquad
\frac{dP_2}{dt}=J_2
\]

\[
\frac{dM}{dt}=J_+ + n_cJ_n+n_2J_2
\]

\[
\frac{dm}{dt}=q_i-k_{clear}m-\frac{dM}{dt}
\]

The \(n_cJ_n\) and \(n_2J_2\) terms count monomers incorporated into new nuclei, keeping the monomer-plus-aggregate mass balance explicit. Fragmentation and fibril removal are omitted.

### Activity-dependent monomer supply

The supply term is:

\[
q_i=k_{clear}m_0(1+\gamma a_i)
\]

where \(m_0\) is the nominal no-aggregation monomer target, \(k_{clear}=\ln(2)/t_{1/2}\), and \(\gamma\) is an exploratory activity-supply gain.

This equation is an intentionally simple bridge between the fast neural and slow molecular systems. Experimental work supports a qualitative relationship between synaptic activity and interstitial-fluid Aβ levels, but this particular linear mapping, its gain, and the assumed clearance half-life are not calibrated biological laws.

## Parameter choices and interpretation

All molecular concentrations are integrated internally in mol/L and seconds. Results are converted to micromolar (µM) for readability.

| Parameter | Default | Interpretation |
|---|---:|---|
| Aβ42 initial monomer | 4 µM | In-vitro reference concentration, not a claimed human-brain concentration |
| \(n_c\) | 2 | Primary-nucleation reaction order |
| \(n_2\) | 2 | Secondary-nucleation reaction order |
| \(k_n\) | 0.3 M⁻¹s⁻¹ | Reference primary-nucleation parameter |
| \(k_2\) | 10⁴ M⁻²s⁻¹ | Secondary-nucleation parameter for the rate-law convention implemented here |
| \(k_+\) | 3 × 10⁶ M⁻¹s⁻¹ | Reference elongation parameter |
| Monomer clearance half-life | 12 h | Explicit exploratory assumption |
| Activity-supply gain \(\gamma\) | 0.5 | Explicit exploratory assumption |
| Aβ simulation duration | 24 h | Slow kinetic window |
| Aβ output interval | 0.25 h | Saved kinetic output interval |
| Secondary-nucleation sensitivity | 0×, 1×, 10×, 100× | Tests sensitivity to the surface-catalyzed rate |

The kinetic reference values are associated with Aβ42 in-vitro aggregation experiments under controlled buffer conditions, not living human-brain conditions. The primary-nucleation value is 3 × 10⁻⁴ M⁻¹s⁻¹ in the Cohen et al. 2013 reference parameter set. An earlier prototype used 0.3 M⁻¹s⁻¹, 1,000 times larger; results from that earlier parameterization are superseded and should not be used as the reference run. Rate-constant units and concentration conventions differ across papers and kinetic formulations; this implementation explicitly defines \(J_2=k_2m^2M\), so its \(k_2\) has units M⁻²s⁻¹. Confirm the original fitting convention before comparing constants across publications.

The 0× case disables secondary nucleation. The 1× case is the reference parameter set. The 10× and 100× cases are sensitivity experiments only; they are not estimates of disease severity or measured biological scenarios. An additional control holds the monomer source spatially uniform (\(\gamma=0\)) to isolate the modeled role of regional TVB activity.

## Output files

The simulation creates the following local files in the selected output folder:

| File | Contents |
|---|---|
| `abeta_network_timeseries.npz` | Saved 24-hour regional trajectories for monomer, fibril mass, primary-born fibrils, secondary-born fibrils, and reaction fluxes |
| `regional_summary.csv` | One row per region and scenario, including TVB activity proxy and final Aβ state |
| `summary.json` | TVB run metadata, dataset hash, configuration hash, parameter values, scenario summaries, and model limitations |
| `abeta_dynamics.png` | Molecular kinetics and region-level output summaries generated by `figures.py` |
| `brain_network.png` | Three projections of the actual 76 TVB region centroids; node colour represents modeled fibril mass |

The NPZ file stores a `time_hours` vector, `labels`, the TVB `region_centres` coordinates, and normalized structural weights in the exact ordering returned by TVB's public connectivity dataset. The `brain_network.png` figure displays the 76 region centroids and the strongest 10% of nonzero structural edges. It is a region-centroid connectome view, not a cortical surface rendering. Each scenario has a name such as `k2_x1_activity` or `k2_x1_uniform_activity`.

Generated results are local and should not be committed unless you specifically intend to version a result bundle. The repository's root `.gitignore` excludes `**/results/`.

## Verification and reproducibility

The Aβ tests check:

- Monomer-plus-fibril mass balance against source and monomer clearance.
- Zero secondary-born fibrils when \(k_2=0\).
- Positive secondary-nucleation activity when \(k_2>0\).
- Greater secondary-born fibril concentration when the secondary-nucleation multiplier is increased.
- The activity-dependent source-term relationship and input validation.

These tests exercise the kinetic code independently of TVB. The full run additionally checks the existing TVB connectivity asset hash and uses the same Phase 8A network runner, Jansen–Rit model, deterministic Heun integrator, and delay-aware public connectome.

For an exact record, retain `summary.json`, `regional_summary.csv`, the NPZ output, the figure, Python / package versions, OS, and commit SHA. A different TVB package, connectome, or parameter file is a different simulation and should be reported as such.

## Scientific limitations

1. **Not a clinical model.** The 76-region TVB connectivity is a public demo network, not an individual anatomical connectome or a validated Alzheimer's network.
2. **Not calibrated to human brain Aβ.** The aggregation constants derive from in-vitro Aβ42 kinetic studies. The 4 µM starting concentration is an experimental reference, not a claim about interstitial-fluid Aβ in vivo.
3. **One-way coupling only.** Neural activity changes the monomer supply term. Amyloid burden does not modify Jansen–Rit parameters in this implementation.
4. **Simplified molecular species.** Soluble oligomer conformations, oligomer toxicity, fibril polymorphs, fragmentation, transport between regions, plaque compaction, clearance of fibrils, tau, glia, and vascular processes are outside the model.
5. **Simplified activity link.** The activity-to-source relationship is linear and its gain is a sensitivity parameter. The TVB sigmoid index is not directly measured neuronal firing or synaptic release.
6. **Numerical outputs are not biological conclusions.** The sensitivity scenarios show behavior of the stated equations under chosen assumptions; they do not establish disease mechanisms, progression rates, or treatment outcomes.

## Selected references

- Linse, S. (2017). *Monomer-dependent secondary nucleation in amyloid formation*. Biophysical Reviews. [DOI: 10.1007/s12551-017-0289-z](https://doi.org/10.1007/s12551-017-0289-z).
- Cirrito, J. R. et al. (2005). *Synaptic Activity Regulates Interstitial Fluid Amyloid-β Levels In Vivo*. Neuron. [DOI: 10.1016/j.neuron.2005.10.028](https://doi.org/10.1016/j.neuron.2005.10.028).
- Thacker, D. et al. (2023). *Direct observation of secondary nucleation along the fibril surface of the amyloid β 42 peptide*. PNAS. [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10288637/).
- TVB documentation: [Jansen–Rit model](https://docs.thevirtualbrain.org/api/tvb.simulator.models.html).
- Jansen, B. H. & Rit, V. G. (1995). *Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns*. Biological Cybernetics. [DOI: 10.1007/BF00199471](https://doi.org/10.1007/BF00199471).



## Brain-network diagram: how to read it

The `brain_network.png` output uses the region-centre coordinates packaged with the same public TVB connectivity dataset used by the simulation. Each dot is one of the 76 model regions; each line is one of the stronger structural connections retained for a readable figure. The dot colour represents the model's final regional fibril-mass value in the reference-`k₂` scenario. The three panels are orthogonal projections of the centroid coordinates.

This is not a true 3D cortical surface, MRI, PET scan, or plaque image. The TVB dataset's centroid coordinates and connectome describe a coarse region-level network. TVB documentation explains that region centres are individual points, whereas a cortical surface is a separate mesh object.
