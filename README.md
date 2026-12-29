# MBE Lab: directed brain connectivity in surgeons

**Mind, Brain, and Education (MBE) Lab** (Dr. Mason Borzin)  
**Researcher:** Vinh Pham

This project asks whether Transfer Entropy (TE), a nonlinear measure of how one signal helps predict another, adds
anything to linear Granger Causality (GC) for fNIRS, and whether either can tell expert from novice surgeons. It uses
the open [ASTaUND](https://doi.org/10.1038/s41597-023-02603-3) dataset and measures 20 directed connections between
five brain regions.

## Where things stand (December 2026)

- Preprocessing (Stages A to C) and the GC baseline (Stage D) are finished and stable.
- None of the GC or TE methods tried so far separates experts from novices reliably on the 13 surgeons.
- On simulated data with known connections, GC recovers most of them. The current TE versions, including Phase 4, are
  close to chance, so their real-data maps should not be interpreted yet.
- Next: repair TE and test it on new simulations before returning to real data. TE will use the signed HbO signal at
  about 2 Hz instead of its amplitude envelope. New code goes in `mbe/`.

The April 29, 2026 report is still useful for the math and for Stages A to D. Its TE conclusions are out of date.

## Where to look

| Folder | What it is | Status |
|---|---|---|
| `mbe/` | All new work. Start here. | **Current** |
| `code/stage_a_raw_qa/`, `stage_b_preprocessing/`, `stage_c_validation/` | Signal checks, preprocessing, validation | Stable, in use |
| `code/stage_d_granger/` | Linear GC | Stable, in use |
| `code/stage_e_transfer_entropy/phase_4/` | Amplitude TE (Neural Gas on the Hilbert envelope) | Frozen, kept for comparison |
| `code/stage_e_transfer_entropy/phase_1/`, `phase_2/`, `phase_3/` | Phase-based TE | Abandoned. Ignore, but do not move: later code still loads some of these files |
| `code/audit/` | One-time preprocessing checks | Reference |
| `scripts/Stage */` | Shell commands that run each stage | In use |
| `scripts/task_progress/` | Complete-trial averaging study (November 21, 2026) | Frozen, latest full comparison |
| `scripts/real_data_te/`, `simulation/`, `injection/`, `group_discrimination/`, `cp_conditioner/`, `te_plots/` | Real-data, simulation and group-classification studies, and their figures | Frozen |
| Loose `scripts/*.py` files | TE diagnostics and candidate methods the frozen studies depend on | Frozen. Ignore unless rerunning those studies |
| `pace/` | PACE cluster jobs. Submit from the project root: `sbatch pace/<job>.sh` | In use |
| `matlab_references/` | Homer3 and GCCA scripts used to check the Python versions | Reference |
| `data/`, `outputs/` | Recordings and results, not in git | |

"Phases 1 to 4" are successive versions of TE. They are not preprocessing steps.

**Frozen** means please do not edit. The November 21 study recorded a fingerprint of `config.yaml` and the code it ran
with, and will not resume if either changes.

The state before this cleanup is tagged `pre-refactor-2026-12-28`. To see a removed file:
`git show pre-refactor-2026-12-28:<path>`.

## How the pipeline fits together

```
Stage A  signal checks    SNR and motion; nothing is removed here
Stage B  preprocessing    intensity, optical density, 0.01-0.5 Hz filter, motion correction, HbO/HbR, short-channel regression
Stage C  validation       hemodynamic response and contrast-to-noise checks
Stage D  GC               VAR(20), 0.01-0.07 Hz, 54 s windows
Stage E  TE               Phases 1 to 4, then the candidate methods in scripts/
mbe/                      new TE and foundation-model work
```

Every method returns the same 20 connections, so results can be compared directly.

### Using `mbe/`

| File | Purpose |
|---|---|
| `methods/` | List of connectivity methods. `existing.py` runs the five from the November study by their original code |
| `estimators.py` | Copies of the few older helpers that new methods need |
| `legacy.py` | The only link to the older code; also loads `config.yaml` and stops if the TE settings are missing |
| `provenance.py` | Fingerprints the code behind a run |
| `tests/` | Checks the copies and adapters against the original code and saved results |

```bash
python -m unittest discover -s mbe/tests -t .
```

---

## Dataset

**ASTaUND** (Assessment of Surgical Tasks Using Neuroimaging Dataset) is an open, BIDS-compliant fNIRS collection of surgeons performing laparoscopic FLS tasks ([Kamat et al., 2023](https://doi.org/10.1038/s41597-023-02603-3)).

Four sub-studies live under `data/BIDS/`. **Only Expert–Novice is analyzed.** The other three are on disk and Stage B can process them, but Stages D–E subject lists, ROI maps, and statistics are Expert–Novice only.

| Study | System | Rate | Subjects | Status |
|---|---|---|---|---|
| **Expert–Novice** | TechEn CW6 | 25 Hz (verified; paper text says 20) | 14 recorded; **7 experts + 6 novices analyzed** | Active |
| Learning Curve | TechEn CW6 | 20 Hz in `config.yaml` (not re-verified) | 13 | Not analyzed |
| Short-Term tES | NIRx NIRScout | 7.8125 Hz | 12 | Not analyzed |
| Long-Term tES | NIRx NIRScout | 7.8125 Hz | 21 | Not analyzed |

**Expert–Novice details**

- **Experts:** A1, A2, R7, R8, R9, R11, R12  
- **Novices:** R1–R6  
- **Excluded:** `R10` — trailing zeros on 690 nm channels and anomalous rPCA variance removal (HbO ~87%, HbR ~99%)
- **Task:** the recording files are labeled pattern cutting (`ExpNovPatternCutting`); 5 trials per subject; stimulus 1 = trial start, 2 = trial end
- **Channels:** 25 long + 8 short; wavelengths 690 / 830 nm; PPF 6.4 / 5.8
- **ROIs (5):** LPFC, CPFC, RPFC, LM1, SMA → 5×5 directed matrix → **20 off-diagonal connections**

Connectivity methods (GC and every TE phase) share that 20-element vector so results can be compared without reshaping.

---

## Setup

Python 3.9+ (developed on 3.12).

```bash
cd /path/to/MBE-Lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core stack: NumPy, SciPy, pandas, MNE / MNE-NIRS, scikit-learn, statsmodels, PyYAML, matplotlib, seaborn. Stage E also lists `pyswarms` (Phase 3 weight sweep; optional). Neural-Gas is **not** a pip package — it lives in `code/stage_e_transfer_entropy/utils_te.py`.

**Data.** The recordings are intentionally not versioned. Download the [ASTaUND dataset collection on Figshare](https://springernature.figshare.com/collections/Assessment_of_Surgical_TAsks_Using_Neuroimaging_Dataset_ASTaUND_/6429713) (see the accompanying [Scientific Data paper](https://www.nature.com/articles/s41597-023-02603-3#Sec11)), then place the extracted BIDS recordings at `data/BIDS/Expert-Novice/` (and the other study folders when needed). Confirm the Expert–Novice data are discoverable before running the full pipeline:

```bash
find data/BIDS/Expert-Novice -type f -iname '*.snirf' | head
```

The command should print one or more `.snirf` files. The `data/` tree is gitignored.

**IDTxl** (optional, Phase 2 KSG validation) is vendored under `IDTxl/` and gitignored; follow `docs/IDTXL_EVAL.md` if you need it.

---

## Running the pipeline

```bash
scripts/Stage\ A\ Raw\ QA/run_all.sh
scripts/Stage\ B\ Preprocessing/07_run_full_pipeline.sh
scripts/Stage\ C\ Validation/run_all.sh
scripts/Stage\ D\ Linear\ GC/run_all.sh

# Phase 4 amplitude TE (comparison method)
"scripts/Stage E Transfer Entropy/Phase 4 Multivariate Conditional Amplitude dSTE/run_all.sh"
```

To check an install, run the tests from the project root:

```bash
python -m unittest discover -s mbe/tests -t .
```

The Phase 4 smoke test also runs without the dataset. Test 4 of 5 currently fails with `EC values must be ≥ 0`. Its random input has too few samples for the TE table, so the current code returns `NaN` on purpose, and the older test does not expect that:

```bash
"scripts/Stage E Transfer Entropy/Phase 4 Multivariate Conditional Amplitude dSTE/14_process.sh" --smoke-test
```

Common flags are `--batch`, `--subject A1`, `--overwrite` and `--smoke-test`. `scripts/README.md` lists every command.

---

## Outputs

`outputs/` is gitignored. Naming and a catalog of existing files: **`docs/OUTPUTS.md`**.

Folders already encode stage, cohort (`expert-novice`), method (`phase_4_amplitude_dste`), and artifact class (`visualizations/`, `statistics/`, `group/`, `te_connectivity/`, `ete_*`, `ai_*`). Figure names should say what the plot *is*:

```
{scope}_{measure}_{view}[_{facet}][_Tr{N}][_Win{M}].png
```

Example: `outputs/stage_e_transfer_entropy/expert-novice/phase_4_amplitude_dste/visualizations/group_te_bar_expert_vs_novice.png`

Do not prefix figures with `p4_`, `phase_4_`, or a cohort slug — the parent folders already have those. Data files (`.npz`, the four H1/H0/HIV/normality CSVs) keep a **frozen schema** shared with Stage D on purpose.

---

## Configuration

Edit `config.yaml`, not script constants.

- `datasets.expert_novice` — subject lists, sampling rate, PPF, BIDS paths. R10 is omitted from the Expert list used by Stages D–E.
- `stage_a` / `stage_b` / `stage_c` — QA thresholds, filter, rPCA, HRF/CNR windows.
- `stage_d_granger` — window length (54 s), VAR order (20), GC frequency band.
- `stage_e_transfer_entropy` — per-phase blocks (`phase_1` … `phase_4`) plus `significance_methods` (the GC / Phase 2 / Phase 4 registry for AI and ETE). Comments in-file explain k₀ ceilings, contingency-table sparsity, and surrogate settings.

Provenance for a run is also written next to the arrays (`run_metadata.json`, `*_batch_log.json`). Figure captions should read those files, not assume live `config.yaml` still matches the `.npz` on disk.

---

## Known caveats

- **Sampling rate:** data are 25 Hz, not 20 Hz as in parts of the ASTaUND paper text.
- **R9:** split recording; Stage B `.fif` is 50 Hz; Stages C–E resample to 25 Hz in memory.
- **R10:** excluded from connectivity (see Dataset).
- **R11 / R2:** some ROIs lost to all-bad channels (R11: no LM1/SMA; R2: no SMA). Pairwise GC/TE still runs on remaining ROIs.
- **Stage D GC** uses `[LPFC, CPFC, RPFC, LM1, SMA]`, not the MATLAB reference’s `[LPFC, RPFC, LPMC, RPMC, SMA]` — an anatomical choice from Stage C optode maps, not a bug.
- **Small n (13).** Even a good method may miss a moderate group difference.
- **Hyperparameter sweep:** `hyperparam_sweep_runner.py` rewrites `config.yaml` while it runs, and a finished run saves it without its comments. Restore it with `git checkout -- config.yaml`.
- **Phase TE** is not the scientific claim of this repo anymore.
- **No license file** in the repository. ASTaUND itself is governed by the *Scientific Data* / Figshare terms; this code has not been given a public license.

---

## More documentation

| File | Use it for |
|---|---|
| `scripts/README.md` | Commands and flags |
| `docs/OUTPUTS.md` | What each output file contains, and how outputs are named |
| `docs/TRANSFER_ENTROPY_PROGRESS.md` | Detailed history of TE Phases 1 to 4 |
| `docs/LINEAR_GC_PROGRESS.md` | GC formulas and MATLAB comparison |
| `docs/PROGRESS.md`, `docs/AUDIT_PROGRESS.md`, `docs/reproduced_matlab_comparison.md` | Preprocessing history and checks |
| `docs/Dataset_README.md` | Dataset file names and known bad recordings |
| `CLAUDE.md` | Context for AI coding agents |

## References

- Kamat, A., Eastmond, C., Gao, Y. et al. (2023). Assessment of Surgical Tasks Using Neuroimaging Dataset (ASTaUND). *Sci Data* 10, 699. https://doi.org/10.1038/s41597-023-02603-3
- Wang, Y., & Chen, W. (2020). Effective brain connectivity for fNIRS data analysis based on multi-delays symbolic phase transfer entropy. *J. Neural Eng.* 17, 056024.
- Wang, Y., Chen, C., & Chen, W. (2022). Nonlinear directed information flow estimation for fNIRS brain network analysis based on the modified multivariate transfer entropy. *Biomed. Signal Process. Control* 74, 103422.
- Marschinski, R., & Kantz, H. (2002). Analysing the information flow between financial time series. *Eur. Phys. J. B* 30, 275–281. (ETE definition)
- Geweke, J. (1982). Measurement of linear dependence and feedback between multiple time series. *J. Am. Stat. Assoc.* 77, 304–313.

MATLAB references used for parity live in `matlab_references/` (Homer3 preprocessing, GCCA/bsmart GC).
