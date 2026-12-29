# CLAUDE.md — Project Context for AI Agents

This file gives any new agent session the full context of the project without
needing it re-explained. Read this first before touching code in this repo.

---

## 1. Who / What / Why

**Lab:** Mind, Brain, and Education (MBE) Lab, under Dr. Mason Borzin.
**Researcher:** Vinh Pham.
**Dataset:** ASTaUND (Assessment of Surgical Tasks Using Neuroimaging Dataset) —
open-source, BIDS-compliant fNIRS dataset of surgeons performing laparoscopic
FLS pegboard-transfer tasks. This project uses the **Expert-Novice** cohort
(7 experts, 6 novices analyzed; subject `R10` excluded for data-quality reasons
— trailing zeros, anomalous rPCA variance removal). Three other ASTaUND
sub-studies (`Learning_Curve`, `Short-Term_tES`, `Long-Term_tES`) exist in
`data/BIDS/` but are **not yet analyzed**; all current work is Expert-Novice only.

**Research question:** Can Transfer Entropy (TE), an information-theoretic,
non-linear, model-free measure of directed connectivity, serve as a viable
complement/alternative to Granger Causality (GC) for fNIRS brain connectivity,
and can it distinguish expert vs. novice surgeons across 5 ROIs (LPFC, CPFC,
RPFC, LM1, SMA covering PFC, M1, SMA)?

**A full written report exists** at the repo root (uploaded separately as a PDF,
"MBE Lab S26 Final Report", dated **April 29, 2026**). It documents the
project through the end of the **bivariate/multivariate phase-based dSPTE**
work and is a great methods reference (math, formulas, literature review,
Stage A–D details) — **but its Transfer Entropy conclusions are now
superseded** by the pivot described in Section 3 below. Treat the report as
historical/methodological background, not as the current state of results.

---

## 2. Pipeline Architecture (Stages A–E)

**New work goes in `mbe/`.** It reaches older code only through `mbe/legacy.py`.
`mbe/methods/` lists the connectivity methods, `mbe/tests/` checks them against
the original code and saved results, and `mbe/provenance.py` fingerprints a run.
Tests: `python -m unittest discover -s mbe/tests -t .` from the project root.
PACE jobs are in `pace/` and are submitted from the project root.

**Do not edit or move files in `code/` or `scripts/` that the November 21, 2026
study used**, or `config.yaml`: it checks their hashes. Do not add
`code/__init__.py`. The tag `pre-refactor-2026-12-28` holds the state before the
December 2026 cleanup.

The older codebase is organized as a linear staged pipeline under `code/`, each stage
consuming the previous stage's output. `config.yaml` is the single source of
truth for all parameters — scripts should read from it rather than hardcoding
values. `docs/` contains one detailed progress/PRD markdown per major stage.

| Stage | Folder | Purpose | Progress doc |
|---|---|---|---|
| A | `code/stage_a_raw_qa/` | Raw signal QA (SNR, motion ratio, exclusion lists) — no exclusions applied yet, just documentation | `docs/AUDIT_PROGRESS.md`, `docs/PROGRESS.md` |
| B | `code/stage_b_preprocessing/` | Intensity→OD, bandpass filter, rPCA motion correction, modified Beer-Lambert Law, short-channel OLS regression → HbO/HbR | `docs/PROGRESS.md`, `docs/reproduced_matlab_comparison.md` |
| C | `code/stage_c_validation/` | HRF extraction, CNR, statistical validation of preprocessing quality | `docs/PROGRESS.md` |
| D | `code/stage_d_granger/` | Linear Granger Causality baseline: VAR(20) model → frequency-domain GW causality → 5×5 directed connectivity matrix | `docs/LINEAR_GC_PROGRESS.md` |
| E | `code/stage_e_transfer_entropy/` | Transfer Entropy pipeline (multiple phases — see Section 3) | `docs/TRANSFER_ENTROPY_PROGRESS.md` (**the most detailed, most current doc — read this for anything TE-related**) |

Stages A–D are essentially **complete and stable**. Stage E (Transfer Entropy)
is the active area of work and has gone through several methodological
generations, described next.

---

## 3. Stage E — Transfer Entropy: the Methodological Story (READ THIS)

Stage E's design has evolved significantly. Understanding *why* it evolved is
more important than any single phase's code.

### Phase 1 — Bivariate dSPTE (phase-based)
Implements Wang & Chen (2020) delay Symbolic Phase Transfer Entropy: Hilbert
phase extraction → time-delay embedding → Neural Gas (NG) vector quantization
→ symbolic TE. Found two problems: (1) Novice TE > Expert TE on **all 20**
directed connections (suspicious — no directional structure), and (2) lag
profiles were flat/monotonically rising instead of showing a physiological
peak at 2–8s delay. Root cause: broadband HbO Hilbert phase is quasi-uniformly
distributed in phase space, so it carries little true coupling information —
it's dominated by cardiac/respiratory noise and shared background
synchronization.

### Phase 2 — Multivariate dSPTE (phase, conditioned)
Conditioned each bivariate calculation on the remaining 3 ROIs (PCA-compressed
to manage the curse of dimensionality in the contingency table) to strip out
shared noise. This reduced mean TE by ~45% and fixed the lag profile for some
connections (e.g., LPFC→LM1 showed a clean peak at δ≈2.76s), confirming
conditioning suppresses indirect/shared-noise connections. But most
connections still showed flat, uninformative lag profiles, and 17/20
connections remained Novice > Expert.

### Phase 3 — Bimodal dSPTE (phase + amplitude weighted fusion)
Added a Hilbert **amplitude** branch (bivariate, broadband) alongside the
phase branch and fused them as a weighted sum
(`w_phase · TE_phase + w_amplitude · TE_amplitude`). This phase is where it
became clear that the amplitude branch was carrying most of the real signal.

### **Why the project pivoted away from phase entirely (the key insight)**
The narrowband filter (0.04–0.15 Hz, or Wang 2020's 0.01–0.10 Hz) was
originally applied so the Hilbert transform would have something meaningful
to extract a phase from — Hilbert phase is only physically interpretable for
narrowband, slowly-oscillating signals. Applied to broadband fNIRS, instantaneous
phase is essentially noise-driven (spikes from any strong frequency component).
Without the filter, the NG codebook basically never converged (`nDis` floor
stuck ~0.05, needing k₀ ≈ 20–35 codebook vectors). With the filter, convergence
jumped from ~60% to ~100% of pairs and k₀ dropped to 7–13 — but at the cost of
restricting each ROI's phase trajectory to a small arc of `[-π, π]`, so the NG
codebook now mostly just encodes *where the signal is on the HRF rise/fall*,
not genuine directional coupling structure. This is evidenced by full entropy
and marginal entropy being nearly identical → conditional mutual information
(the TE itself) is tiny and uninformative. In short: **the narrowband filter
fixed the numerics but destroyed the thing we were trying to measure.**
Amplitude, by contrast, is naturally well-behaved on broadband signals because
hemodynamic amplitude directly tracks neural response magnitude (task-locked
clustering), symbolizes cleanly with few codebook vectors, and needs no
narrowband filtering.

**Conclusion: the project has moved off phase-based TE entirely.** Phase-based
methods (Phase 1/2/3's phase branch) are kept in the repo for
documentation/comparison purposes but are no longer the direction of the
project.

### Phase 4 — Multivariate Conditional Amplitude dSTE (**frozen comparison method**)
Location: `code/stage_e_transfer_entropy/phase_4/`. This is a **novel
contribution** (not directly published elsewhere): applies the Wang (2020)
NG-symbolization + multivariate PCA-conditioning framework (previously used on
phase) entirely to the **Hilbert amplitude envelope of broadband (unfiltered)
HbO**. No phase computation, no narrowband filtering anywhere in this phase.
Naming note: dropped the "P" (dSP**T**E → dS**T**E) because there is no phase
component left at all.

- `14_amplitude_dste.py` — core: `extract_amplitude_matrix`,
  `symbolise_multivariate_amplitude`, `compute_amplitude_conditional_dste_matrix`
- `15_amplitude_dste_group.py` — group aggregation (Expert vs Novice arrays,
  3 strategies: all-windows, subject-mean, first-window)
- `16_amplitude_dste_visualization.py` — connectivity heatmaps, Expert-vs-Novice
  delta bars, bivariate-vs-multivariate suppression comparison
- `17_amplitude_dste_statistics.py` — normality (Shapiro-Wilk), H1 Expert vs
  Novice (Mann-Whitney U + FDR, compared against Phase 3's bivariate amplitude
  branch to quantify whether conditioning sharpens group separation), H0
  within-trial stability, HIV across-trial stability
- `18_asymmetry_index_statistics.py` — asymmetry index (AI = TE(X→Y) − TE(Y→X))
  diagnostics, comparing Phase 4 TE asymmetry against GC directionality
- `phase_4_debug.py` — NG convergence diagnostics for the amplitude embedding
  space (confirms amplitude data clusters non-uniformly, unlike phase)

**Status: functionally complete (Section 9 of the progress doc, 9/9 tasks).**
Outputs already exist in
`outputs/stage_e_transfer_entropy/expert-novice/phase_4_amplitude_dste/`.

**Current numeric result (as of the last stats run):** Novice > Expert mean
amplitude-dSTE on 18/20 connections (Expert > Novice on only 2/20). **Zero**
FDR-significant connections in the H1 Mann-Whitney test (n=100 tests across
5 trials × 20 connections), consistent with every other Stage D/E method so
far — this is attributed to the small cohort (n=13) rather than a pipeline
failure, matching the pattern seen in GC and all three prior TE phases.

### After Phase 4 (updated December 28, 2026)

- **ETE and AI are implemented for Phase 4**: `phase_4/19_amplitude_ete.py`,
  `11_symbolic_ete_core.py`, `12_asymmetry_index_core.py`, and the cross-method
  table in `16_cross_method_significance.py`.
- **Three candidate TE methods live in `scripts/`** and are frozen: Method 3
  (`nonlinear_mean_te.py`, Neural Gas with a nonlinear-mean null), NG-free
  (`continuous_joint_te.py`, KSG on envelopes) and NG-free with CP compression
  (`cp_conditioner/`).
- **The latest full comparison** is the complete-trial averaging study
  (`scripts/task_progress/`, November 21, 2026). No method separated Experts
  from Novices reliably on real data.
- **On simulated networks, GC recovers most known connections. Phase 4 and the
  candidate TE methods are near chance.** Do not interpret their real-data maps
  as connectivity until a method passes that test.
- **Direction:** signed HbO at about 2 Hz, predicting 0.48 s ahead, replaces the
  25 Hz envelope as the main TE input. Phase 4 stays as a comparison method.
  A method must recover known connections on new simulations before it is run
  on real data. Foundation models face an equivalent test.
- `08_cross_phase_comparison.py` and a single Stage E batch runner were planned
  but never written.

---

## 4. Repo Conventions

- **Everything is parameterized through `config.yaml`.** The
  `stage_e_transfer_entropy` block has sub-blocks per phase
  (`phase_2`, `phase_3`, `phase_4`, etc.) with extensive inline comments
  explaining *why* each parameter has its value (e.g., k₀ ceiling derivations,
  contingency-table sparsity math). Read the comments before changing values.
- **Numbered scripts within each phase folder** run in order (e.g.
  `14_amplitude_dste.py` → `15_..._group.py` → `16_..._visualization.py` →
  `17_..._statistics.py`) but each is independently runnable via CLI flags
  (typically `--smoke-test`, `--subject`, `--batch`, `--overwrite`).
- **Output schema is intentionally identical across Stage D and all Stage E
  phases**: 20-element directed-connectivity vectors (5×5 matrix, diagonal
  zeroed), `(n_subjects, 20, n_windows)` group arrays, the same 4 statistical
  tests (Shapiro-Wilk normality, H1 Expert-vs-Novice, H0 within-trial
  stability, HIV across-trial stability) — this is deliberate so results are
  directly comparable across methods without reshaping.
- **Output filenames follow `docs/OUTPUTS.md`.** Folders already encode stage,
  cohort, method, and artifact class (`visualizations/`, `statistics/`, …).
  Figure names must say what the file *contains*, using
  `{scope}_{measure}_{view}[_{facet}][_Tr{N}][_Win{M}]` (see §6 below). Do not
  prefix figures with `p4_` / `phase_N_` or vague words like `grouped`. Data
  files (`.npz`, the four H1/H0/HIV/normality CSVs) keep the frozen schema in
  `docs/OUTPUTS.md` §2.4 — that schema is shared with Stage D on purpose.
- **`docs/TRANSFER_ENTROPY_PROGRESS.md`** (~1,377 lines) is the living design
  doc/checklist for Stage E — it has a numbered task list per section with
  `[x]`/`[ ]` checkboxes and a `> **Result (...)**` note under each completed
  task documenting what was actually implemented and why. **This is the
  single best file to read for a deep dive into Stage E** — far more detailed
  than this CLAUDE.md. Progress-doc filenames may be **legacy**; `docs/OUTPUTS.md`
  wins when names disagree.
- Progress docs generally follow the pattern: PRD-style task list up front,
  running log of issues/root-cause investigations at the bottom (see "PHASE 3
  AUDIT" section in `TRANSFER_ENTROPY_PROGRESS.md` for a good example of the
  investigative style used in this project — root cause, empirical
  confirmation, fix, impact assessment).
- `report_logs/report.log*` files are pyswarms PSO run logs (generated by
  `ps.single.GlobalBestPSO`, used for Phase 3 bimodal-weight optimisation) —
  not meaningful documentation, gitignored. `code/utils.py`'s
  `configure_pyswarms_logging()` redirects pyswarms' Reporter (which
  otherwise defaults to dumping `report.log` + up to 20 rotated backups into
  whatever the current working directory happens to be) into this folder at
  the project root instead.
- `IDTxl/` is a vendored third-party library (the IDTxl Python package),
  not project code.

---

## 5. Quick Orientation for a New Agent Session

If asked to work on this project without further context, in priority order:
1. Read `README.md` for what is current and what is frozen.
2. Read the last entries in `docs/notebook/` (local, not in git) for the latest
   findings and decisions. `docs/TRANSFER_ENTROPY_PROGRESS.md` covers Phases 1–4.
3. Check `git log --oneline -20` for the most recent work.
4. Ask the researcher what the priority is before starting new implementation work.
5. The final report PDF (April 29, 2026) is useful for methodology/writing
   style and for Stages A–D, but its TE narrative is one generation behind
   the current amplitude-only approach — don't treat its TE conclusions as
   current ground truth.
6. When adding or renaming anything under `outputs/`, follow §6 and
   `docs/OUTPUTS.md`. Update the catalog in `docs/OUTPUTS.md` in the same change.

---

## 6. Output naming convention (figures)

Full catalog and worked examples: **`docs/OUTPUTS.md`**. Short pointer in the
data tree: `outputs/README.md`.

**Folders already say** stage, cohort (`expert-novice`), method
(`phase_4_amplitude_dste`), and artifact class (`visualizations/`,
`statistics/`, `group/`, `te_connectivity/`, `ete_*`, `ai_*`).

**Figure filenames must say what the plot is:**

```
{scope}_{measure}_{view}[_{facet}...][_Tr{N}][_Win{M}].{ext}
```

| Slot | Values |
|---|---|
| `scope` | `group` · `sub-{id}` · `cross_method` |
| `measure` | `te` `ete` `ai` `gc` `snr` `motion` `hbo` `hbr` `hrf` `cnr` `roi` |
| `view` | `heatmap` `bar` `delta` `topology` `box` `scatter` `panel` `timeseries` `boxplot` `violin` `lines` `evolution` |
| `facet` | `expert_vs_novice` `bivariate_vs_conditional` `phase_vs_amplitude` `te_vs_gc` `per_subject` `lm1_pairs` `null_floor_delta` … |

Examples:

- `group_te_bar_expert_vs_novice.png` — paired Expert/Novice TE bars (20 connections)
- `group_te_delta_expert_vs_novice.png` — Expert − Novice signed bars
- `group_te_heatmap_expert_vs_novice_Tr1.png` — 5×5 matrices, trial 1
- `group_ete_panel_null_floor_delta.png` — ETE diagnostic triptych
- `group_ai_box_per_subject.png` — per-subject AI box+strip
- `sub-A1_Tr1_Win1_te_heatmap.png` — one subject, one window

**Do not** use `p4_`, `phase_4_`, or a cohort prefix in the filename (the
parent folders already have those). **Do not** use vague stems (`grouped`,
`comparison`, `diagnostics` alone). Companion JSON uses the same stem +
`_summary.json`.

**Data files are a frozen schema** (do not restyle):
`sub-{id}_{method}_connectivity.npz`, `B_{Exp|Nov}_{method}_{strategy}.npz`,
`H1_expert_vs_novice.csv` / `H0_within_trial_stability.csv` /
`HIV_across_trial_stability.csv` / `normality_test.csv` (ETE copies prefix
`ete_`). See `docs/OUTPUTS.md` §2.4.

If a figure is copied **out of its folder**, optionally prefix the method
folder (`phase_4_amplitude_dste__group_te_bar_expert_vs_novice.png`). Do not
store that doubled prefix on disk inside the method folder.
