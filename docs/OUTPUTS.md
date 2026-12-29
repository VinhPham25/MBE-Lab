# Pipeline outputs — naming convention and catalog

## Complete-trial average normalization (2026-11-21)

The separate research tree
`outputs/stage_e_transfer_entropy/task_progress_20261121/` contains the paired
450-point task-progress and original 54-second control study. Its protocol is
[TE_TASK_PROGRESS_PROTOCOL.md](TE_TASK_PROGRESS_PROTOCOL.md).

- `protocol.json`: frozen source/config hashes, methods, trial rules, and time units.
- `{real,simulated}/inputs/**/{input.json,signals.npz}`: original two-trial signals,
  normalized signals, matched controls, boundaries, durations, and provenance.
- `{real,simulated}/subjects/**/features.json`: five-method per-trial and strict
  two-trial subject features, settings, and availability reasons.
- `{real,simulated}/coverage.csv`: subject/trial/edge availability and failure reasons.
- `{real,simulated}/analysis/**/`: resumable method-level permutation checkpoints.
- `{real,simulated}/classification.{json,csv}`: paired AUCs, five-method normalized
  BH correction, duration associations, and descriptive duration sensitivities.
- `simulated/{design,simulation_summary}.json`: simulation design and null/effect summaries.
- `report.html`: completion counts, paired results, and interpretation limits.

Missing classification artifacts mean inference is incomplete; their absence
does not imply a negative result. Existing historical outputs remain separate.

How to read everything under `outputs/`: what the **folders** already tell
you, how **filenames** should be written from now on, and what the files
already on disk actually show.

`outputs/` itself is gitignored (regenerated data). This document is the
tracked source of truth. A short pointer also lives at `outputs/README.md`.

The convention below is also summarized in `CLAUDE.md` §6 so future scripts
and figures follow it.

---

## 1. How to read a path

Folders already carry stage, cohort, method, and artifact class. The
filename should **not** repeat those — it should say what *this* file is.

```
outputs /
  {stage}_{purpose} /          ← A QA, B processed, C validation, D GC, E TE
    [{substage} /]             ← e.g. linear_gc, processed_data
      {cohort} /               ← expert-novice  (kebab-case)
        [{method} /]           ← e.g. phase_4_amplitude_dste
          {artifact_class} /   ← visualizations, statistics, group, te_connectivity, …
            {filename}
```

**Example (this figure now uses the canonical name on disk):**

`outputs/stage_e_transfer_entropy/expert-novice/phase_4_amplitude_dste/visualizations/group_te_bar_expert_vs_novice.png`

| Path segment | Already tells you |
|---|---|
| `stage_e_transfer_entropy` | Stage E, Transfer Entropy |
| `expert-novice` | Expert–Novice cohort |
| `phase_4_amplitude_dste` | Phase 4 multivariate conditional amplitude dSTE |
| `visualizations/` | Human-facing figure, not a data array |
| `group_te_bar_expert_vs_novice.png` | Group-level TE, **bar** chart, Expert vs Novice per connection |

The previous stem `p4_expert_novice_grouped.png` repeated the folder (`p4_`) and used `grouped` without saying it was a paired bar chart.

---

## 2. Filename convention (going forward)

Two families. **Figures** are written for a human opening Finder or a slide
deck. **Data files** are written for the next script; their schema is already
stable across Stage D and every Stage E phase — do not invent a parallel
schema for `.npz` / stats CSVs.

### 2.1 Figures (`.png` and companion `.json`)

```
{scope}_{measure}_{view}[_{facet}...][_Tr{N}][_Win{M}].{ext}
```

All **snake_case**, lowercase except the tokens in §2.3.

| Slot | What it answers | Allowed values |
|---|---|---|
| `scope` | Whose data? | `group` (cohort aggregate), `sub-{id}` (one subject), `cross_method` (only inside `cross_method_significance/`) |
| `measure` | What quantity? | `te` `ete` `ai` `gc` `snr` `motion` `hbo` `hbr` `hrf` `cnr` `roi` |
| `view` | What kind of plot? | `heatmap` `bar` `delta` `topology` `box` `scatter` `panel` `timeseries` `boxplot` `violin` `lines` `evolution` |
| `facet` | What is being contrasted or subsetted? (omit if obvious) | `expert_vs_novice` `bivariate_vs_conditional` `phase_vs_amplitude` `te_vs_gc` `per_subject` `lm1_pairs` `null_floor_delta` … |
| `Tr{N}` / `Win{M}` | Which trial / window? | `Tr1`, `Win1` — **no extra underscore** (`Tr1` not `Tr_1`) |

Companion numeric summaries use the **same stem**:

```
group_te_bar_expert_vs_novice.png
group_te_bar_expert_vs_novice_summary.json
```

### 2.2 Do not put these in the filename

- Stage (`stage_e_…`) — folder.
- Cohort (`expert-novice`) as a prefix — folder. `expert_vs_novice` as a
  *comparison type* is different and **is** allowed.
- Method / phase abbreviations (`p4_`, `phase_4_`, `amplitude_dste_`) —
  parent method folder. Exception: a figure whose *point* is comparing
  methods (`phase_vs_amplitude`, `te_vs_gc`, `bivariate_vs_conditional`).
- Vague words that do not name the plot: `grouped`, `comparison`,
  `diagnostics` used alone. Prefer a view + facet (`bar_expert_vs_novice`,
  `panel_null_floor_delta`).

If you export a figure **out of its folder** (slides, email, paper draft),
optionally prefix the method folder so the file is self-describing:

```
phase_4_amplitude_dste__group_te_bar_expert_vs_novice.png
```

Do not store that doubled prefix on disk inside the method folder.

### 2.3 Special tokens (BIDS-like)

| Token | Form | Example |
|---|---|---|
| Subject | `sub-{id}` | `sub-A1`, `sub-R7` |
| Trial | `Tr{N}` | `Tr1` |
| Window | `Win{M}` | `Win1` |
| Directed connection | `{SRC}_to_{TGT}` | `LPFC_to_SMA` |
| Group arrays | `B_Exp_`, `B_Nov_` | keep this prefix on `.npz` group files |

Per-subject figures:

```
sub-{id}[_Tr{N}][_Win{M}][_{SRC}_to_{TGT}]_{measure}_{view}.png
```

Example: `sub-A1_Tr1_Win1_te_heatmap.png`

### 2.4 Data files (frozen schema — do not restyle)

These names are shared across GC and every TE phase on purpose, so scripts
can swap methods without reshaping. **Keep them.**

| Kind | Pattern | Example |
|---|---|---|
| Per-subject connectivity | `sub-{id}_{method}_connectivity.npz` | `sub-A1_amplitude_dste_connectivity.npz` |
| Group arrays | `B_{Exp\|Nov}_{method}_{strategy}.npz` | `B_Exp_amplitude_mean.npz` |
| Group strategies | `all` / `mean` (subject-mean) / `fw` or `first_window` | — |
| Core stats (identical four tests) | `normality_test.csv`, `H1_expert_vs_novice.csv`, `H0_within_trial_stability.csv`, `HIV_across_trial_stability.csv` | — |
| ETE stats | same four, prefixed `ete_` | `ete_H1_expert_vs_novice.csv` |
| AI stats | `ai_{what}.csv` | `ai_group_comparison.csv`, `ai_lm1_focused.csv` |
| Run logs / metadata | `{method}_{role}.json` | `run_metadata.json`, `amplitude_dste_batch_log.json` |

`method` in an `.npz` name is the **algorithm**, not the phase number:
`bivariate_dspte`, `multivariate_dspte`, `bimodal_dspte`, `amplitude_dste`,
`amplitude_ete`, `gc`.

---

## 3. Worked examples (Phase 4 / ETE / AI — canonical names now on disk)

Phase 4 visualization writers, ETE diagnostics, and AI figures have been
renamed. The left column is the **legacy** stem (still cited in older
progress-doc notes); the middle column is what is on disk now.

| On disk (legacy) | Canonical | What it actually shows |
|---|---|---|
| `phase_4_…/visualizations/p4_expert_novice_grouped.png` | `group_te_bar_expert_vs_novice.png` | Paired Expert / Novice **bars** of mean amplitude dSTE for each of the 20 directed connections (subject-mean strategy, SEM whiskers). Optional FDR stars from `H1_expert_vs_novice.csv`. This is the main “does TE differ by group?” figure. |
| `phase_4_…/visualizations/p4_expert_novice_delta.png` | `group_te_delta_expert_vs_novice.png` | Single signed bar per connection: **Expert mean − Novice mean** (trial-averaged). Blue = Expert higher; red = Novice higher. |
| `phase_4_…/visualizations/p4_connectivity_heatmap_Tr_{1–5}.png` | `group_te_heatmap_expert_vs_novice_Tr{N}.png` | Side-by-side Expert vs Novice **5×5** directed-connectivity heatmaps for one trial. Rows = source ROI, columns = target ROI. |
| `phase_4_…/visualizations/p4_bivariate_vs_multivariate.png` | `group_te_bar_bivariate_vs_conditional.png` | Phase 3 bivariate amplitude TE vs Phase 4 **conditioned** amplitude dSTE — how much multivariate conditioning suppresses each connection. |
| `phase_4_…/visualizations/p4_asymmetry_index_vs_gc.png` | `group_ai_panel_te_vs_gc.png` | Multi-panel: 5×5 AI heatmaps (Expert/Novice × TE/GC) plus bars of the 10 undirected pairs. AI = directed imbalance, not raw TE magnitude. |
| `phase_4_…/ete_visualizations/ete_diagnostics.png` | `group_ete_panel_null_floor_delta.png` | Three-panel ETE diagnostic: (1) surrogate-null histograms for the strongest connections, (2) floor-vs-signal stacked bars, (3) Expert−Novice **ETE** delta. |
| — | `group_ete_bar_expert_vs_novice.png` | Paired Expert / Novice **bars of mean ETE** (floor-corrected; no surrogate null). Same layout as `group_te_bar_expert_vs_novice.png` so the two figures can be read side by side. SEM whiskers, optional FDR stars from `ete_H1_expert_vs_novice.csv`. |
| `…/ai_visualizations/ai_per_subject_grouped.png` | `group_ai_box_per_subject.png` | Box + strip plot of per-subject AI on all 10 undirected pairs, Expert vs Novice. |
| `…/ai_visualizations/ai_lm1_comparison.png` | `group_ai_bar_lm1_pairs.png` | Same AI contrast restricted to the three pre-specified PFC↔LM1 pairs. |

---

## 4. Catalog by stage

### Stage A — `outputs/stage_a_qa/`

Raw-signal QA. No exclusions applied here; lists are documentation.

| Location | Pattern | Meaning |
|---|---|---|
| `qa_reports/` | `{id}_snr_raw.csv`, `{id}_motion_od.csv`, `{id}_qa_metrics.csv`, `{id}_qa_summary.json` | Per-subject SNR, motion, roll-up |
| `qa_reports/` | `{id}_snr_boxplot.png`, `{id}_motion_boxplot.png` | Per-subject QA figures |
| `qa_reports/expert_novice_full_report/` | `expert_novice_all_subjects_*.csv/json`, `expert_novice_snr_boxplot.png`, `expert_novice_motion_boxplot.png` | Cohort roll-up |
| `channel_signal_quality_exclusion/` | `{id}_signal_amplitude_raw.csv`, `{id}_signal_amplitude_flagged.csv`, `{id}_exclusion_list_preview.json` | Amplitude-based channel flags |

### Stage B — `outputs/stage_b_processed/`

One subfolder per preprocessing step (`od_conversion`, `bandpass_filter`,
`rPCA_correction`, `mbll`, `ols_regression`, `processed_data`, …), then
usually `{subject_id}/`.

| Pattern | Meaning |
|---|---|
| `{id}_od_time_series.png` | Optical-density traces |
| `{id}_filter_comparison.png`, `{id}_psd_comparison.png` | Bandpass before/after |
| `{id}_rpca_before_after.png`, `{id}_rpca_motion_reduction.png` | Motion correction |
| `{id}_hbo_hbr_timeseries.png` | HbO/HbR after MBLL |
| `processed_data/{cohort}/sub-{id}_task-…_desc-preprocessed_nirs_raw.fif` | **Pipeline product** consumed by Stages C–E |

Filenames here are already `{id}_{what}.{ext}`. New Stage B figures should
use `sub-{id}_{measure}_{view}.png` (e.g. `sub-A1_hbo_timeseries.png`) when
touched.

### Stage C — `outputs/stage_c_validation/`

| Location | Pattern | Meaning |
|---|---|---|
| `hrf/expert-novice/` | `hrf_plot_5region_HbO.png`, `hrf_plot_5region_HbR.png` | Group HRF by ROI / chromophore |
| `cnr/` | `cnr_boxplot.png`, `cnr_Expert-Novice.csv`, `cnr_summary.json` | Contrast-to-noise |
| `techval_branch/` | paper-reproduction branch (Kamat et al. technical validation) | Keep separate from the main pipeline products |

### Stage D — `outputs/stage_d_granger/linear_gc/expert-novice/`

Linear Granger Causality baseline. Same 20-connection schema as Stage E.

| Folder | Contents |
|---|---|
| `roi_signals/` | `sub-{id}_roi_signals.npz` + `.png` — 5 ROI HbO traces; `sub-{id}_trial_durations.csv` |
| `gc_connectivity/` | `sub-{id}_gc_connectivity.npz`; `gc_batch_log.json` |
| `group/` | `B_Exp.npz`, `B_Nov.npz`, `gc_summary.json` |
| `statistics/` | the four core CSVs (`normality_test`, `H1_…`, `H0_…`, `HIV_…`) |
| `visualizations/` | see table below |

| Figure | Meaning |
|---|---|
| `group_gc_comparison_averaged.png` | Expert vs Novice GC bars, trial-averaged (same role as Phase 4 `group_te_bar_expert_vs_novice`) |
| `group_gc_comparison_Tr{N}_Win{M}.png` | Same, one window |
| `group_connectivity_matrix_averaged.png` | 5×5 GC heatmaps |
| `group_gc_topology_averaged.png` (and `_Expert_`, `_Novice_`) | Network graphs of directed GC |
| `sub-A1_Tr1_Win1_connectivity.png` | Single-subject, single-window matrix |
| `sub-A1_Tr1_connectivity_evolution.png` | One subject’s GC across windows of a trial |
| `sub-A1_Tr1_Win1_gc_spectrum.png` | Frequency-domain GC spectrum |

Canonical restyle if these are regenerated: `group_gc_bar_expert_vs_novice.png`,
`group_gc_heatmap_expert_vs_novice.png`, `group_gc_topology_expert_vs_novice.png`.
Not required until those scripts are next edited.

### Stage E — `outputs/stage_e_transfer_entropy/expert-novice/`

```
expert-novice/
  roi_signals/                          shared ROI extracts (also used by D)
  phase_1_bivariate_dspte/              Hilbert-phase bivariate dSPTE
  phase_2_multivariate_dspte/           conditioned phase dSPTE + IDTxl
  phase_3_bimodal_dspte/                phase + amplitude fusion
  phase_4_amplitude_dste/               frozen comparison method
  gc_significance/                      GC run through the AI/significance helpers
  cross_method_significance/            GC vs TE vs ETE vs AI side-by-side
```

Inside each method folder the artifact classes are:

| Folder | What lives there |
|---|---|
| `te_connectivity/` | per-subject `.npz` connectivity |
| `group/` | `B_Exp_*` / `B_Nov_*` arrays + `*_summary.json` + `run_metadata.json` |
| `statistics/` | four core tests + method-specific extras (AI CSVs, …) |
| `visualizations/` | figures for **raw** TE / dSTE |
| `ete_connectivity/`, `ete_group/`, `ete_statistics/`, `ete_visualizations/` | same four classes for **effective** TE (surrogate-corrected) |
| `ai_statistics/`, `ai_visualizations/` | Asymmetry Index when it is not mixed into `statistics/` / `visualizations/` |
| `diagnostics/` | one-off investigations (Phase 1 phase-entropy, AI prototype) |
| `idtxl_validation/` | KSG estimator cross-check (Phase 2) |

#### Phase 1 figures (`phase_1_bivariate_dspte/visualizations/`)

| File | Meaning |
|---|---|
| `group_te_bar_expert_vs_novice.png` | Expert vs Novice TE bars (phase-based) |
| `group_te_heatmap_expert_vs_novice.png` | 5×5 TE heatmaps |
| `group_te_topology_expert_vs_novice.png` | Directed-graph view, both groups, trial-averaged |
| `group_te_topology_expert.png` / `group_te_topology_novice.png` | Same topology, one group |
| `group_te_topology_expert_vs_novice_Tr1_Win1.png` | Topology snapshot, trial 1 window 1 |
| `group_te_panel_lag_filter.png`, `group_te_bar_lag_filter_summary.png`, `group_te_heatmap_lag_flatness.png`, `group_te_lines_lag_*.png` | Delay-profile diagnostics (why phase TE looked physiologically implausible). No current writer — renamed in place. |
| `sub-{id}_Tr1_Win1_te_heatmap.png` | Per-subject matrix |
| `sub-{id}_Tr{N}_te_evolution.png` | TE across windows |
| `sub-{id}_Tr{N}_Win{M}_bar_te_vs_gc.png` | Linear GC vs phase TE, one window |
| `sub-{id}_Tr{N}_Win{M}_delay_heatmap.png` | Optimal-delay matrix |
| `sub-{id}_Tr{N}_Win{M}_{SRC}_to_{TGT}_te_lines_lag.png` | TE vs lag for one connection |
| `diagnostics/phase_entropy_bias/group_phase_{violin,lines}_entropy.png` | Hilbert-phase entropy is nearly uniform → TE is tiny |
| `diagnostics/asymmetry_index/group_ai_{bar,scatter}_expert_vs_novice.png` | Early AI prototype |

#### Phase 2 figures (`phase_2_multivariate_dspte/visualizations/`)

| File | Meaning |
|---|---|
| `group_te_bar_expert_vs_novice.png` | Expert vs Novice conditioned phase TE |
| `group_te_heatmap_expert_vs_novice.png` | 5×5 heatmaps (Expert \| Novice \| difference) |
| `group_te_bar_bivariate_vs_conditional.png` | Conditioning suppression (Phase 1 bivariate vs Phase 2 multivariate) |
| `lag_profile_comparison/sub-{id}_Tr1_Win1_{SRC}_to_{TGT}_te_lines_lag.png` | Per-connection lag profile, Phase 1 vs 2 |

Phase 2 ETE + ETE-AI (`ete_visualizations/`, added for cross-method comparison
against Phase 4's ETE track — see `PHASE2_ETE_AI_HANDOFF.md`; raw Phase 2 TE
and raw Phase 2 AI predate this and are unaffected):

| File | Meaning |
|---|---|
| `group_ete_bar_expert_vs_novice.png` | Paired Expert / Novice bars of mean floor-corrected ETE (conditioned phase dSPTE), same layout as Phase 4's ETE bar |
| `group_ete_panel_null_floor_delta.png` | Surrogate-null / floor-fraction / Expert−Novice ETE delta triptych |
| `group_ai_box_per_subject.png` | Per-subject Asymmetry Index (on ETE, not raw TE) box + strip, all 10 undirected pairs |
| `group_ai_bar_lm1_pairs.png` | Same AI-on-ETE contrast restricted to the three PFC↔LM1 pairs |

Plus `ete_statistics/`: the four core `ete_`-prefixed CSVs, `ete_floor_fraction.csv`,
and the `ai_*.csv` family (`ai_group_comparison.csv`, `ai_lm1_focused.csv`,
`ai_cross_pair_test.csv`, `ai_statistics_summary.json`) — identical schema to
Phase 4's, see §3/§5.

#### Phase 3 figures (`phase_3_bimodal_dspte/visualizations/`)

| File | Meaning |
|---|---|
| `group_te_bar_phase_vs_amplitude.png` | Cohort-wide: how much of fused TE is phase vs amplitude |
| `group_te_bar_phase_vs_amplitude_expert_vs_novice.png` | Same split, Expert vs Novice — this is the figure that showed amplitude carrying the real signal |

#### Phase 4 — see §3

`ete_visualizations/group_ete_bar_expert_vs_novice.png` is the ETE analogue of `visualizations/group_te_bar_expert_vs_novice.png` (floor-corrected bars only). The diagnostic triptych remains `group_ete_panel_null_floor_delta.png`.

Plus `ete_*` and `ai_*` tables in `ete_statistics/` / `statistics/`:

| File | Meaning |
|---|---|
| `ete_floor_fraction.csv` | `null_mean / raw_te` per connection × group — how much of raw TE is surrogate floor |
| `ete_H1_expert_vs_novice.csv` | H1 on **ETE**, with a raw-TE comparison column |
| `ai_group_comparison.csv` | H_AI1: Expert vs Novice AI per undirected pair |
| `ai_lm1_focused.csv` | H_AI3: pre-specified PFC↔LM1 pairs |
| `ai_cross_pair_test.csv` | H_AI2: signed-rank on Expert−Novice AI across pairs |
| `run_metadata.json` | Parameters that actually produced the `.npz` on disk (figure captions read this, not live `config.yaml`) |

#### Cross-method (`cross_method_significance/`)

| File | Meaning |
|---|---|
| `significance_comparison.png` | Methods × 20 connections: direction of Expert vs Novice and whether H1/AI was significant |
| `significance_summary.csv` | Long table, one row per (method, connection) |
| `method_overview.csv` | One row per method (counts, ETE floor fraction) |
| `direction_agreement.csv` | Connections where ≥2 methods agree on direction |

Canonical restyle: `cross_method_heatmap_significance.png`.

#### Research runner: Method 3 (NG) vs NG-free (`real_data_method3_vs_ng_free/`)

Produced by `scripts/real_data_te/run_real_data_te.py` (exploratory; production stays `conditional_te_v3`). Same 20-vector schema, nats, NaN = unavailable.

| File | Meaning |
|---|---|
| `sub-{id}_method3_ng_connectivity.npz` | Method 3 NG: `Tr_N_{connectivity,ete_connectivity,null_mean,p_value,valid_edge_mask}` `(20, n_win)` |
| `sub-{id}_ng_free_connectivity.npz` | NG-free full continuous CMI, same keys; shares the Method-3 fitted-null draws (paired) |
| `summary_by_group.csv` | Per method × connection: Expert/Novice mean TE, flag rate (p ≤ .05), fraction of windows with an available null |
| `coverage_pairs.csv`, `coverage_by_{subject,target_roi,group}.csv` | `--coverage-only`: per-pair reason an estimate is unavailable (unstable null fit; KSG "insufficient eligible neighbors" = R5, Theiler 616) |
| `group_stats_h1_expert_vs_novice.csv` | Subject-level Mann-Whitney per method × measure (ETE, raw) × connection, BH-FDR (`scripts/real_data_te/real_data_te_group_stats.py`) |
| `calibration_flag_rate_real_vs_shifted.csv` | Flag rate real vs circular-shift control, subject mean ± SE and pooled |
| `group_ete_panel_coverage_flag_rate.png` | ETE by group, estimate availability per subject, real-vs-shifted flag rate |
| `shifted_null/seed_{N}/sub-{id}_{method}_connectivity.npz` | Calibration control (`--shift-null N`, first window per trial; seeds 1–3 run): each ROI circularly shifted independently |

**CP conditioner arm** (entry 05; `--methods ng_free_cp2 ng_free_cp3`, code `scripts/cp_conditioner/{cp_decomposition,cp_continuous_te,ksg_arms}.py`). Same schema, same fitted-null draws as the two arms above (paired); the frozen two-arm files are never overwritten (per-arm caching).

| File | Meaning |
|---|---|
| `sub-{id}_ng_free_cp2_connectivity.npz`, `sub-{id}_ng_free_cp3_connectivity.npz` | NG-free KSG with CP-compressed conditioners (R=2 / R=3); same keys as `ng_free`; `params_json` records the CP settings; `Tr_N_notes_json` records per-pair CP fit diagnostics and the NaN reason |
| `coverage_cp_pairs.csv`, `coverage_cp_by_{subject,target_roi,group}.csv` | `--coverage-only` for the CP arms: per-pair availability and the reason an estimate is missing (`coverage_*.csv` above are the frozen Method 3 / NG-free tables) |
| `group_stats_h1_expert_vs_novice_cp.csv` | Subject-level Mann-Whitney, BH-FDR, for NG-free, CP2, CP3 (`real_data_te/real_data_te_group_stats.py --cp`) |
| `calibration_flag_rate_real_vs_shifted_cp.csv` | Flag rate real vs shifted control for NG-free, CP2, CP3 |
| `group_ete_panel_cp_flag_rate.png` | Calibration bars and estimate availability, NG-free vs CP |
| `cp_acceptance_flag_rate_by_seed.csv` | `real_data_te/analyze_cp_real_data.py`: flag rate per run (real, shifted seeds 1–3) × arm (Method 3, NG-free, CP2, CP3) × group, Wilson 95% CI, binomial p vs 0.05 |
| `cp_acceptance_arm_agreement.csv` | `real_data_te/analyze_cp_real_data.py`: window-level agreement of CP2/CP3 with NG-free full on real data (Spearman/Pearson of raw TE, mean offset, flag overlap) |
| `cp_acceptance_real_vs_shifted_paired.csv` | `real_data_te/analyze_cp_real_data.py`: per-subject real minus shifted flag rate (Wilcoxon) and mean ETE by group, per arm |
| `summary_by_group.csv` | Now also contains rows for any arm whose npz exist (re-run `real_data_te/run_real_data_te.py --summarize`) |
| `shifted_null/seed_{N}/sub-{id}_ng_free_cp{2,3}_connectivity.npz` | Same shifted calibration control for the CP arms |

**CP toy and Gaussian bias (outside `outputs/`, research data and figures)**

| Path | Meaning |
|---|---|
| `data/simulated/te_cp_validation/` | `PROTOCOL.json` (CP settings + source hashes, written before evaluation), `records.jsonl` (8 F1 scenarios x 10 seeds; per-arm full / pca2 / pca3 / cp2 / cp3 p-values and CP diagnostics), `GATE.json` (replication gate: full/pca2/pca3 reproduce the frozen validation exactly, 390/390), `smoke/` (3 cases x 2 seeds) |
| `data/simulated/te_cp_validation_v1_centered_grid/` | Superseded first CP toy run (lag grid recentred instead of anchored on the selected lag); kept for the record, see entry 05 |
| `data/simulated/te_cp_gaussian_bias/` | `PROTOCOL.json`, `records.json`, `summary.csv` (+ `_smoke` copies): Gaussian bias, nuisance design (gate: identical to frozen values, 180/180) and informative designs with analytic truth |
| `docs/figures/te_pipeline_comparison/08_toy_f1_cp_comparison.{png,svg,json}` + `_per_scenario.csv` | F1 / FP / FN for Method 3, NG-free, PCA2/PCA3 controls, CP2/CP3 on the same 130 decisions (`*_v1_centered_grid.*` = superseded run) |
| `docs/figures/te_pipeline_comparison/09_cp_gaussian_bias.{png,svg,json}` | Gaussian bias by design, method and sample size |
| `docs/figures/te_pipeline_comparison/10_pipeline_arms_overview.{png,svg}` | Static schematic of the four arms (NG/Method 3, NG-free, PCA2/3, CP R=2/3): how each treats the conditioner, what the estimator receives, shared significance test. Made by `scripts/te_plots/plot_te_pipeline_arms.py`; no results are read. |
| `logs/scripts_report_2026-11-06.log` | Stray `report.log` that a research run left in `scripts/` (moved here) |
| `logs/cp_real_full.log`, `logs/cp_shifted_all.log` | stdout of the **partial local** CP real-data and shifted-seed runs (stopped after 4 real and 8 seed-1 subjects). The remaining 104-file set was computed on PACE with `pace/pace_cp_te_job.sh` (SLURM array of 52 tasks) and pulled back with a targeted rsync; the npz files are the only record of those runs |

**PCA2/PCA3 controls on real data** (entry 06 step 4; `--methods ng_free_pca2 ng_free_pca3`, run locally, no PACE credits). Same schema and the same fitted-null draws as every other arm; frozen files untouched.

| File | Meaning |
|---|---|
| `sub-{id}_ng_free_pca2_connectivity.npz`, `sub-{id}_ng_free_pca3_connectivity.npz` | NG-free KSG with the conditioner block compressed by PCA to 2 / 3 columns; same keys as `ng_free` |
| `shifted_null/seed_{N}/sub-{id}_ng_free_pca{2,3}_connectivity.npz` | Shifted calibration control for the PCA arms (seeds 1-3, first window per trial) |
| `pca_control_flag_rate_by_seed.csv` | `real_data_te/analyze_pca_controls.py`: flag rate per run x arm (Method 3, NG-free, CP2/3, PCA2/3) x group, Wilson 95% CI |
| `pca_control_raw_te_offset.csv` | mean raw TE, mean null mean and mean ETE per run x arm x group (is the CP raw-TE offset CP-specific?) |
| `pca_control_arm_agreement.csv` | window x pair comparison of PCA vs NG-free and PCA vs CP of the same size (raw-TE Spearman, mean offset, subjects with lower raw TE, flag overlap) |
| `pca_control_real_vs_shifted_paired.csv` | per-subject real minus shifted flag rate with Wilcoxon p, every arm |
| `pca_control_h1_expert_vs_novice.csv` | subject-mean ETE / raw TE, Mann-Whitney per connection, BH-FDR within arm and measure |

#### Real-data preprocessing and null-availability audit (`real_data_audit/`)

Entry 06 steps 2-3. Code: `scripts/real_data_te/audit_preprocessing_te.py`, `audit_subject_quality.py`, `audit_short_channel_contamination.py`. Read-only on Stage B/D outputs.

| File | Meaning |
|---|---|
| `window_features.csv` | per analyzed window x ROI: lag-1 autocorrelation and 1/e delay (signal and envelope), 95% bandwidth f95, effective sample size, DC ratio of the envelope, envelope-signal correlation, spike z, shared-structure measures (mean absolute cross-ROI correlation, PC1 share) |
| `subject_recording_checks.csv` | per subject: trailing-zero and flat-run checks (ROI series and raw FIF), ROI cache vs FIF re-extraction, rPCA flagged channels / iterations / components, post-rPCA 0.5-s OD changes against the 5-OD threshold, spectral power fractions, pre/post short-channel-regression shared structure |
| `stage_b_regression_effect.csv` | short-channel regression effect per subject (variance removed, shared structure before/after) |
| `short_channel_contamination.csv` | per subject: short channels with broadband noise, whether they are in `info['bads']`, mean-short regressor spectrum, long-channel high-frequency power before and after the regression |
| `short_channel_counterfactual.csv` | in-memory re-run of the B6 regression with bad short channels removed from the regressor: high-frequency share of good long channels, original vs corrected. Nothing is written into `outputs/stage_b_processed/` |
| `subject_quality_vs_null_availability.csv` | per subject: data features next to null availability (basis for the Spearman table) |
| `null_availability_by_group.csv`, `null_availability_group_sensitivity.csv` | Expert vs Novice null availability and flag rates, with and without R3 and the unstable-null subjects |
| `null_availability_manski_bounds.csv` | flag-rate bounds if the missing nulls were all false or all true |
| `null_availability_pair_auc.csv`, `null_availability_subject_correlations.csv`, `null_availability_logistic.json` | which data features separate unavailable from available nulls (AUC, Spearman, cluster-robust logistic regression) |
| `group_roi_panel_null_availability_vs_quality.png` | null availability against data quality features, per subject and per window |

#### Semi-synthetic injection on real data (`injection_real_data/`)

Entry 06 step 1. Protocol (frozen before the main run): `docs/TE_INJECTION_PROTOCOL.md`. Code: `scripts/injection/`.

| File | Meaning |
|---|---|
| `PROTOCOL_RUN.json` | parameters, strengths, pairs, lag, draws and source hashes of the main run |
| `records/sub-{id}_{base}_{SRC-TGT or baseline}_a{strength}.csv` | one row per subject x trial x evaluated pair x arm: injected variance fraction, injection status, role (baseline / forward / reverse), raw TE, ETE, null mean, p, and the NaN reason when unavailable |
| `detection_rate_by_strength.csv` | arm x scope x forward/reverse x strength: tests, availability, flags, flag rate, Wilson and subject-bootstrap CIs (`scripts/injection/analyze_injection_te.py`) |
| `minimum_detectable_strength.csv` | smallest grid strength meeting the pre-registered rule, per arm and scope |
| `paired_statistic_shift.csv` | ETE and raw-TE shift versus strength 0 on identical windows, d' = median shift / baseline SD |
| `unavailable_reasons.csv` | counts of NaN reasons per arm, role and strength |
| `linear_reference_records.csv`, `linear_reference_summary.csv` | conditional-Granger reference on the same injected windows (signal and envelope, 25 Hz and 5 Hz) (`scripts/injection/linear_reference.py`) |
| `group_te_panel_injection_detection_vs_strength.png` | detection rate against strength per arm: pooled, Expert, Novice, unstable-null subjects, reverse pair, linear reference |

Logs: `logs/injection_main_real.log`, `logs/injection_linear_reference.log`, `logs/pca_real_*.log` (stdout of the detached runs).

#### Expert vs Novice discrimination, all methods (`group_discrimination/`)

Nov 9 next steps, Track 1 (`docs/notebook/11_9_next_steps.md`). Reanalysis of saved per-subject outputs of every method; no TE recomputed. Code: `scripts/group_discrimination/` (`run_discrimination.py`, shared stats in `classify.py`, loaders in `features.py`). `--short-channel-fix` writes the same files into `outputs/short_channel_fix/stage_e_transfer_entropy/expert-novice/group_discrimination/`, reading only the methods re-run in that tree.

| File | Meaning |
|---|---|
| `classification_subject_level.csv` | one row per method x measure (raw / ETE) x window strategy (`all`, `first`, `equal2`) x feature set (`te20`, `ai10`, `strength`) x classifier (logistic, LDA, linear SVM) x control (`none`, `resid_duration`, `baseline`): leave-one-subject-out accuracy, balanced accuracy, AUC, F1, confusion counts, permutation p (exact over all balanced relabelings for the primary test, controls and baselines; 200 random otherwise), permutation 95th-percentile AUC. `primary=True` rows (logistic, te20, `first`, ETE where available) carry `q_auc_fdr_bh_primary` |
| `omnibus_expert_vs_novice.csv` | network-level test: distance between standardized group mean vectors, exact permutation p, per method x measure x strategy x feature set |
| `effect_sizes_per_connection.csv` | Cliff's delta and Hedges' g (Expert minus Novice) with stratified bootstrap 95% CIs, Mann-Whitney p and BH q, per method x measure x strategy (`first`, `all`) x connection |
| `classification_window_level.csv` | exploratory: every window a row, folds hold out a whole subject, subject weights equalized |
| `method_agreement_effect_size.csv` | Spearman correlation between methods' 20-connection Cliff's delta vectors (`first` strategy) |
| `baseline_features.csv` | per subject x strategy: mean trial duration, window count, per-ROI HbO variance and envelope mean (cache for the baselines) |
| `discrimination_summary.json` | primary results, duration-residualized results, baselines, omnibus, count of exploratory p <= .05 |
| `cross_method_te_bar_classification_auc.png` | Zero-origin LOSO AUC bars per method and window strategy; dashed 0.50 reference, numeric AUC labels, permutation 95th-percentile ticks, unadjusted-p stars, and window-choice rationale (presentation updated 2026-11-19; numerical results unchanged). Previous rendering preserved as `cross_method_te_bar_classification_auc_before_20261119.png`. Display scope (2026-11-19): linear GC, Method 3, and NG-free full/CP/PCA; Phases 1–4 omitted. Previous rendering with all phases preserved with suffix `_with_phases_20261119.png`. |
| `cross_method_te_heatmap_effect_size.png` | Cliff's delta, methods x 20 connections (`first`) Display scope (2026-11-19): linear GC, Method 3, and NG-free full/CP/PCA; Phases 1–4 omitted. Previous rendering with all phases preserved with suffix `_with_phases_20261119.png`. |
| `cross_method_te_heatmap_method_agreement.png` | method agreement on the effect-size pattern Display scope (2026-11-19): linear GC, Method 3, and NG-free full/CP/PCA; Phases 1–4 omitted. Previous rendering with all phases preserved with suffix `_with_phases_20261119.png`. |
| `group_te_box_expert_vs_novice.png` | per-subject global mean connectivity by group, one panel per method |

### Simulation benchmark v2 — `outputs/stage_e_transfer_entropy/simulated/network_v2/`

Nov 9 next steps, Tracks 2 and 3. Generator: `scripts/simulation/network_sim.py` (DAG neural dynamics, canonical HRF with per-node jitter, narrowband shared physiology, drift, Stage B 0.5 Hz low-pass), cohorts `group_sim.py`, baselines `baselines.py`, runner `run_sim_benchmark.py`. Generated signals are not stored (reproducible from the seeds in the CSVs); `data/simulated/te_network_v2/` is used only when `make_cohort(save=True)`.

| File | Meaning |
|---|---|
| `edges5/edge_recovery_per_realization.csv` | 5-node graph, `clean` vs `realistic` noise, window length `n_samples` (1351 = real data, 5000 = long): per realization x method TP/FP/FN/TN, AUPRC, false positives on indirect (chain / common-driver) and unrelated pairs |
| `cohort/chunks/effect_{e}_chunk_{NN}.pkl` | cache of one 13-subject chunk (7 Experts + 6 Novices) per effect size, written by `pace/pace_sim_cohort_job.sh` array tasks or an interrupted local run; merged into the file below |
| `cohort/features_effect_{e}.npz` | per simulated subject: group, total windows, subject edge weights, mean first-window connectivity per method (`feat_{method}`, 20 connections) |
| `cohort/group_classification.csv` | S2 (130 subjects) and 10 disjoint S1 cohorts (13 subjects): LOSO AUC, balanced accuracy, permutation p, omnibus p per method and effect size; `baseline_duration` = window count only |
| `cohort/group_edge_effect_sizes.csv` | Cliff's delta on the two planted group-difference edges per cohort and method |
| `scaling/edge_recovery_vs_nodes.csv` | 20 and 120 nodes: screening recall of the top-4 parent pre-selection, per method TP/FP/FN/TN, F1, AUPRC, run time |
| `simulation_summary.json` | aggregated F1 / AUC tables behind the three figures |
| `visualizations/cross_method_te_bar_edge_f1.png` | 5-node F1 and false-positive rate per method, clean vs realistic |
| `visualizations/cross_method_te_lines_auc_vs_effect_size.png` | group-classification AUC vs planted effect size, 13 vs 130 subjects |
| `visualizations/cross_method_te_lines_f1_vs_nodes.png` | edge-recovery F1 vs node count against the 0.70-0.80 target |

Logs: `logs/sim_edges5.log`, `logs/sim_edges5_5000.log`, `logs/sim_scaling.log`, `logs/sim_cohort.log`, `logs/group_discrimination_run.log`.

#### Signed-HbO / Hilbert-amplitude pilot (`representation_pilot/`)

Research-only paired representation diagnostic, notebook entry 07. Runner:
`scripts/injection/run_representation_pilot.py`; checks:
`scripts/injection/test_representation_pilot.py`. It reuses the v2 HbO simulator,
delayed-copy injection, NG-free pair assembly/scaling and KSG estimator. Histories
are fixed diagnostic controls; this is not a replacement production analysis.
There are no surrogate p-values, edge F1 scores or subject classifiers in this run.

| File | Meaning |
|---|---|
| `protocol.json` | ten seeds, strength grid, 25 Hz sampling, fixed histories, common training-derived temporal exclusion, noise parameters and source hashes; injection coefficient and centering are calibrated on training and frozen on evaluation |
| `window_records_{1351 or 5000}.csv` | one row per seed x strength x signed/envelope representation x forward/reverse direction; observed KSG CMI, held-out linear log MSE-ratio gain, separate availability/reasons, aligned rows, eligible neighbors, dimensions and actual injection gain/evaluation strength |
| `native_controls.csv` | existing native positive-envelope edge/null controls, independent training/evaluation fixtures, forward/reverse statistics, availability and analytic scalar CMI reference |
| `summary.json` | per-condition medians, paired changes from no injection, seed interquartile ranges, coverage and comparisons matched across both representations and their baselines; includes protocol and limitations |
| `cross_method_te_lines_representation_injection.png` | forward statistic change versus injection strength, signed HbO versus Hilbert amplitude, panels for KSG/held-out linear reference and each recording length; bands are seed interquartile ranges, not confidence intervals |

#### Signed-signal history and null checks (`history_calibration/`)

Research-only follow-up to entry 07: `scripts/injection/run_history_calibration.py`,
`test_history_calibration.py` and `plot_history_calibration.py`. Reuses the paired
HbO recordings and KSG estimator, with four history dimensions (3/5/6/11) and
two gaps to the latest target/other-region histories (1/25 samples). Gaussian
controls have known CMI. Signed AR controls have known independent or observed
shared-driver nulls; they are not a validation of the null on real HbO.

| File | Meaning |
|---|---|
| `protocol.json` | history grid, repeat counts, 39 null draws, fixed alpha, signed AR control law and source hashes; rejects mixing changed source/protocol outputs |
| `history_records.csv` | per seed x length x case x strength x history: KSG statistic and availability, estimator dimension, held-out target-only/conditioned/full MSE and R², source incremental prediction gain, and Gaussian CMI truth |
| `calibration_records.csv` | checkpointed per replicate x control x coupling x history x oracle/fitted null: observed CMI, requested/valid surrogate counts, plus-one p-value, 5% decision, unavailable reason and null parameters |
| `summary.json` | history medians and paired changes, null false-alarm/detection fractions among valid tests with requested/valid denominators and exact 95% binomial intervals, provenance and limits |
| `cross_method_te_panel_history_dimension.png` | Gaussian estimator bias and HbO injection response versus dimension; own-target predictability and incremental source gain versus history gap |
| `cross_method_te_panel_signed_null_calibration.png` | independent/shared-driver AR false alarms against nominal 5%, and operational detection yield (detected / all requested replicates, including unavailable tests) versus source coefficient, oracle versus fitted signed null; exact binomial intervals |

Log: `logs/te_history_calibration.log`. Run long jobs in a detached screen session.

#### Smooth waveform / amplitude controls (`smooth_representation_controls/`)

Research-only follow-up to entries 07–08. Runner:
`scripts/injection/run_smooth_representation_controls.py`; summaries/figures:
`scripts/injection/summarize_smooth_representation_controls.py`; scientific
checks: `scripts/injection/test_smooth_representation_controls.py`.
Frozen design: `docs/TE_SMOOTH_REPRESENTATION_PROTOCOL.md`.
The directory is under `outputs/stage_e_transfer_entropy/simulated/network_v2/`.
This tests a one-second-gap, 11D KSG diagnostic on smooth defined AR(2)
waveforms and constructed amplitude modulation, not production Method 3/CP2,
neural HRF connectivity, real-data injections or subject classification.

- `protocol.json`: control laws, sample rate, histories, common training-selected
  exclusion, seed counts, 39 draws, stability margin and immutable source hashes.
- `calibration_records.csv`: checkpointed seed × observation law × coupling ×
  signed/envelope × null model; requested/valid draws, statistic, p-value,
  availability reason, fitted parameters, target spectrum, held-out prediction
  and modulation-envelope recovery correlation.
- `ar1_stability_audit.csv`: common-range reduced versus full-fit/remove-source
  fits on entry 08's twenty strong-coupling training seeds; target AR coefficient,
  margin pass/fail, fitted source coefficient, innovation SD and residual ACF.
- `waveform_population_cmi.csv`: population signed-waveform Gaussian CMI for
  precisely the scored histories, using converged impulse-response covariance;
  conditional variances and truncation length. Not envelope-information truth.
- `summary.json`: primary per-condition requested/available/rejected counts,
  false-alarm/detection fractions, exact 95% intervals and operational yields.
- `analysis_summary.json`: audited primary summary plus matched signed/envelope
  decisions, discordant counts and verification metadata.
- `verification.json`: source hashes, unique record counts, exact configuration,
  summary recomputation, p-value resolution and availability checks.
- `cross_method_te_panel_smooth_null_calibration.png`: no-direct-edge false
  alarms and strong-edge detection, signed versus envelope, both observation
  laws, exact 95% binomial intervals. Detection denominator includes unavailable
  tests; false alarms use available tests. Amplitude-law null is oracle-only.
- `cross_method_te_lines_smooth_population_bias.png`: known waveform CMI versus
  median finite-sample signed KSG estimate across direct coefficients.

Log: `logs/te_smooth_representation_controls.log`; long work runs in detached
screen. No historical output directory or production setting is replaced.

#### HRF-like timescale comparison (`timescale_comparison/`)

Research-only follow-up to entry 09 and the requested signed-HbO/envelope
comparison. Under `outputs/stage_e_transfer_entropy/simulated/network_v2/`.
Frozen design: `docs/TE_TIMESCALE_COMPARISON_PROTOCOL.md`. Code:
`scripts/injection/timescale_controls.py`, `run_timescale_comparison.py`,
`summarize_timescale_comparison.py`, and `test_timescale_comparison.py`.
The fixture includes heterogeneous HRFs, observed/hidden neural drivers, hidden
systemic physiology/drift, measurement noise and the existing offline low-pass.
Gaps are 0.04/0.20/0.48/1/2 seconds at 25 Hz, with fixed histories/source lag.

- `protocol.json`: immutable counts, physical configuration, primary one-second
  gap, null/cohort definitions and source hashes; rejects incompatible resumes.
- `leakage_audit.csv`: future-only perturbation test under offline/causal
  low-pass and signed/full-window-Hilbert features at five offsets; changes to
  nominally past features are dependence demonstrations in arbitrary units,
  not estimated real-data information loss.
- `calibration_records.csv`: checkpointed case × gap × representation × null
  model; observed KSG, requested/valid draws, p-value, rejection, availability
  reasons, temporal exclusion, fitted parameters and held-out prediction metrics.
- `calibration_summary.json`: requested/available/rejected counts, exact
  false-alarm/detection intervals, operational yield and descriptive medians.
  Neural oracle covers all gaps; fitted signed AR(2) is challenged at one second.
- `cohort_design.csv`: independent synthetic subject labels and fixed classifier
  train/test assignment. Recording lengths and trial counts are equal by group.
- `cohort_records.csv`: observed TE per synthetic subject × planted coefficient
  × trial × three preset connections × gap × representation, with missing reasons.
- `cohort_coverage.csv`: requested/common-valid trials and included/excluded
  subjects; at least two jointly available trials required, no zero-filled profiles.
- `subject_profiles.csv`: mean forward/reverse/unrelated TE over identical
  jointly valid trials for every compared gap, representation and coefficient.
- `classification_predictions.csv`: held-out subject scores for each fixed
  logistic model; no horizon selection or test-label tuning.
- `classification_summary.json`: held-out AUCs, conditional 2000-draw
  test-subject bootstrap intervals, paired signed-minus-envelope AUC differences,
  and coverage. Three diagnostic features, not a complete 20-edge pipeline rerun.
- `study_summary.json`: audited combined calibration/classification/leakage
  report, primary one-second results and fitted-model diagnostics.
- `verification.json`: provenance, record uniqueness/counts, p-value resolution,
  summary recomputation, subject separation and reproduction of held-out scores.
- `cross_method_te_panel_timescale_calibration.png`: oracle false alarms,
  operational detection at two planted strengths and target-own-history R²
  across history gaps; exact binomial intervals on rejection/detection panels.
- `cross_method_te_panel_timescale_auc.png`: duration-matched synthetic test AUC
  and paired representation differences at all five gaps; bands are stratified
  held-out-subject bootstrap intervals conditional on the fitted classifiers.
- `strict_two_trial_sensitivity/`: separate manifest, coverage, profiles,
  predictions and classification summary using exactly the earliest two common
  valid trials for each included subject, with the same subjects/models/splits;
  specified before AUC inspection to check equal retained observation time.
- `cross_method_te_panel_timescale_auc_fixed_trials.png`: AUC and paired
  representation differences for that strict two-trial sensitivity; same
  bootstrap interpretation as the main cohort figure.

Log: `logs/te_timescale_comparison.log`. Long computations run in detached
screen. This retrospective comparison does not validate real-time forecasting,
real Expert/Novice AUC, signed Method 3/CP2 or a production migration.

### Investigation of completed simulations and failure mechanisms

Root: `outputs/stage_e_transfer_entropy/simulated/network_v2/simulation_investigation_20261115/`.
Notebook: `docs/notebook/12_simulation_benchmarks_and_failure_mechanisms.md`.
Original simulation outputs are read-only; all added analyses are exploratory.

- `protocol.json`: frozen questions, cohort/recording-length diagnostic settings,
  original input hashes and main source hashes; rejects incompatible resumes.
- `archive_auc_replay.json`: exact replay of all 198 saved observed classification
  AUCs and internal chunk-to-NPZ aggregation checks. This does not reproduce the
  original permutation p-values or establish missing historical source provenance.
- `cohort_trial_coverage.csv`: all 780 effect/subject rows, original complete-case
  status, jointly valid trials and earliest-two-trial selection.
- `cohort_sensitivities.csv`: 1188 descriptive model/aggregation/feature-set/cohort
  records; ten shared stratified three-fold repetitions compare scores within
  each fitted fold. Oracle edge/weight controls are labeled explanatory.
- `cohort_investigation_summary.json`: coverage recovery and median/range across
  small cohorts; large-cohort results are one realization per effect.
- `duration_checkpoints/`: 20 immutable seed/noise checkpoints, source-preserving
  absent/present-edge counterfactual verification and training/evaluation hashes.
- `duration_dimension_records.csv`, `duration_dimension_summary.json`: 1280 paired
  observed estimates across duration, representation, history dimension/gap and
  direction; same-history linear source gains; no calibrated detection claims.
- `mechanism_trace.json`: one original subject/window regeneration, learned-history
  predictability, numerical replay errors and parent-screen capacity/F1 bounds.
- `missing_trial_trace.json`: reproduced E006 temporal-exclusion failure with four
  other valid trials, explaining ordinary-mean propagation of unavailable values.
- `investigation_summary.json`: combined completeness audit, results, evidence-ranked
  explanations, limitations and recommendations.
- `verification.json`: frozen hashes, unique row counts, exact AUC replay, dimensions,
  fixed exclusions, counterfactual checks and derived-artifact hashes.
- `completion_verification.json`: final documentation/canvas/test/output hash ledger.
- `figure_review_snapshot/`: preserved draft figure/verification before legend labels
  were corrected to show retained cohort counts.
- `cross_method_te_panel_simulation_cohort_audit.png`: original versus matched-trial
  shared-fold strong-effect classification, small- and large-cohort comparisons.
- `cross_method_te_panel_duration_dimension.png`: paired forward/reverse CMI changes
  at 54/200 s for both representations and history dimensions/gaps.
- `group_te_bar_simulation_screening.png`: true-edge retention by parent screening
  versus ideal top-four capacity, weighted by true-edge count.

Scripts: `scripts/simulation/{investigate_existing_benchmarks,run_duration_diagnostic,trace_benchmark_mechanisms,trace_missing_simulation_trial,summarize_simulation_investigation,test_simulation_investigation}.py`.
Logs: `logs/sim_investigation_{cohort,duration,trace,missing,summary,tests}.log`.
Long jobs run in detached screen. No production aggregation fix or historical
simulation rerun is implied. Realistic 120-node and the old full 5000-sample
edge-recovery runs remain incomplete; the new narrow duration check is separate.

### Real signed HbO versus envelope, NG-free paired research comparison

Root: `outputs/stage_e_transfer_entropy/expert-novice/real_signed_envelope_ng_free_20261115/`.
Protocol: `docs/TE_REAL_REPRESENTATION_PROTOCOL.md`; notebook entry 11.
Runner/audit/tests: `scripts/real_data_te/{audit_representation_inputs,run_representation_comparison,test_representation_comparison,summarize_representation_comparison}.py`.

- `input_audit.json`: explicit corrected/frozen subject routing, FIF/config/ROI
  hashes, ROI extraction replay errors, trial lengths, polarity and old-output completeness.
- `protocol.json`: immutable pre-outcome design and source/input hashes.
  `protocol_pre_execution_v1.json` preserves the initial source snapshot before
  a bootstrap-indexing test fix; no TE/classification outcomes preceded that fix.
- `subjects/sub-{id}.json`: per-window, per-representation observed TE, physical
  dimensions/exclusion, explicit failure reasons, training/evaluation intervals
  and hashes, matched-window signal baselines. Checkpoints reject incompatible resumes.
- `window_features.csv`: all requested observed-TE rows, including unavailable
  estimates and structurally missing ROIs; no zero-filling or signed p-values.
- `window_provenance.json`: disjoint processed training/evaluation windows,
  representation-specific training ACF delays and common uncapped exclusion.
- `baselines.json`: duration/window count, ROI presence, matched-window variance
  and envelope mean for fixed-classifier diagnostic comparisons.
- `subject_features.csv`, `loso_predictions.csv`: paired subject aggregation,
  training-fold-only imputation/scaling and held-out decision scores.
- `primary_permutation_{signed,envelope}.json`: refitted LOSO AUC under every
  balanced nonidentity subject-label relabeling for the primary comparison.
- `study_summary.json`: primary one-second, one-trial real-data AUC; two-trial,
  40-ms and common-three-ROI sensitivities; paired fixed-score bootstrap intervals,
  exact primary label-permutation p-values, coverage and baseline AUCs.
- `envelope_baseline_replay.json`: unchanged learned-history envelope replay
  against A1/R8/R11 stored outputs, separate from the fixed-history research arm.
- `verification.json`: immutable hashes, requested/available counts, scientific
  invariants and independent refits of all 16 reported classifiers.
- `b6_provenance_replay.json`: read-only replay of corrected short-channel OLS
  from saved B5 files for all five affected subjects; corrected FIF equality
  after float32 rounding, excluded-channel identities and input/source hashes.
  Runner: `scripts/real_data_te/verify_representation_preprocessing.py`.
- `posthoc_validation_audit/`: explicitly post-outcome child protocol, summary,
  exact primary label-permutation arrays and verification for held-Expert/Novice
  pair ranking within shared fitted models. It diagnoses pooled LOSO class-balance
  effects without replacing the primary endpoint. Runner/tests:
  `scripts/real_data_te/{diagnose_representation_validation,test_representation_validation}.py`.
- `cross_method_te_panel_real_representation_auc.png`: real signed/envelope LOSO
  AUC and descriptive fixed-score bootstrap intervals, both gaps and ROI scopes.
- `group_te_bar_real_representation_coverage.png`: minimum eligible-neighbor
  counts for both trial windows under the common training-derived exclusion.

Logs: `logs/real_representation_{audit,preflight,comparison,tests,final_tests,verification,b6,lpo}.log`.
Long jobs run in detached screen. This parallel study preserves production and
historical outputs; real discrimination does not establish true edge recovery.

### Stage B short-channel fix sensitivity tree — `outputs/short_channel_fix/`

**2026-11-15 completeness audit:** the descriptions below state the intended
mirror layout, not verified completion. Corrected FIF/ROI inputs exist for all
five affected subjects, but corrected R3 NG-free/Method 3/CP2 TE files and the
unaffected-subject links are absent. The paired representation study above uses
explicit per-subject input routing and computes its own TE; it does not assume
this tree contains a completed 13-subject classification rerun.

Top-level on purpose: it mirrors Stage B, D and E for the re-run after excluding bad short channels from the B6 regressor (`config.yaml` `stage_b.short_channel_regression.exclude_bad_short_channels`). The frozen trees are untouched. Code: `scripts/real_data_te/rerun_short_channel_fix.py`. GC and Phase 4 are recomputed for all 13 subjects with the current code (unaffected subjects from the frozen Stage B inputs), because the frozen GC (March) and Phase 4 (August) files predate code changes. The Method 3 / NG-free / CP2 files of unaffected subjects are symlinks to the frozen files (same code version).

| Path | Meaning |
|---|---|
| `config_short_channel_fix.yaml` | generated config with `paths.stage_b_outputs`, `paths.stage_d_outputs` and the Stage E `output_root` pointed here |
| `stage_b_processed/processed_data/expert-novice/` | fixed B6 output for R3, R11, R5, R8, R1 (replayed from the saved B5 MBLL files) |
| `stage_b_processed/b6_fix_check.csv` | replay check (`old_behaviour_corr` = 1 means the replay reproduces the frozen file with the fix off), high-frequency share before/after, correlation with the frozen signal |
| `stage_d_granger/linear_gc/expert-novice/{roi_signals,gc_connectivity}/` | ROI signals and GC, all 13 subjects |
| `stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free/` | Method 3, NG-free and CP2 for the fixed subjects (others linked) |
| `stage_e_transfer_entropy/expert-novice/phase_4_amplitude_dste/te_connectivity/` | Phase 4 raw amplitude dSTE, all 13 subjects |
| `stage_e_transfer_entropy/expert-novice/group_discrimination/` | Track 1 discrimination files (same names as the frozen `group_discrimination/`) on the fixed tree |

Logs: `logs/short_channel_fix_te.log`, `logs/short_channel_fix_p4.log`, `logs/short_channel_fix_gc.log`.

---

## 5. Shared statistics CSVs (every connectivity method)

Same four tests, same column ideas, so GC and TE phases are comparable.

| File | Hypothesis | Read it as |
|---|---|---|
| `normality_test.csv` | Shapiro–Wilk | Whether H1 may use a t-test; usually it may not (small n) → Mann–Whitney |
| `H1_expert_vs_novice.csv` | Expert TE/GC ≠ Novice | The group-difference test. `significant` is BH-FDR across connections. With n=13 this is almost always empty — that is expected, not a pipeline failure |
| `H0_within_trial_stability.csv` | Windows of one trial agree | ANOVA across windows |
| `HIV_across_trial_stability.csv` | The five FLS trials agree | ANOVA across trials |

---

## 6. Rules for new outputs

1. Put the file in the existing artifact-class folder (`visualizations/`,
   `statistics/`, `group/`, …). Do not invent a new top-level `outputs/`
   folder without updating this document and `config.yaml`.
2. Name figures with `{scope}_{measure}_{view}_…` from §2.1.
3. Name data with the frozen schema in §2.4.
4. Hardcode the filename as a string next to `savefig` / `to_csv` / `np.savez`
   (or a small `*_FILENAME` constant at the top of the script). Do not
   assemble names from leftover abbreviations (`p4_`, `grouped`).
5. If you add a figure, add one row to the matching table in §3 or §4 of
   this file in the same PR.
6. Progress docs (`docs/TRANSFER_ENTROPY_PROGRESS.md`) may still cite
   **legacy** names from when a task was completed. This file wins when
   names disagree.

### Prepared PACE run: realistic 120-node scaling (2026-11-19)

Prepared, not submitted by the agent. Launcher: `pace/pace_sim_scaling_job.sh`; wrapper: `scripts/simulation/run_pace_scaling.py`. Reuses the historical generator, top-four screen, 1351-sample windows, weight 1.0, 19 surrogate draws, and two realizations (seeds 62000/62001). Requests four CPUs, 8 GB, and a three-hour limit on `inferno` using the existing `mbelab` environment.

Each submission writes `outputs/stage_e_transfer_entropy/simulated/network_v2/pace_scaling_realistic_120_<JOBID>/`: `protocol.json` records settings and source/config hashes before computation; `run_status.json` records running/complete/failed; `scaling/edge_recovery_vs_nodes.csv` holds eight method/realization rows after both realizations finish; `simulation_summary.json` and `visualizations/` summarize that run only. Existing run directories are refused. Logs: `logs/sim120_realistic_<JOBID>.{out,err}`. Original scaling results are not overwritten or merged automatically.
