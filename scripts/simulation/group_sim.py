"""Simulated Expert/Novice cohorts with a planted, known group difference.

Both groups share the 5-node base graph (network_sim.five_node_graph). The group difference
lives on a known edge subset (GROUP_EDGES): Expert weight = base * (1 + effect * multiplier).
  SMA -> LM1   multiplier +1.0  (stronger in Experts)
  LPFC -> LM1  multiplier -0.5  (weaker in Experts)
so the groups differ in pattern, not just in global connectivity level. effect = 0 is the null.

Subject random effects: every edge weight x lognormal(0, subject_sd); per-subject per-node HRF
onset shift ~ N(0, hrf_jitter_s), fixed across that subject's trials; physiology gain varies.

Windows per trial copy the real Expert-Novice cohort (Experts 1-2 per trial, Novices 2-6), so
the window-count confound of the real data is reproduced. Trial length = n_windows * 1350 + 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simulation import network_sim as N

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/simulated/te_network_v2"
GROUP_EDGES = {(4, 3): 1.0, (0, 3): -0.5}
REAL_WINDOWS = {  # windows per trial, real Expert-Novice cohort (13 analyzed subjects)
    "Expert": [[2, 2, 2, 1, 1], [1, 1, 1, 1, 1], [2, 2, 1, 1, 1], [2, 2, 2, 2, 2], [1, 1],
               [2, 2, 2, 1, 2], [1, 1, 1, 1, 1]],
    "Novice": [[2, 2, 1, 2, 2], [2, 1, 2, 2, 1], [5, 4, 4, 4, 3], [2, 2, 2, 1], [3, 2, 3, 3, 3],
               [6, 4, 2, 2, 2]],
}
WIN = 1350


def group_weights(graph, effect):
    """(W_expert, W_novice) base matrices for a given effect size."""
    Wn = graph.weights()
    We = Wn.copy()
    for (s, t), m in GROUP_EDGES.items():
        We[s, t] = max(0.0, Wn[s, t] * (1 + effect * m))
    return We, Wn


def make_subject(graph, group, effect, rng, noise, windows_per_trial, subject_sd=0.25):
    We, Wn = group_weights(graph, effect)
    W = (We if group == "Expert" else Wn) * rng.lognormal(0.0, subject_sd, We.shape)
    shifts = rng.normal(0.0, noise.hrf_jitter_s, graph.n_nodes)
    sub_noise = N.Noise(**{**noise.to_json(), "physio_gain": noise.physio_gain * rng.uniform(0.6, 1.4)})
    trials = [N.simulate_trial(graph, n * WIN + 1, rng, sub_noise, weights=W, hrf_shifts_s=shifts)
              for n in windows_per_trial]
    return trials, W, shifts


def make_cohort(n_expert, n_novice, effect, seed, noise=N.Noise(), base_weight=0.7, name=None, save=True):
    """Generate a cohort; windows-per-trial lists are drawn from the real cohort with replacement
    (exactly the real lists when n_expert = 7 and n_novice = 6)."""
    rng = np.random.default_rng(seed)
    graph = N.five_node_graph(np.random.default_rng(12345), weight=base_weight)  # same graph for all
    subjects = []
    for group, n in (("Expert", n_expert), ("Novice", n_novice)):
        pool = REAL_WINDOWS[group]
        lists = pool if n == len(pool) else [pool[i] for i in rng.integers(0, len(pool), n)]
        for k, wl in enumerate(lists):
            trials, W, shifts = make_subject(graph, group, effect, rng, noise, wl)
            subjects.append(dict(id=f"{group[0]}{k + 1:03d}", group=group, trials=trials, W=W,
                                 hrf_shifts_s=shifts, windows_per_trial=wl))
    meta = dict(n_expert=n_expert, n_novice=n_novice, effect=effect, seed=seed, base_weight=base_weight,
                noise=noise.to_json(), graph=graph.to_json(),
                group_edges={f"{s}->{t}": m for (s, t), m in GROUP_EDGES.items()},
                window_samples=WIN + 1)
    if save and name:
        out = DATA / name
        out.mkdir(parents=True, exist_ok=True)
        for sub in subjects:
            np.savez_compressed(out / f"sub-{sub['id']}_sim.npz",
                                **{f"Tr_{i + 1}": tr for i, tr in enumerate(sub["trials"])},
                                weights=sub["W"], hrf_shifts_s=sub["hrf_shifts_s"],
                                group=np.array(sub["group"]),
                                windows_per_trial=np.array(sub["windows_per_trial"]))
        (out / "cohort_meta.json").write_text(json.dumps(meta, indent=2))
    return subjects, graph, meta
