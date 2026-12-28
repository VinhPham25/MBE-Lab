"""NetSim-style directed-network simulator for fNIRS-like signals (simulation benchmark v2).

Generative model, per trial, at fs = 25 Hz (the real pipeline rate):
  1. neural level   z_i(t) = a_i z_i(t-1) + sum_{j->i} w_ji f_ji(z_j(t - lag_ji)) + e_i(t)
                    f = identity (linear edge) or (z^2 - 1)/sqrt(2) (quadratic edge), e ~ N(0, 1);
                    DAG simulated in topological order, every node standardized (a_i = 0.5)
  2. hemodynamics   h_i = HRF_i * z_i  (canonical double gamma; per-node onset jitter)
  3. measurement    y_i = h_i / sd(h_i) + g_i * physio(t) + drift_i(t) + measurement noise
                    physio = shared narrowband cardiac (~1 Hz), respiratory (~0.25 Hz), Mayer (~0.1 Hz)
  4. Stage B2       3rd-order Butterworth low-pass at 0.5 Hz, zero phase (removes cardiac)

Ground truth = the neural graph. Indirect paths (chains, common drivers) are NOT edges.
HRF jitter and shared physiology are the two fNIRS-specific confounds: the first blurs lag
order between nodes, the second is a common driver of every node.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gamma

FS = 25.0


@dataclass
class Graph:
    n_nodes: int
    edges: list = field(default_factory=list)   # (src, tgt, lag_samples, weight, kind)
    self_coef: np.ndarray | None = None
    modules: np.ndarray | None = None

    def adjacency(self):
        A = np.zeros((self.n_nodes, self.n_nodes), bool)
        for s, t, *_ in self.edges:
            A[s, t] = True
        return A

    def weights(self):
        W = np.zeros((self.n_nodes, self.n_nodes))
        for s, t, _, w, _ in self.edges:
            W[s, t] = w
        return W

    def to_json(self):
        return dict(n_nodes=self.n_nodes,
                    edges=[[int(s), int(t), int(l), float(w), k] for s, t, l, w, k in self.edges],
                    self_coef=None if self.self_coef is None else [float(a) for a in self.self_coef],
                    modules=None if self.modules is None else [int(m) for m in self.modules])


@dataclass
class Noise:
    physio_gain: float = 0.3        # shared physiology left after short-channel regression (vs unit HRF signal)
    cardiac_hz: float = 1.0
    resp_hz: float = 0.25
    mayer_hz: float = 0.1
    drift_gain: float = 0.3
    meas_sd: float = 0.3
    hrf_jitter_s: float = 0.5       # per-node HRF onset shift (sd, seconds)

    def to_json(self):
        return asdict(self)


def five_node_graph(rng, weight=0.35, lag_range_s=(1.0, 3.0)):
    """5-ROI base graph standing in for LPFC, CPFC, RPFC, LM1, SMA (0..4).

    Directed edges: a PFC -> motor chain plus one quadratic and one lateral link, so the 20 pairs
    contain direct edges, an indirect (chain) pair and a common-driver pair.
      LPFC->LM1 (lin), CPFC->SMA (lin), SMA->LM1 (lin), RPFC->CPFC (quad), LPFC->RPFC (lin)
    Indirect only: CPFC->LM1 (via SMA), RPFC->SMA (via CPFC), LPFC->CPFC (via RPFC).
    """
    spec = [(0, 3, "linear"), (1, 4, "linear"), (4, 3, "linear"), (2, 1, "quadratic"), (0, 2, "linear")]
    edges = [(s, t, _lag(rng, lag_range_s), weight, k) for s, t, k in spec]
    return Graph(5, edges, self_coef=np.full(5, 0.5))


def modular_graph(n_nodes, rng, n_modules=None, in_degree=2.5, p_within=0.8, weight=0.35,
                  quad_frac=0.2, lag_range_s=(1.0, 3.0)):
    """Sparse modular directed acyclic graph (no self loops, no reciprocal pairs).

    A random node ranking makes it a DAG (simulated in topological order). Each node draws
    Poisson(in_degree) parents among lower-ranked nodes, mostly from its own module, so chains
    and common drivers arise naturally. Total input weight per node is capped at 1.
    """
    n_modules = n_modules or max(1, int(round(n_nodes / 15)))
    modules = np.sort(rng.integers(0, n_modules, n_nodes))
    rank = rng.permutation(n_nodes)
    edges, used = [], set()
    for t in range(n_nodes):
        k = rng.poisson(in_degree)
        lower = [s for s in range(n_nodes) if rank[s] < rank[t]]
        if not lower:
            continue
        same = [s for s in lower if modules[s] == modules[t]]
        other = [s for s in lower if modules[s] != modules[t]]
        for _ in range(k):
            pool = same if (rng.random() < p_within and same) or not other else other
            s = int(rng.choice(pool))
            if (s, t) in used:
                continue
            used.add((s, t))
            kind = "quadratic" if rng.random() < quad_frac else "linear"
            edges.append((s, t, _lag(rng, lag_range_s), weight, kind))
    edges = _cap_input(edges, n_nodes, max_total=1.0)
    return Graph(n_nodes, edges, self_coef=np.full(n_nodes, 0.5), modules=modules)


def _lag(rng, lag_range_s):
    return int(round(rng.uniform(*lag_range_s) * FS))


def _cap_input(edges, n_nodes, max_total):
    total = np.zeros(n_nodes)
    for _, t, _, w, _ in edges:
        total[t] += abs(w)
    out = []
    for s, t, l, w, k in edges:
        scale = min(1.0, max_total / total[t]) if total[t] > 0 else 1.0
        out.append((s, t, l, w * scale, k))
    return out


def canonical_hrf(fs=FS, duration_s=30.0, shift_s=0.0):
    """SPM double gamma (peak 6 s, undershoot 16 s, ratio 1/6), optionally delayed by shift_s."""
    t = np.arange(0, duration_s, 1 / fs) - shift_s
    t = np.clip(t, 0, None)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0
    h[t <= 0] = 0
    return h / np.abs(h).sum()


def topological_order(graph):
    parents = {t: set() for t in range(graph.n_nodes)}
    for s, t, *_ in graph.edges:
        parents[t].add(s)
    order, done = [], set()
    while len(order) < graph.n_nodes:
        ready = [t for t in range(graph.n_nodes) if t not in done and parents[t] <= done]
        if not ready:
            raise ValueError("graph has a directed cycle")
        order += ready
        done |= set(ready)
    return order


def simulate_neural(graph, n_samples, rng, weights=None, burn=500):
    """Neural-level dynamics on a DAG, node by node in topological order.

    z_t = lfilter(1, [1, -a_t], e_t + sum_parents w f(z_parent(t - lag))); every node is
    standardized before it drives its children, so a weight means the same at every depth.
    weights: optional (n, n) matrix overriding the graph weights (subject/group effects).
    """
    from scipy.signal import lfilter
    n = graph.n_nodes
    W = graph.weights() if weights is None else weights
    a = graph.self_coef if graph.self_coef is not None else np.full(n, 0.5)
    T = n_samples + burn
    z = np.zeros((n, T))
    incoming = {t: [] for t in range(n)}
    for s, t, l, _, k in graph.edges:
        if W[s, t] != 0:
            incoming[t].append((s, l, W[s, t], k))
    for t in topological_order(graph):
        u = rng.standard_normal(T)
        for s, l, w, k in incoming[t]:
            x = np.zeros(T)
            x[l:] = z[s, :-l]
            if k == "quadratic":
                x = (x * x - 1.0) / np.sqrt(2.0)
            u += w * x
        v = lfilter([1.0], [1.0, -a[t]], u)
        z[t] = (v - v.mean()) / v.std()
    return z[:, burn:]


def _narrowband(n_samples, rng, f0, half_width):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, [max(f0 - half_width, 0.005), f0 + half_width], btype="band", fs=FS, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(n_samples))
    return x / x.std()


def physiology(n_samples, rng, noise):
    """Shared systemic physiology as narrowband random processes (not pure sinusoids)."""
    cardiac = _narrowband(n_samples, rng, noise.cardiac_hz, 0.1)
    resp = _narrowband(n_samples, rng, noise.resp_hz, 0.05)
    mayer = _narrowband(n_samples, rng, noise.mayer_hz, 0.03)
    p = 0.5 * cardiac + 0.7 * resp + 1.0 * mayer
    return p / p.std()


def stage_b_lowpass(y, lpf=0.5):
    """Stage B2 equivalent: 3rd-order Butterworth low-pass, zero phase, no high-pass."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(3, lpf, btype="low", fs=FS, output="sos"), y, axis=-1)


def measure(z, rng, noise, hrf_shifts_s=None):
    """Neural -> fNIRS-like observation (HRF, shared physiology, drift, white noise, Stage B LPF)."""
    n, T = z.shape
    shifts = np.zeros(n) if hrf_shifts_s is None else hrf_shifts_s
    y = np.empty_like(z)
    phys = physiology(T, rng, noise)
    t = np.linspace(-1, 1, T)
    for i in range(n):
        h = fftconvolve(z[i], canonical_hrf(shift_s=shifts[i]))[:T]
        h = (h - h.mean()) / h.std()
        drift = noise.drift_gain * (rng.standard_normal() * t + 0.5 * rng.standard_normal() * (t ** 2 - 1 / 3))
        y[i] = (h + noise.physio_gain * rng.uniform(0.5, 1.5) * phys + drift
                + noise.meas_sd * rng.standard_normal(T))
    return stage_b_lowpass(y)


def simulate_trial(graph, n_samples, rng, noise=Noise(), weights=None, hrf_shifts_s=None):
    """One continuous trial (n_nodes, n_samples). HRF warm-up is simulated and discarded."""
    warm = int(30 * FS)
    z = simulate_neural(graph, n_samples + warm, rng, weights)
    return measure(z, rng, noise, hrf_shifts_s)[:, warm:]


def indirect_pairs(adjacency):
    """Pairs connected only through a path of length >= 2, or sharing a parent (common driver)."""
    A = adjacency.astype(int)
    n = len(A)
    reach = A.copy()
    power = A.copy()
    for _ in range(n):
        power = (power @ A > 0).astype(int)
        reach |= power
    common = (A.T @ A > 0)
    out = (reach.astype(bool) | common) & ~adjacency.astype(bool)
    np.fill_diagonal(out, False)
    return out
