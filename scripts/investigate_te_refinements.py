"""Read-only estimator ablations for choosing the next joint-TE refinement.

Production code/configuration are not modified. Known-lag and known-mediator
controls are diagnostics, not deployable graph-recovery procedures.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import yaml
from statsmodels.stats.multitest import multipletests

from validate_te_toy import ROOT, TE, load_module, json_safe
from validate_te_baseline import make_fixture


def window(case, seed, p4, config):
    x, _, _, _ = make_fixture(case, seed, 1351)
    _, _, metadata = p4.compute_amplitude_conditional_dste_matrix(x, config)
    return x, metadata


def fixed_test(x, y, z, lag, ete, params, common_start=300):
    crop = common_start - lag
    return ete.compute_pair_ete(x[crop:], y[crop:], [v[crop:] for v in z],
        lag, 4, params, seed=42)


def timing_controls(seeds, p4, ete, config):
    """Hold source/target symbols and support fixed while moving mediator lag."""
    rows = []
    params = config['stage_e_transfer_entropy']['phase_4']['ete']
    for seed in seeds:
        _, meta = window('chain', seed, p4, config)
        source, mediator, target = meta['symbol_seqs'][:3]
        conditions = {
            'production_pc1_at_50': meta['conditioner_symbols_per_pair'][(0, 2)],
            'mediator_symbol_at_50': [mediator],
            # In the single-lag table Z[t-50], shift by -25 to read mediator[t-25].
            # The common target-time crop ensures no wrap seam is accessed.
            'mediator_symbol_at_25': [np.roll(mediator, -25)],
        }
        for name, z in conditions.items():
            result = fixed_test(source, target, z, 50, ete, params)
            rows.append({'seed': seed, 'control': name, 'raw_te': result['raw_te'],
                         'ete': result['ete'], 'p_value': result['p_value']})
    return {'scope': 'Oracle source lag 50 and mediator lag 25; source/target symbols fixed. Single-mediator controls omit known independent nuisances, and are not a proposed separate-conditioning production branch.',
            'rows': rows}


def representation_controls(seeds, p4, ete, config):
    """Separate representation, spacing, and quantizer changes on quadratic data."""
    from conditional_te import quantize_pca_scores
    rows = []
    params = config['stage_e_transfer_entropy']['phase_4']['ete']
    for seed in seeds:
        x, meta = window('nonlinear_one_edge', seed, p4, config)
        amp, taus = p4.extract_amplitude_matrix(x, config)
        signed = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
        same_tau = [min(taus)] * len(x)
        signed_symbols, _ = p4.symbolise_multivariate_amplitude(signed, same_tau, config)
        length = len(meta['symbol_seqs'][0])
        scalar_signed = [quantize_pca_scores(row[-length:, None], 4) for row in signed]
        scalar_envelope = [quantize_pca_scores(row[-length:, None], 4) for row in amp]
        pairs = {
            'production_envelope_ng': meta['symbol_seqs'][:2],
            'signed_ng_same_embedding_spacing': signed_symbols[:2],
            'envelope_scalar_quantiles': scalar_envelope[:2],
            'signed_scalar_quantiles': scalar_signed[:2],
            'signed_source_envelope_target_scalar': [scalar_signed[0], scalar_envelope[1]],
            'envelope_source_signed_target_scalar': [scalar_envelope[0], scalar_signed[1]],
        }
        z = meta['conditioner_symbols_per_pair'][(0, 1)]
        for name, (source, target) in pairs.items():
            result = fixed_test(source, target, z, 25, ete, params)
            rows.append({'seed': seed, 'control': name, 'raw_te': result['raw_te'],
                         'ete': result['ete'], 'p_value': result['p_value']})
    return {'scope': 'Oracle lag 25, identical target times and production nuisance PC1. NG signed control fixes embedding spacing to production envelope spacing. Scalar controls use four quantiles and one-step target history, so their within-control representation comparisons isolate a different estimator from production. p<.05 counts are single prespecified-pair diagnostics, not 20-edge BH power.',
            'rows': rows}


def shift_controls(p4, config, baseline):
    """Enumerate shifts on selected examples: mechanism checks, not FPR estimates."""
    from conditional_te import lag_profiles
    rows = []
    for case, seed in [('independent_white', 42), ('independent_white', 1007),
                       ('independent_ar', 1010), ('independent_slow_ar', 1008),
                       ('one_edge', 42), ('one_edge', 1000)]:
        x, meta = window(case, seed, p4, config)
        if case == 'one_edge':
            src, tgt = 0, 1
        else:
            folder = ROOT / 'data/simulated' / ('te_toy_fixed' if seed == 42 else 'te_baseline_fixed')
            run = folder / (folder / 'LATEST.txt').read_text().strip()
            values = np.load(run / f'{case}_seed-{seed}_matrices.npz')['p_value']
            src, tgt = np.unravel_index(np.nanargmin(values), values.shape)
        source, target = meta['symbol_seqs'][src], meta['symbol_seqs'][tgt]
        z = meta['conditioner_symbols_per_pair'][(src, tgt)]
        length = len(source)
        shifts = np.arange(length)
        sources = source[(np.arange(length)[None, :] - shifts[:, None]) % length]
        maxima = lag_profiles(sources, target, z, meta['k0'], range(1, 301)).max(axis=1)
        observed = maxima[0]
        margin = max(1, round(.05 * length))
        pvalues = {}
        for label, minimum in [('current_exclusion', 300 + margin), ('near_zero_only', margin)]:
            null = maxima[minimum:length-minimum+1]
            pvalues[label] = float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1))
        pvalues['all_circular_shifts_rank'] = float(np.mean(maxima >= observed))
        rows.append({'case': case, 'seed': seed, 'source': int(src), 'target': int(tgt),
                     'n_shifts': length, 'p_values': pvalues})
    return {'scope': 'Null examples deliberately selected for low production p-values; cannot estimate population calibration. Full circular rank is not an exact conditional-null test under arbitrary X-Z dependence/nonstationarity. All shift policies must be evaluated on held-out full networks and true-edge power.',
            'rows': rows}


def calibration_controls(baseline):
    rows = []
    for case in ['independent_white', 'independent_ar', 'independent_slow_ar']:
        pvalues = []
        network_counts = {m: [] for m in ['fdr_bh', 'holm', 'bonferroni', 'fdr_by']}
        for record in baseline['records']:
            if record['case'] != case:
                continue
            p = np.load(BASELINE_RUN / record['matrices'])['p_value'][~np.eye(5, dtype=bool)]
            pvalues.extend(p.tolist())
            for method in network_counts:
                network_counts[method].append(int(multipletests(p, .05, method=method)[0].sum()))
        pvalues = np.asarray(pvalues)
        rows.append({'case': case, 'n_networks': 20,
            'marginal_cdf_descriptive': {str(t): float(np.mean(pvalues <= t)) for t in [.0025, .01, .05]},
            'networks_with_false_edge': {m: sum(c > 0 for c in values) for m, values in network_counts.items()}})
    return {'scope': 'Postprocessing unchanged saved p-values. Edges within networks are dependent; marginal CDF is descriptive. BY cannot demonstrate calibrated sensitivity merely by removing detections at this Monte Carlo resolution.',
            'rows': rows}


def summaries(section):
    return {name: {'n': len(group),
        'raw_te_mean': float(np.mean([r['raw_te'] for r in group])),
        'ete_mean': float(np.mean([r['ete'] for r in group])),
        'p_median': float(np.median([r['p_value'] for r in group])),
        'p_below_005_count': sum(r['p_value'] < .05 for r in group)}
        for name in sorted({r['control'] for r in section['rows']})
        for group in [[r for r in section['rows'] if r['control'] == name]]}


def main():
    global BASELINE_RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    config = yaml.safe_load((ROOT / 'config.yaml').read_text())
    p4 = load_module('refinement_p4', TE / 'phase_4/14_amplitude_dste.py')
    ete = load_module('refinement_ete', TE / '11_symbolic_ete_core.py')
    folder = ROOT / 'data/simulated/te_baseline_fixed'
    BASELINE_RUN = folder / (folder / 'LATEST.txt').read_text().strip()
    baseline = json.loads((BASELINE_RUN / 'results.json').read_text())
    report = {'production_changed': False, 'production_quantity': 'Hilbert envelope TE',
        'config_sha256': hashlib.sha256((ROOT / 'config.yaml').read_bytes()).hexdigest(),
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__).resolve(), TE / 'conditional_te.py', TE / '11_symbolic_ete_core.py',
                      TE / 'phase_4/14_amplitude_dste.py', TE / 'phase_2/06_multivariate_dspte.py']},
        'calibration': calibration_controls(baseline)}
    for name, fn in [('timing', timing_controls), ('representation', representation_controls)]:
        report[name] = fn(range(1000, 1020), p4, ete, config)
        report[name]['summary'] = summaries(report[name])
        print(name, json.dumps(report[name]['summary']), flush=True)
    report['shift_policy'] = shift_controls(p4, config, baseline)
    print('shift_policy', json.dumps(report['shift_policy']['rows']), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
