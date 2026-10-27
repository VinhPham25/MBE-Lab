"""Verify and summarize the frozen independent-history evaluation cohorts."""
import hashlib
import json
from pathlib import Path

import numpy as np

from validate_te_toy import ROOT, json_safe
from validate_te_baseline import summarize

DATA = ROOT / 'data/simulated'


def read(folder):
    root = DATA / folder
    run = root / (root / 'LATEST.txt').read_text().strip()
    return json.loads((run / 'results.json').read_text()), run


def main():
    evaluation, evaluation_run = read('te_history_refined')
    calibration, calibration_run = read('te_history_calibration')
    for report in [evaluation, calibration]:
        if report['config_sha256'] != hashlib.sha256((ROOT / 'config.yaml').read_bytes()).hexdigest():
            raise ValueError('Configuration changed after evaluation.')
        for name, digest in report['source_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Evaluated source changed: {name}')
    if evaluation['effective_config_sha256'] != calibration['effective_config_sha256']:
        raise ValueError('Evaluation and calibration used different effective settings.')
    records = evaluation['records'] + calibration['records']
    if len(records) != 1020 or len({(r['case'], r['seed']) for r in records}) != 1020:
        raise ValueError('Expected 1,020 unique fresh evaluation realizations.')
    summary = summarize(records)
    for case, row in summary.items():
        expected = 300 if case.startswith('independent_') else 20
        if row['n_realizations'] != expected:
            raise ValueError(f'Wrong sample count: {case}')
    before, _ = read('te_baseline_fixed')
    development, _ = read('te_history_development_2pc3')
    old_rows = {(r['case'], r['seed']): r for r in before['records']}
    new_rows = {(r['case'], r['seed']): r for r in development['records']}
    paired_count = 0
    for key in old_rows.keys() & new_rows.keys():
        old = DATA / 'te_baseline_fixed/fixtures' / old_rows[key]['fixture']
        new = DATA / 'te_history_development_2pc3/fixtures' / new_rows[key]['fixture']
        if not np.array_equal(np.load(old)['roi_signals'], np.load(new)['roi_signals']):
            raise ValueError(f'Paired evaluation inputs differ: {key}')
        paired_count += 1
    if paired_count != 160:
        raise ValueError('Expected all original 160 development inputs to match.')
    original, _ = read('te_history_original_toy')
    native_error = []
    for row in evaluation['records']:
        if row['case'] == 'envelope_modulated_edge':
            fixture = DATA / 'te_history_refined/fixtures' / row['fixture']
            metadata = json.loads(str(np.load(fixture)['metadata_json']))
            native_error.append(metadata['hilbert_reconstruction_max_error'])
    report = {
        'estimator_revision': 'conditional_te_v3',
        'quantity': 'joint Hilbert-envelope TE; independently fitted histories and representations',
        'config_sha256': evaluation['config_sha256'],
        'effective_config_sha256': evaluation['effective_config_sha256'],
        'source_sha256': evaluation['source_sha256'],
        'summary_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'evaluation_runs': [str(evaluation_run.relative_to(ROOT)), str(calibration_run.relative_to(ROOT))],
        'evaluation_realizations': len(records),
        'independent_training_windows': len(records),
        'training_seed_rule': '100000 + evaluation seed; same generating scenario, no truth/lag labels supplied',
        'fresh_seed_range': {'null_families': [3000, 3299], 'other_cases': [3000, 3019]},
        'paired_development_inputs_identical': paired_count,
        'paired_before': before['summary'],
        'paired_after': development['summary'],
        'heldout_scenarios': evaluation['summary'],
        'combined_evaluation': summary,
        'original_seed_42': original['summary'],
        'max_native_hilbert_reconstruction_error': max(native_error),
        'analytic_checks_passed': sum(c['pass'] for c in evaluation['analytic_checks']),
        'boundary_checks': evaluation['boundary_checks'],
    }
    out = DATA / 'te_history_refined'
    (out / 'EVALUATION.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    plot(report, out / 'comparison.png')
    print(json.dumps(json_safe(summary), indent=2))


def plot(report, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases = list(report['paired_before'])
    labels = ['White', 'AR', 'Slow AR', 'One edge', 'Fork', 'Chain', 'Quadratic', 'Mixed driver']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for key, offset, label, color in [('paired_before', -.18, 'Previous repaired pipeline', '#777777'),
            ('paired_after', .18, 'Independent histories + target bootstrap', '#17659c')]:
        values = [report[key][case]['pipeline']['exact_assessed_graph_fraction']*100 for case in cases]
        axes[0].bar(np.arange(len(cases))+offset, values, width=.36, label=label, color=color)
    axes[0].set_xticks(range(len(cases)), labels, rotation=35)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel('Exact assessed graph recovery (%)')
    axes[0].set_xlabel('Simulation scenario; 20 identical evaluation inputs each')
    axes[0].set_title('Development comparison: direct versus indirect recovery')
    axes[0].legend(fontsize=8)
    nulls = [report['combined_evaluation'][case]['pipeline'] for case in cases[:3]]
    rates = np.array([p['any_false_connection_rate'] for p in nulls])*100
    intervals = np.array([p['any_false_connection_wilson_95'] for p in nulls])*100
    axes[1].errorbar(range(3), rates, yerr=[rates-intervals[:, 0], intervals[:, 1]-rates],
                     fmt='o', capsize=5, color='#17659c', label='Estimate and 95% Wilson interval')
    axes[1].axhline(5, color='#777777', linestyle='--', label='Declared 5% network target')
    axes[1].set_xticks(range(3), labels[:3])
    axes[1].set_ylim(0, 7)
    axes[1].set_ylabel('Networks with any false connection (%)')
    axes[1].set_xlabel('Independent null family; 300 fresh networks each')
    axes[1].set_title('Frozen-setting held-out null calibration')
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Source: saved development seeds 1000–1019 and held-out null seeds 3000–3299.\n'
        'New estimator also uses a separate 1,351-sample training window; total-data budgets differ. '
        'Mixed-driver scoring covers only X↔Y.', fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
