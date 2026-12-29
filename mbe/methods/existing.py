"""The five methods from the November 21, 2026 study, run by their original code.

gc             linear Granger causality on signed HbO
phase4         Phase 4 amplitude dSTE (Neural Gas on the Hilbert envelope)
method3_ng     Neural Gas TE with the nonlinear-mean null model
ng_free        KSG conditional TE on envelopes, without Neural Gas
ng_free_cp2    ng_free with the other regions compressed to two CP components

phase4 and method3_ng differ only in their null model, so their observed TE is the
same. This adapter returns observed TE.
"""
from . import register
from .. import legacy

NAMES = ("gc", "phase4", "method3_ng", "ng_free", "ng_free_cp2")


def _adapter(name):
    def run(window, other_trial, roi_names, cfg, arm="matched_seconds", seed=0):
        legacy.enable()
        from task_progress.methods import estimate_trial
        values, reasons, _ = estimate_trial(window, other_trial, roi_names, cfg, arm,
                                            seed=seed, methods=(name,))
        return values[name], reasons[name]
    run.__name__ = name
    return run


for _name in NAMES:
    register(_name)(_adapter(_name))
