"""Run from the project root: python -m unittest discover -s mbe/tests -t ."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mbe import estimators, legacy, provenance
from mbe.methods import METHODS
from mbe.methods.existing import NAMES

ROIS = ["LPFC", "CPFC", "RPFC", "LM1", "SMA"]
STUDY = legacy.ROOT / "outputs/stage_e_transfer_entropy/task_progress_20261121/real"
SIGNALS = STUDY / "inputs/R3/signals.npz"
FEATURES = STUDY / "subjects/R3/features.json"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CopiesMatchOriginals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        legacy.enable()
        cls.phase1 = load_file("mbe_test_phase1", legacy.ROOT / "code/stage_e_transfer_entropy/"
                                                  "phase_1/01_bivariate_dspte_core.py")
        rng = np.random.default_rng(0)
        cls.signals = np.cumsum(rng.normal(size=(5, 1351)), axis=1)
        cls.points = rng.normal(size=(3, 400, 2))

    def test_embedding(self):
        for x in self.signals:
            self.assertEqual(estimators.compute_embedding_delay(x), self.phase1.compute_embedding_delay(x))
            np.testing.assert_array_equal(estimators.uniform_embed(x, 2, 20), self.phase1.uniform_embed(x, 2, 20))

    def test_history_choice(self):
        import joint_history_te
        new = estimators.select_history_lags(self.signals, 100, 20)
        old = joint_history_te.select_history_lags(self.signals, 100, 20)
        self.assertEqual(len(new), len(old))
        for a, b in zip(new[:2], old[:2]):
            np.testing.assert_array_equal(a, b)

    def test_ksg(self):
        import continuous_joint_te
        self.assertEqual(estimators.ksg_cmi(*self.points, theiler=25, seed=1),
                         continuous_joint_te.ksg_cmi(*self.points, theiler=25, seed=1))


class Package(unittest.TestCase):
    def test_estimators_do_not_load_old_code(self):
        code = ("import sys, mbe.estimators, mbe.methods\n"
                "old = [m for m in sys.modules if (getattr(sys.modules[m], '__file__', None) or '')"
                ".startswith((sys.argv[1] + '/code/', sys.argv[1] + '/scripts/'))]\n"
                "sys.exit(repr(old) if old else 0)")
        done = subprocess.run([sys.executable, "-c", code, str(legacy.ROOT)], cwd=legacy.ROOT,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_missing_settings_raise(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            for text in ("", "stage_a: {}\n", "stage_e_transfer_entropy:\n"):
                path.write_text(text)
                with self.assertRaises(RuntimeError):
                    legacy.config(path)

    def test_registry(self):
        self.assertEqual(tuple(METHODS), NAMES)

    def test_fingerprints_cover_new_and_old_code(self):
        hashes = provenance.source_hashes()
        for name in ("config.yaml", "mbe/estimators.py", "code/utils.py", "scripts/continuous_joint_te.py"):
            self.assertIn(name, hashes)


@unittest.skipUnless(SIGNALS.exists() and FEATURES.exists(), "saved November 21 study is not on this machine")
class AdaptersReproduceSavedStudy(unittest.TestCase):
    def test_subject_r3_trial_1(self):
        legacy.enable()
        from task_progress.run_study import stable_seed
        signals = np.load(SIGNALS)
        saved = json.loads(FEATURES.read_text())["arms"]["matched_seconds"]["trial_values"]
        meta = json.loads((STUDY / "inputs/R3/input.json").read_text())
        meta = meta.get("metadata", meta)
        seed = stable_seed(meta["cohort"], meta["subject"], 1)
        for name, method in METHODS.items():
            with self.subTest(name):
                values, _ = method(signals["Tr_1_matched_seconds"], signals["Tr_2_matched_seconds"],
                                   ROIS, legacy.config(), seed=seed)
                np.testing.assert_allclose(values, np.array(saved[name][0], float), rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
