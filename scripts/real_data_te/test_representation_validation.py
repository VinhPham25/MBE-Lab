import unittest

import numpy as np

from group_discrimination.classify import loso_scores
from sklearn.metrics import roc_auc_score
from real_data_te.diagnose_representation_validation import pair_ranking


class PairValidationTests(unittest.TestCase):
    def test_no_signal_has_half_credit_despite_unequal_label_counts(self):
        y = np.array([1] * 7 + [0] * 6)
        X = np.ones((13, 3))
        self.assertEqual(roc_auc_score(y, loso_scores(X, y, "logistic")), 0.)
        self.assertEqual(pair_ranking(X, y), .5)

    def test_within_fold_pair_order_detects_separable_signal_and_keeps_missing_columns(self):
        y = np.array([1] * 7 + [0] * 6)
        X = np.column_stack([2 * y - 1., np.full(13, np.nan)])
        value, margins = pair_ranking(X, y, return_margins=True)
        self.assertEqual(value, 1.)
        self.assertEqual(len(margins), 42)
        self.assertTrue(all(m > 0 for m in margins))


if __name__ == "__main__":
    unittest.main()
