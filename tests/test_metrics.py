import unittest

import numpy as np

from mlcourse.evaluation import (
    binary_classification_metrics,
    multiclass_classification_metrics,
    regression_metrics,
)


class MetricsTests(unittest.TestCase):
    def test_binary_metrics(self):
        metrics = binary_classification_metrics(
            [0, 1, 1], [0, 1, 0], [0.1, 0.9, 0.4]
        )
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertIn("roc_auc", metrics)
        self.assertTrue(0.0 <= metrics["roc_auc"] <= 1.0)

    def test_multiclass_metrics(self):
        y_true = [0, 1, 2, 2]
        y_pred = [0, 1, 1, 2]
        probabilities = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.1, 0.8, 0.1],
                [0.1, 0.7, 0.2],
                [0.05, 0.1, 0.85],
            ]
        )
        metrics = multiclass_classification_metrics(
            y_true, y_pred, probabilities
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertIn("f1_macro", metrics)
        self.assertIn("roc_auc_ovr", metrics)

    def test_regression_metrics(self):
        metrics = regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
        self.assertAlmostEqual(metrics["mae"], 2 / 3)
        self.assertAlmostEqual(metrics["rmse"], (2 / 3) ** 0.5)
        self.assertAlmostEqual(metrics["r2"], 0.0)
        self.assertIn("mape_pct", metrics)
        self.assertIn("rmsle", metrics)


if __name__ == "__main__":
    unittest.main()
