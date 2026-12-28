import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from sklearn.linear_model import LogisticRegression

from mlcourse.classical import runner
from mlcourse.classical.specs import ModelSpec, specs_for
from mlcourse.experiments.store import load_manifest, load_metrics


class ClassicalRunnerTests(unittest.TestCase):
    def test_iris_specs_use_model_parameter_prefix(self):
        specs = specs_for("iris")
        self.assertIn("knn", specs)
        for spec in specs.values():
            if spec.grid:
                for key in spec.grid:
                    self.assertTrue(key.startswith("model__"))

    def test_runner_trains_and_stores_one_model(self):
        spec = ModelSpec(
            name="logistic",
            estimator=lambda seed: LogisticRegression(
                max_iter=1000, random_state=seed
            ),
            grid={"model__C": [1.0]},
            protocol="final",
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(runner, "get_spec", return_value=spec):
                run = runner.run_model(
                    "iris",
                    "logistic",
                    seed=42,
                    test_size=0.2,
                    n_jobs=1,
                    cv_splits=2,
                    root=Path(tmp),
                )
            manifest = load_manifest(run)
            self.assertEqual(manifest["status"], "completed")
            metrics = load_metrics(run)["metrics"]
            self.assertIn("test", metrics)
            self.assertIn("accuracy", metrics["test"])
            self.assertIn("cv", metrics)
            self.assertEqual(metrics["cv"]["n_splits"], 2)
            self.assertTrue(run.path("model.joblib").exists())
            self.assertTrue(run.path("split.json").exists())
            self.assertTrue(run.path("predictions.csv").exists())
            model = joblib.load(run.path("model.joblib"))
            self.assertTrue(hasattr(model, "predict"))


if __name__ == "__main__":
    unittest.main()
