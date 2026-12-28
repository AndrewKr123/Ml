import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover - зависит от необязательной deep-части
    torch = None

from mlcourse.experiments.store import load_manifest, load_metrics


@unittest.skipIf(torch is None, "PyTorch не установлен")
class DeepSmokeTests(unittest.TestCase):
    def test_iris_mlp_runs_end_to_end(self):
        from mlcourse.deep.runner import run_deep

        config = {
            "model": "mlp",
            "protocol": "final",
            "seed": 42,
            "test_size": 0.2,
            "validation_size": 0.2,
            "hidden_sizes": [4],
            "dropout": 0.0,
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "momentum": 0.9,
            "max_epochs": 2,
            "patience_train": 10,
            "patience_val": 10,
            "min_delta": 0.0001,
        }
        with tempfile.TemporaryDirectory() as tmp:
            run = run_deep("iris", config, root=Path(tmp))
            self.assertEqual(load_manifest(run)["status"], "completed")
            metrics = load_metrics(run)["metrics"]
            self.assertIn("test", metrics)
            self.assertIn("accuracy", metrics["test"])
            self.assertIn(metrics["training"]["best_epoch"], (1, 2))
            self.assertEqual(metrics["training"]["stopped_epoch"], 2)
            self.assertTrue(run.path("model.pt").exists())
            self.assertTrue(run.path("preprocessor.joblib").exists())
            self.assertTrue(run.path("history.csv").exists())
            self.assertTrue(run.path("predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
