import json
import tempfile
import unittest
from pathlib import Path

from mlcourse.experiments.store import (
    completed_runs,
    create_run,
    finish_run,
    load_manifest,
    load_metrics,
)


class StoreTests(unittest.TestCase):
    def test_run_directories_are_unique_and_manifested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = create_run("iris", "classical", "knn", {"seed": 42}, root=root)
            second = create_run("iris", "classical", "knn", {"seed": 42}, root=root)
            self.assertNotEqual(first.directory, second.directory)
            self.assertEqual(first.path("config.json").exists(), True)
            manifest = load_manifest(first)
            self.assertEqual(manifest["status"], "running")
            self.assertEqual(manifest["schema_version"], 1)
            self.assertIn("git", manifest)
            self.assertIn("versions", manifest)

    def test_finish_run_writes_metrics_and_changes_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = create_run("iris", "classical", "knn", {}, root=root)
            finish_run(
                run,
                {"train": {"accuracy": 0.9}, "test": {"accuracy": 0.8}},
                elapsed_seconds=1.0,
            )
            manifest = load_manifest(run)
            self.assertEqual(manifest["status"], "completed")
            metrics = load_metrics(run)
            self.assertEqual(metrics["metrics"]["test"]["accuracy"], 0.8)
            self.assertEqual(len(completed_runs(root)), 1)

    def test_run_files_are_json_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = create_run("iris", "deep", "mlp", {"hidden_sizes": [4]}, root=tmp)
            config = json.loads(run.path("config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["hidden_sizes"], [4])


if __name__ == "__main__":
    unittest.main()
