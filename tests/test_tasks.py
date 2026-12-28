import unittest

import numpy as np
import pandas as pd

from mlcourse.tasks import get_task
from mlcourse.tasks.house_prices import (
    HousePricesImputer,
    SkewedLogTransformer,
    build_final_preprocessor,
)
from mlcourse.tasks.titanic import TitleAgeImputer


def house_frame(rows=30, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "OverallQual": rng.integers(1, 10, rows),
            "GrLivArea": rng.uniform(500, 3000, rows),
            "FullBath": rng.integers(0, 3, rows),
            "HalfBath": rng.integers(0, 2, rows),
            "BsmtFullBath": rng.integers(0, 2, rows),
            "BsmtHalfBath": rng.integers(0, 2, rows),
            "OpenPorchSF": rng.uniform(0, 300, rows),
            "EnclosedPorch": rng.uniform(0, 300, rows),
            "3SsnPorch": rng.uniform(0, 100, rows),
            "ScreenPorch": rng.uniform(0, 200, rows),
            "YrSold": rng.integers(2006, 2011, rows),
            "YearBuilt": rng.integers(1950, 2010, rows),
            "YearRemodAdd": rng.integers(1950, 2011, rows),
            "Neighborhood": rng.choice(["A", "B", "C"], rows),
            "LotFrontage": rng.uniform(30, 100, rows),
            "ExterQual": rng.choice(["Po", "Fa", "TA", "Gd", "Ex"], rows),
            "MSZoning": rng.choice(["RL", "RM", "C (all)"], rows),
            "Numerical": rng.uniform(0, 10, rows),
        }
    )


class SplitContractTests(unittest.TestCase):
    def test_deep_and_classical_share_outer_test(self):
        task = get_task("iris")
        frame = task.load_labeled()
        train, test = task.split_holdout(
            frame, test_size=0.2, random_state=42
        )
        train_part, validation, test_part = task.split_train_validation_holdout(
            frame, test_size=0.2, validation_size=0.2, random_state=42
        )
        self.assertEqual(test.index.tolist(), test_part.index.tolist())
        self.assertFalse(set(train_part.index) & set(validation.index))
        self.assertEqual(
            set(train_part.index) | set(validation.index),
            set(train.index),
        )
        self.assertTrue(set(train_part.index).isdisjoint(set(test.index)))

    def test_iris_feature_columns(self):
        task = get_task("iris")
        frame = task.load_labeled()
        features = task.feature_frame(frame)
        self.assertNotIn("target", features.columns)
        self.assertEqual(features.shape[1], 4)


class PreprocessingTests(unittest.TestCase):
    def test_titanic_age_imputer_learns_only_on_train(self):
        train = pd.DataFrame(
            {"Title": ["Mr", "Mr", "Mrs"], "Age": [20.0, np.nan, 40.0]}
        )
        imputer = TitleAgeImputer().fit(train)
        valid = pd.DataFrame(
            {"Title": ["Mr", "Mrs", "Master"], "Age": [np.nan, np.nan, 10.0]}
        )
        transformed = imputer.transform(valid)
        self.assertEqual(transformed.Age.iloc[0], 20.0)
        self.assertEqual(transformed.Age.iloc[1], 40.0)
        self.assertEqual(transformed.Age.iloc[2], 10.0)

    def test_titanic_preprocessors_are_usable(self):
        frame = pd.DataFrame(
            {
                "PassengerId": [1, 2, 3, 4],
                "Name": ["A, Mr. A", "B, Mrs. B", "C, Miss. C", "D, Master. D"],
                "Pclass": [1, 2, 3, 1],
                "Age": [20.0, 30.0, np.nan, 10.0],
                "Fare": [10.0, 20.0, 30.0, 40.0],
                "SibSp": [0, 1, 0, 2],
                "Parch": [0, 0, 1, 0],
                "Sex": ["male", "female", "female", "male"],
                "Embarked": ["S", "C", "S", None],
                "Cabin": [None, "C2", None, "A1"],
                "Survived": [0, 1, 1, 0],
            }
        )
        task = get_task("titanic")
        X = task.feature_frame(frame)
        y = frame["Survived"]
        for protocol in ("baseline", "final"):
            with self.subTest(protocol=protocol):
                transformed = task.build_preprocessor(
                    protocol, seed=42
                ).fit_transform(X, y)
                self.assertEqual(transformed.shape[0], len(frame))
                self.assertTrue(np.isfinite(transformed).all())

    def test_house_imputer_uses_train_statistics(self):
        train = house_frame(20, seed=0)
        train.loc[train.index[0], "Numerical"] = np.nan
        imputer = HousePricesImputer().fit(train)
        median = imputer.numeric_medians_["Numerical"]
        valid = house_frame(5, seed=1)
        valid["Numerical"] = np.nan
        transformed = imputer.transform(valid)
        np.testing.assert_allclose(transformed["Numerical"], median)

    def test_house_skew_selection_does_not_depend_on_validation(self):
        train = house_frame(20, seed=0)
        transformer = SkewedLogTransformer(threshold=0.75).fit(train)
        selected = list(transformer.skewed_columns_)
        valid = house_frame(5, seed=1)
        valid["Numerical"] = valid["Numerical"] * 1000
        transformed = transformer.transform(valid)
        self.assertEqual(selected, transformer.skewed_columns_)
        self.assertEqual(len(transformed), len(valid))

    def test_house_final_preprocessor_smoke(self):
        frame = house_frame(30, seed=0)
        frame.loc[frame.index[0], "LotFrontage"] = np.nan
        frame.loc[frame.index[1], "MSZoning"] = None
        y = pd.Series(np.linspace(10, 20, len(frame)))
        preprocessor = build_final_preprocessor("final", seed=42)
        transformed = preprocessor.fit_transform(frame, y)
        self.assertEqual(transformed.shape[0], len(frame))
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()
