import warnings
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_guide_utils import build_model_guide, model_flow_figure


class ModelGuideUtilsTests(unittest.TestCase):
    def test_neural_network_guide_uses_configured_layer_sizes(self):
        model = TransformedTargetRegressor(
            regressor=Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPRegressor(
                    hidden_layer_sizes=(13, 7),
                    activation="tanh",
                    max_iter=5,
                    tol=0.0,
                    random_state=0,
                )),
            ]),
            transformer=StandardScaler(),
        )
        x_train = pd.DataFrame(
            np.arange(24).reshape(8, 3), columns=["a", "b", "c"]
        )
        y_train = pd.Series(np.arange(8, dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x_train, y_train)

        guide = build_model_guide(
            "Neural Network", model, input_count=3, training_row_count=8
        )

        settings = dict(guide.settings)
        self.assertEqual(settings["Input features"], "3")
        self.assertEqual(settings["Hidden layer count"], "2")
        self.assertEqual(settings["Hidden layers (neurons)"], "13, 7")
        self.assertEqual(settings["Activation"], "tanh")
        self.assertIn("13 · tanh", guide.stages[2])
        self.assertIn("7 · tanh", guide.stages[3])
        self.assertEqual(settings["Input scaling"], "StandardScaler")
        self.assertEqual(settings["Target scaling"], "StandardScaler")
        training = dict(guide.training)
        self.assertEqual(training["Training rows"], "8")
        self.assertEqual(training["Epochs completed"], "5")
        self.assertEqual(training["Training samples processed"], "40")
        self.assertGreater(float(training["Final loss (standardized target)"]), 0)
        self.assertEqual(training["Network layers incl. input/output"], "4")
        figure = model_flow_figure(guide)
        self.assertIsNotNone(figure.canvas)
        self.assertEqual(
            len(figure.axes[0].patches),
            2 * len(guide.stages) - 1,
        )

    def test_knn_guide_uses_configured_neighbor_settings(self):
        model = KNeighborsRegressor(n_neighbors=3, weights="uniform")
        x_train = pd.DataFrame(np.arange(16).reshape(8, 2), columns=["a", "b"])
        model.fit(x_train, np.arange(8, dtype=float))

        guide = build_model_guide(
            "KNN", model, input_count=2, training_row_count=len(x_train)
        )

        settings = dict(guide.settings)
        self.assertEqual(settings["Neighbors (k)"], "3")
        self.assertEqual(settings["Neighbor weights"], "uniform")
        self.assertIn("Select 3 nearest", guide.stages[2])
        self.assertEqual(dict(guide.training)["Training examples stored"], "8")

    def test_random_forest_guide_reports_actual_fitted_tree_count(self):
        values = np.random.default_rng(42).normal(size=(24, 3))
        x_train = pd.DataFrame(values, columns=["a", "b", "c"])
        model = RandomForestRegressor(
            n_estimators=4, max_depth=2, random_state=0
        ).fit(x_train, values[:, 0] ** 2 + values[:, 1])

        guide = build_model_guide(
            "Random Forest", model, input_count=3, training_row_count=len(x_train)
        )

        training = dict(guide.training)
        self.assertEqual(training["Fitted trees"], "4")
        _, max_depth = (int(value) for value in training["Tree depth range"].split("-"))
        self.assertLessEqual(max_depth, 2)

    def test_unknown_model_name_is_rejected(self):
        with self.assertRaises(ValueError):
            build_model_guide("Unknown model", object(), input_count=1)


if __name__ == "__main__":
    unittest.main()
