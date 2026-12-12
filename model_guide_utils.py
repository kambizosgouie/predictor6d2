from __future__ import annotations

from dataclasses import dataclass

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ModelGuide:
    description: str
    caution: str
    settings: tuple[tuple[str, str], ...]
    training: tuple[tuple[str, str], ...]
    stages: tuple[str, ...]


MODEL_COPY = {
    "Linear Regression": (
        "Fits an intercept and a weighted sum of the input features.",
        "A straight-line relationship can miss curvature and interactions.",
    ),
    "Polynomial Regression deg2": (
        "Expands the inputs into degree-two terms, then fits a linear model.",
        "The extra terms can overfit small datasets and extrapolate poorly.",
    ),
    "Random Forest": (
        "Fits decision trees on bootstrap samples and averages their predictions.",
        "Tree ensembles generally do not extrapolate beyond the target range.",
    ),
    "Gradient Boosting": (
        "Adds shallow trees sequentially, with each stage improving the current fit.",
        "Many boosting stages can overfit small or noisy datasets.",
    ),
    "XGBoost": (
        "Builds a regularised sequence of boosted trees with row and feature sampling.",
        "More trees or depth are not necessarily better for a small dataset.",
    ),
    "Ridge Regression": (
        "Fits a linear model while penalising large coefficients with L2 regularisation.",
        "Correlated inputs can share coefficient weight; input values are not standardised here.",
    ),
    "KNN": (
        "Finds nearby training rows and combines their target values.",
        "Distance-based predictions depend on input scales and have limited extrapolation.",
    ),
    "Neural Network": (
        "Learns nonlinear feature combinations through fully connected layers.",
        "Small datasets may not provide enough examples for a stable neural network.",
    ),
    "CatBoost": (
        "Builds an additive sequence of gradient-boosted decision trees.",
        "A flexible tree ensemble can overfit when there are few training examples.",
    ),
    "Lasso Regression": (
        "Fits a standardised linear model with an L1 penalty that can zero coefficients.",
        "With correlated inputs, Lasso may select one feature and suppress another.",
    ),
    "Elastic Net": (
        "Combines L1 and L2 penalties in a standardised linear model.",
        "Its feature selection and shrinkage depend on the configured penalty strength.",
    ),
    "SVR (RBF)": (
        "Uses an RBF kernel to fit a smooth nonlinear relationship around support vectors.",
        "Kernel predictions can be sensitive to the data size and configured C and epsilon.",
    ),
    "Extra Trees": (
        "Fits highly randomised trees independently and averages their predictions.",
        "Tree ensembles generally do not extrapolate beyond the target range.",
    ),
    "HistGradientBoosting": (
        "Bins numeric inputs and adds trees sequentially to improve predictions.",
        "Boosting settings may need more data-specific tuning for small datasets.",
    ),
}


def _format_setting(value) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _format_setting(value.item())
        return ", ".join(_format_setting(item) for item in value.ravel())
    if isinstance(value, np.generic):
        return _format_setting(value.item())
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, tuple):
        return ", ".join(str(item) for item in value)
    return str(value)


def _estimator_and_scaling(model):
    input_scaled = False
    target_scaled = False
    estimator = model

    if isinstance(estimator, TransformedTargetRegressor):
        target_scaled = getattr(estimator, "transformer", None) is not None
        fitted_regressor = getattr(estimator, "regressor_", None)
        if fitted_regressor is None:
            estimator = getattr(estimator, "regressor", estimator)
        else:
            estimator = fitted_regressor

    if isinstance(estimator, Pipeline):
        input_scaled = any(
            isinstance(step, StandardScaler)
            for _, step in estimator.steps
        )
        estimator = estimator.steps[-1][1]

    return estimator, input_scaled, target_scaled


def _settings(estimator, names: tuple[tuple[str, str], ...]):
    params = estimator.get_params(deep=False)
    return tuple(
        (label, _format_setting(params[param_name]))
        for label, param_name in names
    )


def _tree_training_details(estimator):
    trees = np.asarray(estimator.estimators_, dtype=object).ravel()
    details = [("Fitted trees", str(len(trees)))]
    depths = [tree.get_depth() for tree in trees if hasattr(tree, "get_depth")]
    if depths:
        details.extend((
            ("Mean tree depth", f"{np.mean(depths):.1f}"),
            ("Tree depth range", f"{min(depths)}-{max(depths)}"),
        ))
    details.append(("Training method", "Trees fitted independently"))
    return tuple(details)


def _training_details(
    model_name: str,
    model,
    estimator,
    training_row_count: int | None,
):
    details = []
    if training_row_count is not None:
        details.append(("Training rows", str(training_row_count)))

    if model_name == "Linear Regression":
        details.extend((
            ("Fitting method", "Ordinary least squares; no epoch passes"),
            ("Design matrix rank", _format_setting(getattr(estimator, "rank_", None))),
        ))
    elif model_name == "Polynomial Regression deg2":
        polynomial = model.named_steps["poly"]
        details.extend((
            ("Expanded input terms", _format_setting(polynomial.n_output_features_)),
            ("Design matrix rank", _format_setting(getattr(estimator, "rank_", None))),
            ("Fitting method", "Least-squares solution; no epoch passes"),
        ))
    elif model_name in {"Random Forest", "Extra Trees"}:
        details.extend(_tree_training_details(estimator))
    elif model_name == "Gradient Boosting":
        scores = np.asarray(
            getattr(estimator, "train_score_", []), dtype=float
        ).reshape(-1)
        details.extend((
            ("Boosting stages completed", _format_setting(estimator.n_estimators_)),
            (
                "Final in-sample loss",
                _format_setting(scores.item(-1)) if scores.size else "Unavailable",
            ),
        ))
    elif model_name == "XGBoost":
        details.extend((
            ("Boosted rounds completed", _format_setting(
                estimator.get_booster().num_boosted_rounds()
            )),
            ("Validation-based early stopping", "Not used"),
        ))
    elif model_name == "CatBoost":
        details.append(("Fitted trees", _format_setting(estimator.tree_count_)))
    elif model_name == "HistGradientBoosting":
        details.append(("Boosting iterations completed", _format_setting(estimator.n_iter_)))
    elif model_name == "Ridge Regression":
        solver = getattr(estimator, "solver_", estimator.get_params(deep=False)["solver"])
        details.extend((
            ("Solver used", _format_setting(solver)),
            ("Fitting method", "Direct solve; no epoch passes"),
        ))
    elif model_name == "KNN":
        details.extend((
            ("Training examples stored", _format_setting(estimator.n_samples_fit_)),
            ("Fitting method", "Stores examples; no iterative training passes"),
        ))
    elif model_name == "Neural Network":
        solver = estimator.get_params(deep=False)["solver"]
        iterations_label = "Epochs completed" if solver in {"adam", "sgd"} else "Solver iterations"
        details.extend((
            (iterations_label, _format_setting(estimator.n_iter_)),
            ("Maximum iterations", _format_setting(estimator.max_iter)),
            ("Training samples processed", _format_setting(estimator.t_)),
            ("Final loss (standardized target)", _format_setting(estimator.loss_)),
            ("Network layers incl. input/output", _format_setting(estimator.n_layers_)),
            ("Target outputs", _format_setting(estimator.n_outputs_)),
        ))
    elif model_name in {"Lasso Regression", "Elastic Net"}:
        penalty = "Coordinate-descent iterations"
        details.extend((
            (penalty, _format_setting(estimator.n_iter_)),
            ("Nonzero coefficients", str(int(np.count_nonzero(estimator.coef_)))),
            ("Final dual gap", _format_setting(estimator.dual_gap_)),
        ))
    elif model_name == "SVR (RBF)":
        support_vectors = len(estimator.support_)
        details.extend((
            ("Solver iterations", _format_setting(estimator.n_iter_)),
            ("Support vectors", str(support_vectors)),
        ))
        if training_row_count:
            details.append((
                "Training rows used as support vectors",
                f"{100 * support_vectors / training_row_count:.1f}%",
            ))

    return tuple(details)


def build_model_guide(
    model_name: str,
    model,
    input_count: int,
    training_row_count: int | None = None,
) -> ModelGuide:
    if model_name not in MODEL_COPY:
        raise ValueError(f"No model guide is defined for {model_name!r}.")

    description, caution = MODEL_COPY[model_name]
    estimator, input_scaled, target_scaled = _estimator_and_scaling(model)
    params = estimator.get_params(deep=False)
    feature_label = "feature" if input_count == 1 else "features"
    inputs = f"Inputs\n{input_count} {feature_label}"
    output = "Prediction\n1 target"

    if model_name == "Linear Regression":
        settings = _settings(estimator, (("Fit intercept", "fit_intercept"),))
        stages = (inputs, "Weighted sum\n+ intercept", output)
    elif model_name == "Polynomial Regression deg2":
        polynomial = model.named_steps["poly"]
        settings = (
            ("Polynomial degree", _format_setting(polynomial.degree)),
            ("Bias term", _format_setting(polynomial.include_bias)),
            ("Final estimator", "Linear regression"),
        )
        stages = (inputs, "Degree-2\nfeature expansion", "Linear\nregression", output)
    elif model_name == "Random Forest":
        settings = _settings(
            estimator,
            (("Trees", "n_estimators"), ("Maximum depth", "max_depth"),
             ("Bootstrap sampling", "bootstrap")),
        )
        sampling = "Bootstrap\nsamples" if params["bootstrap"] else "Training\ndata"
        stages = (
            inputs, sampling,
            f"{params['n_estimators']} trees\nin parallel",
            "Average tree\npredictions", output,
        )
    elif model_name in {"Gradient Boosting", "XGBoost", "CatBoost", "HistGradientBoosting"}:
        if model_name == "Gradient Boosting":
            settings = _settings(
                estimator,
                (("Boosting stages", "n_estimators"), ("Learning rate", "learning_rate"),
                 ("Tree depth", "max_depth")),
            )
            stage_count = params["n_estimators"]
            detail = f"Sequential trees\n(max depth {params['max_depth']})"
        elif model_name == "XGBoost":
            settings = _settings(
                estimator,
                (("Boosting stages", "n_estimators"), ("Learning rate", "learning_rate"),
                 ("Tree depth", "max_depth"), ("Row sampling", "subsample"),
                 ("Feature sampling", "colsample_bytree")),
            )
            stage_count = params["n_estimators"]
            detail = f"Sequential trees\n(max depth {params['max_depth']})"
        elif model_name == "CatBoost":
            settings = _settings(
                estimator,
                (("Boosting stages", "iterations"), ("Learning rate", "learning_rate"),
                 ("Tree depth", "depth")),
            )
            stage_count = params["iterations"]
            detail = f"Sequential trees\n(max depth {params['depth']})"
        else:
            settings = _settings(
                estimator,
                (("Boosting stages", "max_iter"), ("Learning rate", "learning_rate"),
                 ("Maximum leaves per tree", "max_leaf_nodes"),
                 ("Minimum samples per leaf", "min_samples_leaf")),
            )
            stage_count = params["max_iter"]
            detail = f"Binned trees\n(max {params['max_leaf_nodes']} leaves)"
        stages = (
            inputs, "Initial\nprediction",
            f"{stage_count} boosting\nstages\n{detail}",
            "Add tree\nupdates", output,
        )
    elif model_name == "Ridge Regression":
        settings = _settings(estimator, (("L2 penalty (alpha)", "alpha"),))
        stages = (inputs, "Linear fit\nwith L2 penalty", output)
    elif model_name == "KNN":
        settings = _settings(
            estimator,
            (("Neighbors (k)", "n_neighbors"), ("Neighbor weights", "weights"),
             ("Distance metric", "metric")),
        )
        stages = (
            inputs, "Measure feature\ndistances",
            f"Select {params['n_neighbors']} nearest\nneighbors",
            f"Combine by\n{params['weights']} weights", output,
        )
    elif model_name == "Neural Network":
        layer_sizes = params["hidden_layer_sizes"]
        hidden_layers = (layer_sizes,) if isinstance(layer_sizes, int) else layer_sizes
        activation = params["activation"]
        settings = (
            ("Input features", str(input_count)),
            ("Hidden layer count", str(len(hidden_layers))),
            ("Hidden layers (neurons)", _format_setting(hidden_layers)),
            ("Activation", _format_setting(activation)),
            ("Optimizer", _format_setting(params["solver"])),
            ("Initial learning rate", _format_setting(params["learning_rate_init"])),
            ("L2 penalty (alpha)", _format_setting(params["alpha"])),
            ("Batch size", _format_setting(params["batch_size"])),
            ("Maximum iterations", _format_setting(params["max_iter"])),
            ("Input scaling", "StandardScaler" if input_scaled else "None"),
            ("Target scaling", "StandardScaler" if target_scaled else "None"),
        )
        stages = (
            inputs, "Standardize\ninputs",
            *(
                f"Dense layer\n{size} · {activation}"
                for size in hidden_layers
            ),
            "Output\n1 target", "Inverse-scale\nprediction",
        )
    elif model_name == "Lasso Regression":
        settings = _settings(
            estimator, (("L1 penalty (alpha)", "alpha"), ("Maximum iterations", "max_iter"))
        ) + (
            ("Input scaling", "StandardScaler" if input_scaled else "None"),
            ("Target scaling", "StandardScaler" if target_scaled else "None"),
        )
        stages = (inputs, "Standardize\ninputs / target", "Linear fit\nwith L1 penalty", "Inverse-scale\nprediction")
    elif model_name == "Elastic Net":
        settings = _settings(
            estimator,
            (("Penalty (alpha)", "alpha"), ("L1 ratio", "l1_ratio"),
             ("Maximum iterations", "max_iter")),
        ) + (
            ("Input scaling", "StandardScaler" if input_scaled else "None"),
            ("Target scaling", "StandardScaler" if target_scaled else "None"),
        )
        stages = (inputs, "Standardize\ninputs / target", "Linear fit\nwith L1 + L2 penalties", "Inverse-scale\nprediction")
    elif model_name == "SVR (RBF)":
        settings = _settings(
            estimator,
            (("Kernel", "kernel"), ("C", "C"), ("Epsilon", "epsilon"),
             ("Gamma", "gamma")),
        ) + (
            ("Input scaling", "StandardScaler" if input_scaled else "None"),
            ("Target scaling", "StandardScaler" if target_scaled else "None"),
        )
        stages = (
            inputs, "Standardize\ninputs / target",
            "RBF kernel\nsimilarities", "Support-vector\nregression",
            "Inverse-scale\nprediction",
        )
    elif model_name == "Extra Trees":
        settings = _settings(
            estimator,
            (("Trees", "n_estimators"), ("Maximum depth", "max_depth"),
             ("Bootstrap sampling", "bootstrap")),
        )
        stages = (
            inputs, "Randomized\nsplit thresholds",
            f"{params['n_estimators']} trees\nin parallel",
            "Average tree\npredictions", output,
        )
    else:
        raise ValueError(f"No model guide is defined for {model_name!r}.")

    training = _training_details(
        model_name, model, estimator, training_row_count
    )
    return ModelGuide(description, caution, settings, training, stages)


def model_flow_figure(guide: ModelGuide):
    box_width = 1.8
    box_height = 0.9
    gap = 0.45
    step = box_width + gap
    figure_width = max(8, len(guide.stages) * step - gap + 0.6)
    figure = Figure(figsize=(figure_width, 2.1))
    FigureCanvasAgg(figure)
    axis = figure.subplots()

    for index, label in enumerate(guide.stages):
        x = 0.3 + index * step
        box = FancyBboxPatch(
            (x, 0.55), box_width, box_height,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor="#e8f5fb", edgecolor="#176b87", linewidth=1.4,
        )
        axis.add_patch(box)
        axis.text(
            x + box_width / 2, 1.0, label,
            ha="center", va="center", fontsize=9, color="#12313d",
        )
        if index < len(guide.stages) - 1:
            axis.add_patch(FancyArrowPatch(
                (x + box_width + 0.04, 1.0),
                (x + step - 0.04, 1.0),
                arrowstyle="-|>", mutation_scale=12,
                color="#176b87", linewidth=1.3,
            ))

    axis.set_xlim(0, figure_width)
    axis.set_ylim(0.25, 1.75)
    axis.axis("off")
    figure.tight_layout()
    return figure
