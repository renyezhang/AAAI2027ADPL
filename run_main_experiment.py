from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, mean_squared_error
from scipy.stats import t as student_t

from learned_baselines import (BASELINE_SPEC, fitted_score_audit,
                               fit_plugin_coordinates)

MECHANISMS = np.array(["N", "T", "R+", "R-"], dtype=object)

METHOD_DISPLAY = {
    "oracle_private": "Oracle private",
    "orthogonal_private": "ADPL",
    "oracle_sensitive_blind": "Oracle sensitive-blind",
    "learned_sensitive_blind": "LSB",
    "posthoc_randomized_response": "Vanilla post-hoc RR",
    "strengthened_posthoc_rr": "SPR",
    "plugin_private": "PI",
}

TABLE_METHODS = {
    "oracle_private": "Oracle", "oracle_sensitive_blind": "OSB",
    "learned_sensitive_blind": "LSB", "posthoc_randomized_response": "VPR",
    "strengthened_posthoc_rr": "SPR", "plugin_private": "PI",
    "orthogonal_private": "ADPL",
}

# Files produced by the earlier verbose version and by this lean version.
# Only these known files are removed; unrelated user files are untouched.
GENERATED_FILENAMES = {
    "results_long.csv",
    "results_summary.csv",
    "coordinate_and_nuisance_metrics.csv",
    "mechanism_shares.csv",
    "mechanism_shares_summary.csv",
    "test_predictions_repetition_0.csv",
    "validation_report.json",
    "experiment_config.json",
    "welfare_vs_epsilon.png",
    "welfare_vs_epsilon.svg",
    "regret_vs_epsilon.png",
    "regret_vs_epsilon.svg",
    "mechanism_shares.png",
    "regret_bound_diagnostic.png",
    "coordinate_M_scatter.png",
    "coordinate_H_scatter.png",
    "main_results.csv",
    "main_results_by_repetition.csv",
    "main_experiment_figures.pdf",
    "dataset_usage_report.csv",
    "optimization_audit.csv", "paired_differences.csv",
    "paper_table.csv", "paper_table.tex", "manifest.json",
}


@dataclass(frozen=True)
class ExperimentConfig:
    data_dir: str
    dataset: str
    output_dir: str
    x_columns: tuple[str, ...]
    repetitions: int
    test_fraction: float
    nuisance_fraction: float
    seed: int
    clip_eta: float
    epsilons: tuple[float, ...]
    coordinate_learner: str
    local_beta: float
    bandwidth_scale: float
    singular_fallback: str
    nuisance_trees: int
    nuisance_min_samples_leaf: int
    nuisance_max_depth: int | None
    coordinate_trees: int
    coordinate_min_samples_leaf: int
    coordinate_max_depth: int | None
    make_plots: bool
    save_repetition_results: bool


def lambda_from_epsilon(epsilon: float) -> float:
    """Return lambda_epsilon=tanh(epsilon/2), with lambda_infinity=1."""
    if math.isinf(epsilon):
        return 1.0
    if epsilon < 0 or math.isnan(epsilon):
        raise ValueError("epsilon must be nonnegative; infinity is allowed.")
    return float(math.tanh(epsilon / 2.0))


def epsilon_label(epsilon: float) -> str:
    return "inf" if math.isinf(epsilon) else f"{epsilon:g}"


def parse_epsilons(text: str) -> tuple[float, ...]:
    values: list[float] = []
    for token in text.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token in {"inf", "infinity", "+inf", "+infinity"}:
            value = math.inf
        else:
            value = float(token)
        if value < 0 or math.isnan(value):
            raise argparse.ArgumentTypeError("epsilons must be nonnegative")
        values.append(value)

    if not values:
        raise argparse.ArgumentTypeError("at least one epsilon is required")
    return tuple(dict.fromkeys(values))


class LocalLinearRegressor:
    """
    Compact-support local-linear regression on normalized public covariates.

    The bandwidth follows the paper's representative order
        h ~ (log n / n)^(1 / (2 beta + d)).
    """

    def __init__(
        self,
        beta: float = 2.0,
        bandwidth_scale: float = 1.0,
        singular_fallback: str = "zero",
        condition_limit: float = 1e12,
    ) -> None:
        if beta <= 0:
            raise ValueError("beta must be positive")
        if bandwidth_scale <= 0:
            raise ValueError("bandwidth_scale must be positive")
        if singular_fallback not in {"zero", "weighted_mean"}:
            raise ValueError(
                "singular_fallback must be either 'zero' or 'weighted_mean'"
            )

        self.beta = float(beta)
        self.bandwidth_scale = float(bandwidth_scale)
        self.singular_fallback = singular_fallback
        self.condition_limit = float(condition_limit)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LocalLinearRegressor":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x must be 2D and have the same number of rows as y")
        if len(x) < x.shape[1] + 2:
            raise ValueError("too few observations for local-linear regression")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("local-linear inputs must be finite")

        self.x_min_ = x.min(axis=0)
        x_range = x.max(axis=0) - self.x_min_
        self.x_range_ = np.where(x_range > 0, x_range, 1.0)
        self.x_train_ = (x - self.x_min_) / self.x_range_
        self.y_train_ = y
        self.n_, self.d_ = self.x_train_.shape

        base = max(math.log(max(self.n_, 3)) / self.n_, np.finfo(float).eps)
        exponent = 1.0 / (2.0 * self.beta + self.d_)
        self.bandwidth_ = max(
            self.bandwidth_scale * base**exponent,
            1e-6,
        )
        self.fallback_count_ = 0
        return self

    def _fallback(self, weights: np.ndarray) -> float:
        self.fallback_count_ += 1
        if self.singular_fallback == "weighted_mean" and weights.sum() > 0:
            return float(np.average(self.y_train_, weights=weights))
        return 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "x_train_"):
            raise RuntimeError("fit must be called before predict")

        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.d_:
            raise ValueError("prediction features have the wrong dimension")

        x_scaled = (x - self.x_min_) / self.x_range_
        predictions = np.empty(len(x_scaled), dtype=float)
        p = self.d_ + 1

        for i, query in enumerate(x_scaled):
            scaled_diff = (self.x_train_ - query) / self.bandwidth_
            radius_sq = np.einsum("ij,ij->i", scaled_diff, scaled_diff)
            weights = np.maximum(1.0 - radius_sq, 0.0)
            active = weights > 0

            if int(active.sum()) < p:
                predictions[i] = self._fallback(weights)
                continue

            z = np.column_stack(
                [np.ones(int(active.sum())), scaled_diff[active]]
            )
            w = weights[active]
            y_local = self.y_train_[active]
            gram = z.T @ (w[:, None] * z)
            rhs = z.T @ (w * y_local)

            try:
                if np.linalg.matrix_rank(gram) < p:
                    raise np.linalg.LinAlgError("rank-deficient local Gram matrix")
                if np.linalg.cond(gram) > self.condition_limit:
                    raise np.linalg.LinAlgError("ill-conditioned local Gram matrix")
                predictions[i] = float(np.linalg.solve(gram, rhs)[0])
            except np.linalg.LinAlgError:
                predictions[i] = self._fallback(weights)

        return predictions


@dataclass
class NuisanceModels:
    propensity: object
    outcome0: object
    outcome1: object


def _make_propensity_model(
    config: ExperimentConfig,
    random_state: int,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=config.nuisance_trees,
        min_samples_leaf=config.nuisance_min_samples_leaf,
        max_depth=config.nuisance_max_depth,
        max_features=1.0,
        n_jobs=1,
        random_state=random_state,
    )


def _make_outcome_model(
    config: ExperimentConfig,
    random_state: int,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=config.nuisance_trees,
        min_samples_leaf=config.nuisance_min_samples_leaf,
        max_depth=config.nuisance_max_depth,
        max_features=1.0,
        n_jobs=1,
        random_state=random_state,
    )


def fit_nuisance_models(
    nuisance_df: pd.DataFrame,
    x_columns: Sequence[str],
    config: ExperimentConfig,
    random_state: int,
) -> NuisanceModels:
    """Fit e(x,s), mu_0(x,s), and mu_1(x,s) on the nuisance split."""
    features = nuisance_df[list(x_columns) + ["S"]].to_numpy(dtype=float)
    action = nuisance_df["A"].to_numpy(dtype=int)
    outcome = nuisance_df["Y"].to_numpy(dtype=float)

    if np.unique(action).size < 2:
        propensity: object = DummyClassifier(strategy="prior").fit(features, action)
    else:
        propensity = _make_propensity_model(config, random_state).fit(
            features,
            action,
        )

    outcome_models: list[object] = []
    for action_value in (0, 1):
        mask = action == action_value
        if int(mask.sum()) < max(10, config.nuisance_min_samples_leaf):
            model: object = DummyRegressor(strategy="mean").fit(
                features[mask],
                outcome[mask],
            )
        else:
            model = _make_outcome_model(
                config,
                random_state + 101 + action_value,
            ).fit(features[mask], outcome[mask])
        outcome_models.append(model)

    return NuisanceModels(
        propensity=propensity,
        outcome0=outcome_models[0],
        outcome1=outcome_models[1],
    )


def predict_nuisance(
    models: NuisanceModels,
    data: pd.DataFrame,
    x_columns: Sequence[str],
    clip_eta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = data[list(x_columns) + ["S"]].to_numpy(dtype=float)

    probabilities = models.propensity.predict_proba(features)
    classes = np.asarray(models.propensity.classes_)
    if 1 in classes:
        class_one_index = int(np.flatnonzero(classes == 1)[0])
        e_hat = probabilities[:, class_one_index]
    else:
        e_hat = np.zeros(len(data), dtype=float)

    e_hat = np.clip(e_hat, clip_eta, 1.0 - clip_eta)
    mu0_hat = np.asarray(models.outcome0.predict(features), dtype=float)
    mu1_hat = np.asarray(models.outcome1.predict(features), dtype=float)
    return mu0_hat, mu1_hat, e_hat


def aipw_score(
    action: np.ndarray,
    outcome: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    propensity: np.ndarray,
) -> np.ndarray:
    """Equation (6) of the paper."""
    action = np.asarray(action, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    return (
        mu1
        - mu0
        + action * (outcome - mu1) / propensity
        - (1.0 - action) * (outcome - mu0) / (1.0 - propensity)
    )


def fit_coordinate_models(
    x: np.ndarray,
    psi_m: np.ndarray,
    psi_h: np.ndarray,
    config: ExperimentConfig,
    random_state: int,
) -> tuple[object, object]:
    """Regress Psi_M and Psi_H on public X only."""
    if config.coordinate_learner == "local_linear":
        model_m = LocalLinearRegressor(
            beta=config.local_beta,
            bandwidth_scale=config.bandwidth_scale,
            singular_fallback=config.singular_fallback,
        ).fit(x, psi_m)
        model_h = LocalLinearRegressor(
            beta=config.local_beta,
            bandwidth_scale=config.bandwidth_scale,
            singular_fallback=config.singular_fallback,
        ).fit(x, psi_h)
        return model_m, model_h

    if config.coordinate_learner == "random_forest":
        kwargs = {
            "n_estimators": config.coordinate_trees,
            "min_samples_leaf": config.coordinate_min_samples_leaf,
            "max_depth": config.coordinate_max_depth,
            "max_features": 1.0,
            "n_jobs": 1,
        }
        model_m = RandomForestRegressor(
            **kwargs,
            random_state=random_state + 211,
        ).fit(x, psi_m)
        model_h = RandomForestRegressor(
            **kwargs,
            random_state=random_state + 223,
        ).fit(x, psi_h)
        return model_m, model_h

    raise ValueError(f"Unknown coordinate learner: {config.coordinate_learner}")


def canonical_policy(
    m: np.ndarray,
    h: np.ndarray,
    epsilon: float,
) -> dict[str, np.ndarray]:
    """Theorem 4.2 with the fixed tie order N < T < R+ < R-."""
    m = np.asarray(m, dtype=float)
    h = np.asarray(h, dtype=float)
    lam = lambda_from_epsilon(epsilon)

    scores = np.column_stack(
        [
            np.zeros_like(m),
            m,
            0.5 * (m + lam * h),
            0.5 * (m - lam * h),
        ]
    )
    index = np.argmax(scores, axis=1)

    q0_values = np.array(
        [0.0, 1.0, (1.0 - lam) / 2.0, (1.0 + lam) / 2.0]
    )
    q1_values = np.array(
        [0.0, 1.0, (1.0 + lam) / 2.0, (1.0 - lam) / 2.0]
    )

    return {
        "mechanism": MECHANISMS[index],
        "q0": q0_values[index],
        "q1": q1_values[index],
    }


def sensitive_blind_policy(m: np.ndarray) -> dict[str, np.ndarray]:
    """Best N/T rule based on the supplied common coordinate."""
    treat = np.asarray(m, dtype=float) > 0.0
    q = treat.astype(float)
    return {
        "mechanism": np.where(treat, "T", "N"),
        "q0": q,
        "q1": q,
    }


def posthoc_randomized_response_policy(
    m: np.ndarray,
    h: np.ndarray,
    epsilon: float,
) -> dict[str, np.ndarray]:
    """
    Learn the unconstrained deterministic state-specific actions, then apply
    binary randomized response.
    """
    m = np.asarray(m, dtype=float)
    h = np.asarray(h, dtype=float)

    c0 = 0.5 * (m - h)
    c1 = 0.5 * (m + h)
    recommendation0 = (c0 > 0).astype(float)
    recommendation1 = (c1 > 0).astype(float)

    lam = lambda_from_epsilon(epsilon)
    low = (1.0 - lam) / 2.0
    return {
        "mechanism": np.full(len(m), "RR", dtype=object),
        "q0": low + lam * recommendation0,
        "q1": low + lam * recommendation1,
    }


def strengthened_posthoc_rr_policy(
    m: np.ndarray,
    h: np.ndarray,
    epsilon: float,
) -> dict[str, np.ndarray]:
    """
    Strengthened/gated post-hoc randomized-response baseline.

    First learn the unconstrained deterministic state-specific recommendations

        r0(x) = 1{C0(x) > 0},   r1(x) = 1{C1(x) > 0},

    where C0=(M-H)/2 and C1=(M+H)/2. Then map

        (r0, r1) = (0, 0) -> N,
        (r0, r1) = (1, 1) -> T,
        (r0, r1) = (0, 1) -> R+,
        (r0, r1) = (1, 0) -> R-.

    Thus randomization is introduced only when the two state-specific
    non-private recommendations disagree. Every returned mechanism satisfies
    epsilon-action-LDP exactly.
    """
    m = np.asarray(m, dtype=float)
    h = np.asarray(h, dtype=float)
    if m.shape != h.shape:
        raise ValueError("m and h must have the same shape")

    c0 = 0.5 * (m - h)
    c1 = 0.5 * (m + h)
    recommendation0 = c0 > 0.0
    recommendation1 = c1 > 0.0

    lam = lambda_from_epsilon(epsilon)
    low = (1.0 - lam) / 2.0
    high = (1.0 + lam) / 2.0

    q0 = np.empty_like(m, dtype=float)
    q1 = np.empty_like(m, dtype=float)
    mechanism = np.empty(m.shape, dtype=object)

    both_zero = ~recommendation0 & ~recommendation1
    both_one = recommendation0 & recommendation1
    zero_one = ~recommendation0 & recommendation1
    one_zero = recommendation0 & ~recommendation1

    q0[both_zero] = 0.0
    q1[both_zero] = 0.0
    mechanism[both_zero] = "N"

    q0[both_one] = 1.0
    q1[both_one] = 1.0
    mechanism[both_one] = "T"

    q0[zero_one] = low
    q1[zero_one] = high
    mechanism[zero_one] = "R+"

    q0[one_zero] = high
    q1[one_zero] = low
    mechanism[one_zero] = "R-"

    return {
        "mechanism": mechanism,
        "q0": q0,
        "q1": q1,
    }


def action_ldp_violation(
    q0: np.ndarray,
    q1: np.ndarray,
    epsilon: float,
) -> float:
    """Maximum positive violation of the four binary action-LDP inequalities."""
    if math.isinf(epsilon):
        return 0.0

    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    multiplier = math.exp(epsilon)

    violations = np.concatenate(
        [
            q0 - multiplier * q1,
            q1 - multiplier * q0,
            (1.0 - q0) - multiplier * (1.0 - q1),
            (1.0 - q1) - multiplier * (1.0 - q0),
        ]
    )
    return float(max(0.0, np.max(violations)))


def evaluate_policy(
    test_df: pd.DataFrame,
    q0: np.ndarray,
    q1: np.ndarray,
    oracle_incremental: float,
) -> dict[str, float]:
    """
    Evaluate exact synthetic welfare:
        V(q)=V_base+E[C0(X)q0(X)+C1(X)q1(X)].
    """
    m = test_df["M"].to_numpy(dtype=float)
    h = test_df["H"].to_numpy(dtype=float)
    c0 = 0.5 * (m - h)
    c1 = 0.5 * (m + h)

    base_value = float(test_df["mu0"].mean())
    incremental_value = float(np.mean(c0 * q0 + c1 * q1))
    return {
        "welfare": base_value + incremental_value,
        "incremental_value": incremental_value,
        "regret": oracle_incremental - incremental_value,
    }


def validate_dataset(
    data: pd.DataFrame,
    x_columns: Sequence[str],
) -> None:
    """Fail early if the fully synthetic CSV lacks required variables."""
    required = set(x_columns) | {
        "S",
        "A",
        "Y",
        "M",
        "H",
        "mu0",
        "mu1",
        "e0",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"The CSV is missing required columns: {missing}")
    if data.empty:
        raise ValueError("The CSV contains no rows")
    if data[list(required)].isna().any().any():
        raise ValueError("Required columns contain missing values")
    if not set(data["S"].unique()).issubset({0, 1}):
        raise ValueError("S must be binary")
    if not set(data["A"].unique()).issubset({0, 1}):
        raise ValueError("A must be binary")


def make_honest_indices(
    n: int,
    test_fraction: float,
    nuisance_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    permutation = rng.permutation(n)

    n_test = min(max(int(round(test_fraction * n)), 1), n - 2)
    test_idx = permutation[:n_test]
    training_idx = permutation[n_test:]

    n_nuisance = min(
        max(int(round(nuisance_fraction * len(training_idx))), 1),
        len(training_idx) - 1,
    )
    nuisance_idx = training_idx[:n_nuisance]
    regression_idx = training_idx[n_nuisance:]
    return nuisance_idx, regression_idx, test_idx


def _safe_log_loss(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> float:
    try:
        return float(log_loss(y_true, probability, labels=[0, 1]))
    except ValueError:
        return float("nan")


def run_one_repetition(
    data: pd.DataFrame,
    config: ExperimentConfig,
    repetition: int,
    optimization_audit: list | None = None,
) -> list[dict[str, object]]:
    """Run one honest-split repetition and return only compact result rows."""
    rng = np.random.default_rng(config.seed + 1009 * repetition)
    nuisance_idx, regression_idx, test_idx = make_honest_indices(
        len(data),
        config.test_fraction,
        config.nuisance_fraction,
        rng,
    )

    nuisance_df = data.iloc[nuisance_idx].reset_index(drop=True)
    regression_df = data.iloc[regression_idx].reset_index(drop=True)
    test_df = data.iloc[test_idx].reset_index(drop=True)

    if nuisance_df["A"].nunique() < 2:
        warnings.warn(
            f"Repetition {repetition}: nuisance split has one action class.",
            RuntimeWarning,
        )

    nuisance_models = fit_nuisance_models(
        nuisance_df,
        config.x_columns,
        config,
        random_state=config.seed + 1009 * repetition,
    )

    mu0_reg, mu1_reg, e_reg = predict_nuisance(
        nuisance_models,
        regression_df,
        config.x_columns,
        config.clip_eta,
    )

    phi_hat = aipw_score(
        regression_df["A"].to_numpy(dtype=float),
        regression_df["Y"].to_numpy(dtype=float),
        mu0_reg,
        mu1_reg,
        e_reg,
    )
    psi_m = phi_hat
    psi_h = (
        2.0 * regression_df["S"].to_numpy(dtype=float) - 1.0
    ) * phi_hat

    x_reg = regression_df[list(config.x_columns)].to_numpy(dtype=float)
    model_m, model_h = fit_coordinate_models(
        x_reg,
        psi_m,
        psi_h,
        config,
        random_state=config.seed + 1009 * repetition,
    )

    x_test = test_df[list(config.x_columns)].to_numpy(dtype=float)
    m_hat = np.asarray(model_m.predict(x_test), dtype=float)
    h_hat = np.asarray(model_h.predict(x_test), dtype=float)
    m_true = test_df["M"].to_numpy(dtype=float)
    h_true = test_df["H"].to_numpy(dtype=float)

    # Independent learned score: P(S|X) times outcome-regression effects.
    # PI needs no honest second stage, so give it ALL non-test records.
    pi_train = pd.concat([nuisance_df, regression_df], ignore_index=True)
    pi_m, pi_h = fit_plugin_coordinates(
        pi_train[list(config.x_columns)].to_numpy(float),
        pi_train["S"].to_numpy(int), pi_train["A"].to_numpy(int),
        pi_train["Y"].to_numpy(float), x_test,
        seed=config.seed+1009*repetition, trees=config.nuisance_trees,
        min_leaf=config.nuisance_min_samples_leaf,
        max_depth=config.nuisance_max_depth,
    )

    mu0_test_hat, mu1_test_hat, e_test_hat = predict_nuisance(
        nuisance_models,
        test_df,
        config.x_columns,
        config.clip_eta,
    )

    common_diagnostics = {
        "M_MAE": float(np.mean(np.abs(m_hat - m_true))),
        "H_MAE": float(np.mean(np.abs(h_hat - h_true))),
        "M_RMSE": float(np.sqrt(mean_squared_error(m_true, m_hat))),
        "H_RMSE": float(np.sqrt(mean_squared_error(h_true, h_hat))),
        "e_MAE": float(
            np.mean(
                np.abs(
                    e_test_hat
                    - test_df["e0"].to_numpy(dtype=float)
                )
            )
        ),
        "e_log_loss": _safe_log_loss(
            test_df["A"].to_numpy(dtype=int),
            e_test_hat,
        ),
        "mu0_MAE": float(
            np.mean(
                np.abs(
                    mu0_test_hat
                    - test_df["mu0"].to_numpy(dtype=float)
                )
            )
        ),
        "mu1_MAE": float(
            np.mean(
                np.abs(
                    mu1_test_hat
                    - test_df["mu1"].to_numpy(dtype=float)
                )
            )
        ),
    }

    results: list[dict[str, object]] = []

    for epsilon in config.epsilons:
        lam = lambda_from_epsilon(epsilon)

        oracle = canonical_policy(m_true, h_true, epsilon)
        learned = canonical_policy(m_hat, h_hat, epsilon)
        oracle_blind = sensitive_blind_policy(m_true)
        learned_blind = sensitive_blind_policy(m_hat)
        posthoc = posthoc_randomized_response_policy(m_hat, h_hat, epsilon)
        strengthened_posthoc = strengthened_posthoc_rr_policy(
            m_hat,
            h_hat,
            epsilon,
        )

        oracle_eval = evaluate_policy(
            test_df,
            oracle["q0"],
            oracle["q1"],
            oracle_incremental=0.0,
        )
        oracle_incremental = oracle_eval["incremental_value"]

        policies = {
            "oracle_private": oracle,
            "orthogonal_private": learned,
            "oracle_sensitive_blind": oracle_blind,
            "learned_sensitive_blind": learned_blind,
            "posthoc_randomized_response": posthoc,
            "strengthened_posthoc_rr": strengthened_posthoc,
            "plugin_private": canonical_policy(pi_m, pi_h, epsilon),
        }

        audit = fitted_score_audit(
            m_hat, h_hat, policies, adpl="orthogonal_private",
            spr="strengthened_posthoc_rr", vpr="posthoc_randomized_response",
            lsb="learned_sensitive_blind",
        )
        if optimization_audit is not None:
            optimization_audit.append({"repetition": repetition, "epsilon": epsilon, **audit})

        for method, policy in policies.items():
            metrics = evaluate_policy(
                test_df,
                policy["q0"],
                policy["q1"],
                oracle_incremental=oracle_incremental,
            )
            violation = action_ldp_violation(policy["q0"], policy["q1"], epsilon)
            if violation > 1e-10 or metrics["regret"] < -1e-10:
                raise AssertionError(f"Invalid privacy/oracle comparison: {method}, epsilon={epsilon}")

            row: dict[str, object] = {
                "repetition": repetition,
                "epsilon": epsilon,
                "epsilon_label": epsilon_label(epsilon),
                "lambda_epsilon": lam,
                "method": method,
                "method_display": METHOD_DISPLAY[method],
                **metrics,
                "privacy_violation": action_ldp_violation(
                    policy["q0"],
                    policy["q1"],
                    epsilon,
                ),
                "mechanism_accuracy": float("nan"),
                "margin_free_bound": float("nan"),
                "M_MAE": float("nan"),
                "H_MAE": float("nan"),
                "M_RMSE": float("nan"),
                "H_RMSE": float("nan"),
                "e_MAE": float("nan"),
                "e_log_loss": float("nan"),
                "mu0_MAE": float("nan"),
                "mu1_MAE": float("nan"),
            }

            if method == "orthogonal_private":
                row["mechanism_accuracy"] = float(
                    np.mean(
                        learned["mechanism"]
                        == oracle["mechanism"]
                    )
                )
                row["margin_free_bound"] = (
                    2.0 * common_diagnostics["M_MAE"]
                    + lam * common_diagnostics["H_MAE"]
                )
                row.update(common_diagnostics)

            results.append(row)

    print(
        f"Completed repetition {repetition + 1}/{config.repetitions}: "
        f"M MAE={common_diagnostics['M_MAE']:.4f}, "
        f"H MAE={common_diagnostics['H_MAE']:.4f}", flush=True,
    )
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Create the single final result table."""
    group_columns = [
        "epsilon",
        "epsilon_label",
        "lambda_epsilon",
        "method",
        "method_display",
    ]

    summary = (
        results.groupby(group_columns, dropna=False, sort=False)
        .agg(
            repetitions=("repetition", "nunique"),
            welfare_mean=("welfare", "mean"),
            welfare_sd=("welfare", "std"),
            regret_mean=("regret", "mean"),
            regret_sd=("regret", "std"),
            privacy_violation_max=("privacy_violation", "max"),
            mechanism_accuracy_mean=("mechanism_accuracy", "mean"),
            margin_free_bound_mean=("margin_free_bound", "mean"),
            M_MAE_mean=("M_MAE", "mean"),
            H_MAE_mean=("H_MAE", "mean"),
            M_RMSE_mean=("M_RMSE", "mean"),
            H_RMSE_mean=("H_RMSE", "mean"),
            e_MAE_mean=("e_MAE", "mean"),
            e_log_loss_mean=("e_log_loss", "mean"),
            mu0_MAE_mean=("mu0_MAE", "mean"),
            mu1_MAE_mean=("mu1_MAE", "mean"),
        )
        .reset_index()
    )

    summary["welfare_se"] = (
        summary["welfare_sd"] / np.sqrt(summary["repetitions"])
    )
    summary["regret_se"] = (
        summary["regret_sd"] / np.sqrt(summary["repetitions"])
    )
    summary["welfare_ci95"] = 1.96 * summary["welfare_se"]
    summary["regret_ci95"] = 1.96 * summary["regret_se"]

    column_order = [
        "epsilon",
        "epsilon_label",
        "lambda_epsilon",
        "method",
        "method_display",
        "repetitions",
        "welfare_mean",
        "welfare_sd",
        "welfare_se",
        "welfare_ci95",
        "regret_mean",
        "regret_sd",
        "regret_se",
        "regret_ci95",
        "privacy_violation_max",
        "mechanism_accuracy_mean",
        "margin_free_bound_mean",
        "M_MAE_mean",
        "H_MAE_mean",
        "M_RMSE_mean",
        "H_RMSE_mean",
        "e_MAE_mean",
        "e_log_loss_mean",
        "mu0_MAE_mean",
        "mu1_MAE_mean",
    ]
    return summary[column_order]


def _plot_welfare(
    summary: pd.DataFrame,
    epsilons: Sequence[float],
    output_path: Path,
) -> None:
    labels = [epsilon_label(value) for value in epsilons]
    x = np.arange(len(labels), dtype=float)

    figure, axis = plt.subplots(figsize=(6, 4))
    for method in METHOD_DISPLAY:
        subset = (
            summary[summary["method"] == method]
            .set_index("epsilon_label")
        )
        means = np.array(
            [subset.loc[label, "welfare_mean"] for label in labels]
        )
        errors = np.array(
            [subset.loc[label, "welfare_ci95"] for label in labels]
        )
        axis.errorbar(
            x,
            means,
            yerr=errors,
            marker="o",
            capsize=3,
            label=METHOD_DISPLAY[method],
        )

    axis.set_xticks(x, labels)
    axis.set_xlabel(r"Privacy budget $\epsilon$")
    axis.set_ylabel("Policy welfare")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, format="svg")
    plt.close(figure)


def _plot_regret(
    summary: pd.DataFrame,
    epsilons: Sequence[float],
    output_path: Path,
) -> None:
    labels = [epsilon_label(value) for value in epsilons]
    x = np.arange(len(labels), dtype=float)
    methods = [
        "orthogonal_private",
        "oracle_sensitive_blind",
        "learned_sensitive_blind",
        "posthoc_randomized_response",
        "strengthened_posthoc_rr",
        "plugin_private",
    ]

    figure, axis = plt.subplots(figsize=(6, 4))
    for method in methods:
        subset = (
            summary[summary["method"] == method]
            .set_index("epsilon_label")
        )
        means = np.array(
            [subset.loc[label, "regret_mean"] for label in labels]
        )
        errors = np.array(
            [subset.loc[label, "regret_ci95"] for label in labels]
        )
        axis.errorbar(
            x,
            means,
            yerr=errors,
            marker="o",
            capsize=3,
            label=METHOD_DISPLAY[method],
        )

    axis.axhline(0.0, linewidth=1.0)
    axis.set_xticks(x, labels)
    axis.set_xlabel(r"Privacy budget $\epsilon$")
    axis.set_ylabel("Regret relative to private oracle")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, format="svg")
    plt.close(figure)


def save_figures_svg(
    summary: pd.DataFrame,
    epsilons: Sequence[float],
    output_dir: Path,
) -> list[Path]:
    """Save each figure as a separate SVG file."""
    paths = []
    welfare_path = output_dir / "welfare_vs_epsilon.svg"
    _plot_welfare(summary, epsilons, welfare_path)
    paths.append(welfare_path)

    regret_path = output_dir / "regret_vs_epsilon.svg"
    _plot_regret(summary, epsilons, regret_path)
    paths.append(regret_path)
    return paths


def cleanup_generated_outputs(output_dir: Path) -> None:
    """
    Remove only known outputs from earlier runs, including files created by
    the previous verbose script.
    """
    for filename in GENERATED_FILENAMES:
        path = output_dir / filename
        if path.is_file():
            path.unlink()


def save_comparison_tables(results, summary, output_dir, dataset):
    """Paired Monte Carlo inference and manuscript rows, with SD (not SE)."""
    paired = []
    for epsilon, group in results.groupby("epsilon", sort=False):
        proposed = group[group.method == "orthogonal_private"].set_index("repetition")
        for method, label in TABLE_METHODS.items():
            if label == "ADPL":
                continue
            baseline = group[group.method == method].set_index("repetition")
            if not proposed.index.equals(baseline.index):
                raise AssertionError("Unpaired repetitions")
            for metric in ("welfare", "regret"):
                difference = proposed[metric]-baseline[metric]
                n = len(difference)
                se = difference.std(ddof=1)/math.sqrt(n)
                half = student_t.ppf(.975, n-1)*se if n > 1 else float("nan")
                paired.append({"epsilon": epsilon, "comparison": f"ADPL - {label}",
                               "metric": metric, "n": n, "mean": difference.mean(),
                               "sd": difference.std(ddof=1), "se": se,
                               "ci95_low": difference.mean()-half,
                               "ci95_high": difference.mean()+half,
                               "adpl_wins": int((difference > 1e-12).sum()) if metric == "welfare" else None})
    pd.DataFrame(paired).to_csv(output_dir/"paired_differences.csv", index=False)
    epsilons = list(dict.fromkeys(summary.epsilon))
    indexed = summary.set_index(["method", "epsilon"])
    counts = summary.repetitions.unique()
    if len(counts) != 1:
        raise AssertionError("Unequal repetition counts")
    headers = ["Method"]
    for epsilon in epsilons:
        headers.extend([f"epsilon={epsilon_label(epsilon)} {m}" for m in ("Welfare", "Regret")])
    csv_rows, tex_rows = [], []
    for method, label in TABLE_METHODS.items():
        csv_row, tex_row = [label], [label]
        for epsilon in epsilons:
            record = indexed.loc[(method, epsilon)]
            for metric in ("welfare", "regret"):
                if label == "Oracle" and metric == "regret":
                    csv_row.append("-")
                    tex_row.append("--")
                else:
                    mean, sd = record[f"{metric}_mean"], record[f"{metric}_sd"]
                    csv_row.append(f"{mean:.4f} ± {sd:.4f}")
                    tex_row.append(f"${mean:.4f}\\pm{sd:.4f}$")
        csv_rows.append(csv_row)
        tex_rows.append(" & ".join(tex_row)+r" \\")
    pd.DataFrame(csv_rows, columns=headers).to_csv(output_dir/"paper_table.csv", index=False)
    groups = [r"\multicolumn{2}{c}{$\epsilon="+
              (r"\infty" if math.isinf(e) else f"{e:g}")+r"$}" for e in epsilons]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{Synthetic "+dataset+r". Mean $\pm$ SD over "+str(int(counts[0]))+
             r" repetitions. Regret uses the same-budget private oracle. PI estimates outcome regressions and "
             r"sensitive-state prevalence using all non-test observations and can select all four private channels.}",
             r"\label{tab:learned-baselines-"+dataset+r"}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l"+"rr"*len(epsilons)+"}", r"\toprule",
             "Method & "+" & ".join(groups)+r" \\",
             " & "+" & ".join([r"Welfare $\uparrow$ & Regret $\downarrow$"]*len(epsilons))+r" \\",
             r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (output_dir/"paper_table.tex").write_text("\n".join(lines)+"\n")


def run_experiment(config: ExperimentConfig) -> dict[str, Path]:
    # Refuse before entering failure handling: an existing run's manifest
    # belongs to that run and must not be marked failed by a colliding command.
    root = Path(config.output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose a new output directory; preserving {root}")
    # S1 and S2 are distinct estimands. Never pool the two DGPs into one mean.
    if config.dataset == "both":
        paths = {}
        for dataset in ("S1", "S2"):
            for name, path in run_experiment(replace(config, dataset=dataset, output_dir=str(root/dataset))).items():
                paths[f"{dataset}_{name}"] = path
        return paths
    try:
        return _run_single_experiment(config)
    except BaseException as exc:
        path = Path(config.output_dir)/"manifest.json"
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest.get("status") == "running":
                manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                path.write_text(json.dumps(manifest, indent=2)+"\n")
        raise


def _run_single_experiment(config: ExperimentConfig) -> dict[str, Path]:
    data_dir = Path(config.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new output directory; preserving {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    source_root = Path(__file__).resolve().parent
    source_names = ["run_main_experiment.py", "learned_baselines.py", "dgp1.py", "dgp2.py"]
    manifest = {"status": "running", "config": {**asdict(config),
                "epsilons": [epsilon_label(e) for e in config.epsilons]},
                "learned_baselines": BASELINE_SPEC,
                "source_sha256": {name: hashlib.sha256((source_root/name).read_bytes()).hexdigest()
                                  for name in source_names},
                "python": platform.python_version(), "completed_repetitions": 0,
                "split_rule": "seed + 1009 * repetition; permutation; test then nuisance then regression",
                "inference": "Pointwise paired t intervals over repetitions; no multiplicity correction"}
    import scipy
    import sklearn
    manifest["versions"] = {"numpy": np.__version__, "pandas": pd.__version__,
                            "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    for name in source_names:
        (output_dir/name).write_bytes((source_root/name).read_bytes())
    (output_dir/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

    # Discover dataset files based on the selected dataset
    dataset_files: list[Path] = []
    if config.dataset in ("S1", "both"):
        s1_dir = data_dir / "S1"
        if s1_dir.exists():
            dataset_files.extend(sorted(s1_dir.glob("synthetic_main_dgp_*.csv")))
    if config.dataset in ("S2", "both"):
        s2_dir = data_dir / "S2"
        if s2_dir.exists():
            dataset_files.extend(sorted(s2_dir.glob("synthetic_nonlinear_partial_support_dgp_*.csv")))
    if not dataset_files:
        raise FileNotFoundError(f"No datasets found for dataset={config.dataset!r} in: {data_dir}")

    print(f"Found {len(dataset_files)} dataset(s) in: {data_dir.resolve()}")

    rows: list[dict[str, object]] = []
    dataset_usage: list[dict[str, object]] = []
    optimization_audit = []

    for repetition in range(config.repetitions):
        # Use different dataset for each repetition (cycle if more repetitions than datasets)
        dataset_index = repetition % len(dataset_files)
        data_path = dataset_files[dataset_index]

        print(f"\nRepetition {repetition + 1}/{config.repetitions}: Loading {data_path.name}")
        data = pd.read_csv(data_path)
        validate_dataset(data, config.x_columns)

        dataset_usage.append({
            "repetition": repetition,
            "dataset_file": data_path.name,
            "dataset_index": dataset_index,
            "num_rows": len(data),
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "split_seed": config.seed+1009*repetition,
        })

        rows.extend(run_one_repetition(data, config, repetition, optimization_audit))
        pd.DataFrame(rows).to_csv(output_dir/"main_results_by_repetition.csv", index=False)
        pd.DataFrame(optimization_audit).to_csv(output_dir/"optimization_audit.csv", index=False)
        pd.DataFrame(dataset_usage).to_csv(output_dir/"dataset_usage_report.csv", index=False)
        manifest.update(completed_repetitions=repetition+1, elapsed_seconds=time.monotonic()-started)
        (output_dir/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

    repetition_results = pd.DataFrame(rows)
    summary = summarize_results(repetition_results)

    output_paths: dict[str, Path] = {
        "summary": output_dir / "main_results.csv",
    }
    summary.to_csv(output_paths["summary"], index=False)
    save_comparison_tables(repetition_results, summary, output_dir, config.dataset)
    for name in ("paper_table.csv", "paper_table.tex", "paired_differences.csv", "optimization_audit.csv"):
        output_paths[name] = output_dir/name

    # Save dataset usage report
    usage_report_path = output_dir / "dataset_usage_report.csv"
    pd.DataFrame(dataset_usage).to_csv(usage_report_path, index=False)
    output_paths["dataset_usage"] = usage_report_path

    output_paths["repetition_results"] = output_dir/"main_results_by_repetition.csv"

    if config.make_plots:
        figure_paths = save_figures_svg(summary, config.epsilons, output_dir)
        for i, path in enumerate(figure_paths):
            output_paths[f"figure_{i}"] = path

    print("\nMain results:")
    display_columns = [
        "epsilon_label",
        "method_display",
        "welfare_mean",
        "regret_mean",
        "privacy_violation_max",
        "mechanism_accuracy_mean",
    ]
    print(summary[display_columns].to_string(index=False))

    print("\nDataset usage summary:")
    print(f"  Total repetitions: {config.repetitions}")
    print(f"  Datasets used: {len(set(u['dataset_file'] for u in dataset_usage))}")
    print(f"  Dataset files: {', '.join(set(u['dataset_file'] for u in dataset_usage))}")

    manifest.update(status="complete", elapsed_seconds=time.monotonic()-started)
    (output_dir/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("\nSaved result files (with code snapshots and manifest):")
    for path in output_paths.values():
        print(f"  {path.resolve()}")

    return output_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the lean main orthogonal action-private policy-learning "
            "experiment."
        )
    )
    parser.add_argument("--data-dir", default="dataset", help="Directory containing synthetic_main_dgp_*.csv files.")
    parser.add_argument(
        "--dataset",
        choices=["S1", "S2", "both"],
        default="S2",
        help="Which dataset to use: S1 (main DGP), S2 (nonlinear partial-support), or both.",
    )
    parser.add_argument("--output-dir", default="main_learned_baselines_results")
    parser.add_argument(
        "--x-columns",
        default="X1,X2",
        help="Comma-separated public pre-action covariate columns.",
    )
    parser.add_argument("--repetitions", type=int, default=100, help="Repetitions per setting (default: 100).")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--nuisance-fraction", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--clip-eta", type=float, default=0.05)
    parser.add_argument(
        "--epsilons",
        type=parse_epsilons,
        default=parse_epsilons("0,0.25,0.5,1,2,4,inf"),
    )
    parser.add_argument(
        "--coordinate-learner",
        choices=["local_linear", "random_forest"],
        default="local_linear",
    )
    parser.add_argument("--local-beta", type=float, default=2.0)
    parser.add_argument("--bandwidth-scale", type=float, default=1.0)
    parser.add_argument(
        "--singular-fallback",
        choices=["zero", "weighted_mean"],
        default="zero",
    )
    parser.add_argument("--nuisance-trees", type=int, default=300)
    parser.add_argument("--nuisance-min-samples-leaf", type=int, default=10)
    parser.add_argument("--nuisance-max-depth", type=int, default=None)
    parser.add_argument("--coordinate-trees", type=int, default=300)
    parser.add_argument("--coordinate-min-samples-leaf", type=int, default=10)
    parser.add_argument("--coordinate-max-depth", type=int, default=None)
    parser.add_argument(
        "--save-repetition-results",
        action="store_true",
        help=(
            "Compatibility flag: raw repetition results are now always saved for paired inference."
        ),
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    x_columns = tuple(
        column.strip()
        for column in args.x_columns.split(",")
        if column.strip()
    )

    if not x_columns:
        raise ValueError("At least one public X column must be supplied")
    if args.repetitions <= 0:
        raise ValueError("repetitions must be positive")
    if not 0.0 < args.test_fraction < 1.0:
        raise ValueError("test-fraction must lie in (0,1)")
    if not 0.0 < args.nuisance_fraction < 1.0:
        raise ValueError("nuisance-fraction must lie in (0,1)")
    if not 0.0 < args.clip_eta < 0.5:
        raise ValueError("clip-eta must lie in (0,0.5)")

    return ExperimentConfig(
        data_dir=args.data_dir,
        dataset=args.dataset,
        output_dir=args.output_dir,
        x_columns=x_columns,
        repetitions=args.repetitions,
        test_fraction=args.test_fraction,
        nuisance_fraction=args.nuisance_fraction,
        seed=args.seed,
        clip_eta=args.clip_eta,
        epsilons=tuple(args.epsilons),
        coordinate_learner=args.coordinate_learner,
        local_beta=args.local_beta,
        bandwidth_scale=args.bandwidth_scale,
        singular_fallback=args.singular_fallback,
        nuisance_trees=args.nuisance_trees,
        nuisance_min_samples_leaf=args.nuisance_min_samples_leaf,
        nuisance_max_depth=args.nuisance_max_depth,
        coordinate_trees=args.coordinate_trees,
        coordinate_min_samples_leaf=args.coordinate_min_samples_leaf,
        coordinate_max_depth=args.coordinate_max_depth,
        make_plots=not args.no_plots,
        save_repetition_results=args.save_repetition_results,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    run_experiment(config)


if __name__ == "__main__":
    main()
