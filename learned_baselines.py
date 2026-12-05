"""Full-channel PI comparator; no simulator truth is accepted by fitting APIs.

PI: outcome-regression plug-in with an independently fitted P(S=1|X).
See baseline_comparison.txt for its protocol and fitted-score dominance.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


BASELINE_SPEC = {
    "PI": "RF P(S=1|X) and separate T-learner outcome regressions on ALL non-test records; maximize all four channel scores",

}


def plugin_coordinates(outcome0, outcome1, x_nuisance, s_nuisance, x_test,
                       *, seed, trees=300, min_leaf=10, max_depth=None, n_jobs=1):
    """Fit prevalence on nuisance X/S; outcome models see exactly [X,S].

    No prevalence clipping or inverse sensitive-state probability weighting.
    Counterfactual outcome predictions in unsupported states are only weighted
    by *estimated* prevalence; no oracle support mask is supplied.
    """
    prevalence = RandomForestClassifier(
        n_estimators=trees, min_samples_leaf=min_leaf, max_depth=max_depth,
        max_features=1., n_jobs=n_jobs, random_state=seed+307,
    ).fit(x_nuisance, s_nuisance)
    classes = prevalence.classes_
    probabilities = prevalence.predict_proba(x_test)
    p = probabilities[:, np.flatnonzero(classes == 1)[0]] if 1 in classes else np.zeros(len(x_test))
    effects = []
    for state in (0, 1):
        xs = np.column_stack([x_test, np.full(len(x_test), state)])
        effects.append(outcome1.predict(xs)-outcome0.predict(xs))
    c0, c1 = (1-p)*effects[0], p*effects[1]
    return c0+c1, c1-c0


def fit_plugin_coordinates(x_train, sensitive, action, outcome, x_test,
                           *, seed, trees=300, min_leaf=10, max_depth=None, n_jobs=1):
    """PI uses all non-test observations, avoiding a sample-budget handicap.

    Unlike ADPL, this outcome-only method needs no honest second stage.
    It fits two response surfaces on [X,S], one per historical action, and
    estimates prevalence on X. It is not doubly robust.
    """
    xs = np.column_stack([x_train, sensitive])
    models = []
    for a in (0, 1):
        mask = action == a
        if not mask.any():
            raise ValueError("PI requires both historical action arms in the training data")
        model = RandomForestRegressor(
            n_estimators=trees, min_samples_leaf=min_leaf, max_depth=max_depth,
            max_features=1., n_jobs=n_jobs, random_state=seed+401+a,
        ).fit(xs[mask], outcome[mask])
        models.append(model)
    return plugin_coordinates(*models, x_train, sensitive, x_test, seed=seed,
                              trees=trees, min_leaf=min_leaf, max_depth=max_depth, n_jobs=n_jobs)


def fitted_score_audit(m, h, policies, *, adpl="ADPL", spr="SPR", vpr="VPR", lsb="LSB"):
    """ADPL dominates EVERY feasible comparator under ADPL's own fitted score.

    This includes PI and OSB, but implies no ranking of their true
    welfare, training empirical reward, or independently estimated objectives.
    """
    scores = {name: .5*(m-h)*p["q0"]+.5*(m+h)*p["q1"] for name, p in policies.items()}
    audit = {}
    for name, score in scores.items():
        gap = scores[adpl]-score
        if gap.min() < -1e-10:
            raise AssertionError(f"ADPL fitted-score dominance failed against {name}")
        audit[f"fitted_ADPL_minus_{name}_mean"] = float(gap.mean())
        audit[f"fitted_ADPL_minus_{name}_min"] = float(gap.min())
    gap = scores[spr]-scores[vpr]
    if gap.min() < -1e-10:
        raise AssertionError("SPR fitted-score dominance over VPR failed")
    audit["fitted_SPR_minus_VPR_min"] = float(gap.min())
    # A four-vertex optimum is exactly the better of LSB and SPR in value.
    if not np.allclose(scores[adpl], np.maximum(scores[lsb], scores[spr]), atol=1e-10, rtol=0):
        raise AssertionError("ADPL score != max(LSB score, SPR score)")
    return audit
