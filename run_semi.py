"""Single semi-synthetic Bank Marketing experiment aligned with the paper.

Run: python run_semi.py --repetitions 100
Checks: python run_semi.py --self-test
Dependencies: numpy pandas scipy scikit-learn matplotlib, and this repository's
dgp1.py and run_main_experiment.py.

Source and scope
----------------
Moro, Rita & Cortez (2014), UCI Bank Marketing, CC BY 4.0,
https://doi.org/10.24432/C5K306. The 45,211 real marketing records provide
public context and the RECORDED personal-loan indicator S. Historical A and
potential net-utility outcomes Y(0),Y(1) are simulated. The original response
y is not used. This is a controlled semi-synthetic transfer of the paper's
response model to a real joint context/state distribution. It does not
identify real marketing effects or measure actual monetary returns.

Why this revision
-----------------
The previous experiment used a different Bernoulli response model, random
forests for the second stage, and sparse high-dimensional empirical cells.
It was a different task from the paper's main experiment. The present version
aligns the structural response/logging model and both estimation stages with
the paper. This changes the benchmark, not just a coding error. Previous
results are preserved. No performance-based search over scenarios, effect
scales, seeds, public features or bandwidths is performed in this revision.
The specification is saved before any new simulated outcomes are drawn.

Real contexts, recorded S, and a known benchmark population
---------------------------------------------------------
A fixed stratified 20% calibration subset (seed 1729) is used ONLY to define
six age bands at calibration-age quantiles 1/6,...,5/6. X1 is their ordinal
code scaled to [-1,1]. X2 is calendar quarter of the recorded contact month,
scaled to [-1,1]. They represent public age group and campaign timing.
S=1 means loan=yes. Neither S nor context values are synthetically generated.
Coarsening is fixed before outcomes and avoids the sparse raw-feature cells.

The benchmark target is the uniform empirical distribution of the remaining
source records. Its exact p(S=1|X) is the recorded fraction in each of the
24 public-context cells. This finite-distribution definition is not a claim
that these are the true conditional probabilities in the customer population.
The source-pool S counts are used ONLY by the simulator and evaluator, never
as training features or nuisance truth. The actual dataset has both states
in every cell. Consequently this experiment does not test absent S support.
A generic zero-support rule is nevertheless implemented without p clipping.
The discrete covariates also do not instantiate the continuous-design
minimax asymptotic submodel.

Single fixed response model, inherited from dgp1.py
-------------------------------------------------
  M = .6*X1
  H = (.6/tanh(.5))*X2
  C0 = (M-H)/2, C1 = (M+H)/2
  tau0 = C0/(1-p), tau1 = C1/p on realized support
  mu0(X,S) = .5*sin(pi*X1)+.3*X2**2+.25*(2*S-1)+.2*S*X1
  mu1(X,S) = mu0(X,S)+tauS(X)
  Y(a) = mua(X,S) + independent N(0,.5**2) noise
  e(X,S) = .1+.8*expit(.7*X1-.6*X2+.8*(2*S-1)+.4*X1*X2)
  A | X,S ~ Bernoulli(e), Y = Y(A).
If p_s=0, its C_s and tau_s are zero and M,H are recomputed from supported
coefficients. Recorded S and conditional independence of the noise establish
ignorability and historical-action overlap for this synthetic response model.
The same coefficients and noise scale as the main synthetic study are fixed,
not calibrated to favor a method. These outcomes are net utility, not purchase
probabilities. The real imbalance in S changes the implied state effects.

Splits, estimation, and evaluation
---------------------------------
Each of 100 independent repetitions draws n=10,000 source records without
replacement from the fixed benchmark pool and splits them into 4,000 nuisance,
4,000 coordinate-regression and 2,000 test records. Calibration records are
excluded. All methods/budgets share the same records, splits and noisy outcomes.
No held-out outcomes select hyperparameters. The nuisance random forests have
300 trees, min leaf 10, all features, unlimited depth. Clip estimated e to
[.05,.95]. Regress the AIPW score and (2*S-1) times that score on X to learn
M,H using the SAME LocalLinearRegressor as run_main_experiment.py. It uses
regression-split min/range normalization, beta=2, h=(log N/N)^(1/6), a radial
Epanechnikov kernel and condition limit 1e12. Bandwidth scale is 1. Unique
public-context predictions are cached without changing the estimates. Any
rank-deficient neighborhood aborts the run with an explicit diagnostic.

The semi-synthetic experiment compares six methods:
Oracle, OSB, LSB, VPR, SPR, ADPL, at epsilon=.5,1,2,4,infinity.
Only Oracle and OSB receive true coordinates. The four learned methods share
the same estimated coordinates. Canonical ties follow N,T,R+,R-.

  V_test(q) = mean_test[(1-p)*mu0(X,0)+p*mu0(X,1)+C0*q0+C1*q1]
  Regret(q) = V_test(Oracle_epsilon)-V_test(q).
Evaluation integrates sensitive states under the fixed benchmark law, outcome
noise and deployment randomness at held-out X. Regret is relative to the
private oracle at the SAME epsilon. ADPL's fitted objective is always >=
SPR's, but true finite-sample welfare need not be. Diagnostics separate fitted
optimization, actual welfare differences, true-coordinate SPR regret, and
the bound Regret(ADPL) <= 2*MAE(M)+tanh(epsilon/2)*MAE(H). All action-LDP
inequalities are checked. Optional --attack-audit trains/evaluates separate
X-only and (X,D) attackers on disjoint test halves, with no policy feedback.

Reproducibility and reporting
----------------------------
Save the specification/code hashes before running, all source-row assignments,
all repetitions, coordinate diagnostics and paired 95% t intervals for ADPL
minus each baseline. The table uses mean +/- sample SD over repetitions,
never SE. Intervals concern Monte Carlo variation conditional on the fixed
source and preprocessing, not independent real cohorts. They are pointwise.
Existing output directories are never overwritten. No losing repetitions
are dropped. The same run creates paper_table.tex and paper_table.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from dgp1 import H_SCALE
from run_main_experiment import LocalLinearRegressor


ROOT = Path(__file__).resolve().parent
SOURCE_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
SOURCE_DOI = "https://doi.org/10.24432/C5K306"
PUBLIC = ["X1", "X2"]
MONTHS = {m: i+1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
METHODS = ["Oracle", "OSB", "LSB", "VPR", "SPR", "ADPL"]
SCORED_METRICS = [
    "welfare", "regret",
    "treatment_probability", "state_dependent_fraction", "privacy_violation",
    "auc_x", "auc_xd", "delta_auc", "logloss_x", "logloss_xd", "logloss_gain",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floats(value: str) -> tuple[float, ...]:
    try:
        result = tuple(dict.fromkeys(float(v.strip()) for v in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers") from exc
    if not result or any(math.isnan(v) or v < 0 for v in result):
        raise argparse.ArgumentTypeError("Values must be nonnegative")
    return result


def load_source(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read only the named CSV member, never extract arbitrary archive paths."""
    if not path.exists():
        print(f"Downloading official UCI data: {SOURCE_URL}", flush=True)
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "ADPL-research/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                archive_bytes = response.read(10_000_001)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download UCI data. Obtain bank-full.csv from {SOURCE_PAGE} "
                "and pass --data-csv PATH. No synthetic data are substituted."
            ) from exc
        if len(archive_bytes) > 10_000_000:
            raise ValueError("Unexpectedly large UCI archive")
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
                csv_bytes = inner.read("bank-full.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(csv_bytes)
    frame = pd.read_csv(path, sep=";")
    required = {"age", "month", "loan"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Expected bank-full.csv columns, missing {sorted(required-set(frame.columns))}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Missing source values require an explicitly documented preprocessing rule")
    if not set(frame.loan.unique()) <= {"yes", "no"}:
        raise ValueError("Expected recorded loan labels to be yes/no")
    if not set(frame.month.unique()) <= set(MONTHS):
        raise ValueError("Unknown calendar month")
    if not np.isfinite(frame.age.to_numpy(float)).all():
        raise ValueError("Non-finite ages")
    frame.insert(0, "source_row_id", np.arange(len(frame), dtype=int))
    frame["S"] = frame.loan.eq("yes").astype(int)
    if frame.S.nunique() != 2:
        raise ValueError("Both sensitive states must occur in the source data")
    return frame, {
        "source_page": SOURCE_PAGE, "download_url": SOURCE_URL, "doi": SOURCE_DOI,
        "attribution": "Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI.",
        "license": "CC BY 4.0", "csv_path": str(path.resolve()), "sha256": sha256(path),
        "source_rows": len(frame), "sensitive_variable": "Recorded personal-loan indicator (loan=yes)",
        "sensitive_prevalence": float(frame.S.mean()), "public_features": PUBLIC,
        "synthetic_variables": ["historical action A", "potential outcomes Y(0), Y(1)"],
    }


def encoder(numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", "passthrough", numeric),
    ], remainder="drop")


def forest(args: argparse.Namespace, seed: int, classification: bool = False):
    cls = RandomForestClassifier if classification else RandomForestRegressor
    return cls(n_estimators=args.trees, min_samples_leaf=args.min_leaf,
               max_depth=None, max_features=1.0, bootstrap=True,
               random_state=seed, n_jobs=args.n_jobs)


def predict_one(model, x) -> np.ndarray:
    probability = model.predict_proba(x)
    classes = np.asarray(model.classes_)
    return probability[:, np.flatnonzero(classes == 1)[0]] if 1 in classes else np.zeros(len(x))


def prepare_benchmark(frame: pd.DataFrame, args: argparse.Namespace, output: Path):
    indices = np.arange(len(frame))
    calibration_idx, pool_idx = train_test_split(
        indices, train_size=args.calibration_fraction, random_state=args.calibration_seed,
        stratify=frame.S,
    )
    calibration = frame.iloc[calibration_idx].copy()
    pool = frame.iloc[pool_idx][["source_row_id", "age", "month", "S"]].reset_index(drop=True)
    # Six fixed quantile bands, fitted only to calibration ages, not outcomes.
    cutpoints = np.unique(np.quantile(calibration.age, np.arange(1, 6)/6))
    if len(cutpoints) != 5:
        raise ValueError("Source ages do not support six distinct prespecified bands")
    pool["X1"] = 2*np.searchsorted(cutpoints, pool.age, side="right")/5-1
    pool["X2"] = 2*((pool.month.map(MONTHS)-1)//3)/3-1
    pd.DataFrame({"source_row_id": calibration.source_row_id}).to_csv(
        output / "calibration_membership.csv", index=False)
    # These frozen simulator quantities are never passed as policy features.
    pool["p_s1"] = pool.groupby(PUBLIC, observed=True)["S"].transform("mean")
    cells = pool.groupby(PUBLIC, observed=True).agg(
        source_records=("S", "size"), p_s1=("S", "mean")).reset_index()
    cells.to_csv(output/"benchmark_population.csv", index=False)
    pool.to_csv(output/"benchmark_records.csv", index=False)
    return pool, {
        "calibration_rows": len(calibration), "benchmark_pool_rows": len(pool),
        "fraction": args.calibration_fraction, "seed": args.calibration_seed,
        "age_cutpoints": cutpoints.tolist(),
        "X1": "Six calibration-quantile age bands coded -1,-.6,-.2,.2,.6,1",
        "X2": "Calendar quarter coded -1,-1/3,1/3,1",
        "real_y_use": "Not used. The source has no identified untreated potential outcome.",
        "oracle_target": "Uniform empirical distribution of the non-calibration source rows",
        "public_context_cells": len(cells),
        "empirical_single_state_fraction": float(pool.p_s1.isin([0., 1.]).mean()),
        "cell_records_min": int(cells.source_records.min()),
        "cell_records_median": float(cells.source_records.median()),
        "p_s1_range": [float(cells.p_s1.min()), float(cells.p_s1.max())],
    }


def simulator(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Transfer dgp1.py's response/logging model to the real joint X,S law."""
    x1, x2 = frame[PUBLIC].to_numpy(float).T
    s = frame.S.to_numpy(int)
    p = frame.p_s1.to_numpy(float)
    m, h = .6*x1, H_SCALE*x2
    # Off-support coefficients must be zero. Do not clip p or invent states.
    c0, c1 = np.where(p < 1, (m-h)/2, 0.), np.where(p > 0, (m+h)/2, 0.)
    tau0 = np.divide(c0, 1-p, out=np.zeros_like(c0), where=p < 1)
    tau1 = np.divide(c1, p, out=np.zeros_like(c1), where=p > 0)
    baseline = .5*np.sin(np.pi*x1)+.3*x2**2
    mu0_s0 = baseline-.25
    mu0_s1 = baseline+.25+.2*x1
    mu0 = np.where(s == 1, mu0_s1, mu0_s0)
    mu1 = mu0+np.where(s == 1, tau1, tau0)
    # Evaluation integrates S. Observed-state mu0 is for the AIPW model only.
    baseline_mean = (1-p)*mu0_s0+p*mu0_s1
    e = .10+.80*expit(.7*x1-.6*x2+.8*(2*s-1)+.4*x1*x2)
    return {"mu0": mu0, "mu1": mu1, "mu0_s0": mu0_s0, "mu0_s1": mu0_s1,
            "baseline_mean": baseline_mean, "propensity": e, "tau0": tau0, "tau1": tau1,
            "C0": c0, "C1": c1, "M": c0+c1, "H": c1-c0, "p_s1": p}


def aipw(action, outcome, mu0, mu1, propensity):
    return (mu1-mu0 + action*(outcome-mu1)/propensity
            - (1-action)*(outcome-mu0)/(1-propensity))


def channel_scores(m, h, q0, q1):
    return .5*(m-h)*q0 + .5*(m+h)*q1


def policies(m: np.ndarray, h: np.ndarray, epsilon: float) -> dict:
    lam = 1. if math.isinf(epsilon) else math.tanh(epsilon/2)
    low, high = .5*(1-lam), .5*(1+lam)
    scores = np.column_stack([np.zeros_like(m), m, .5*(m+lam*h), .5*(m-lam*h)])
    choice = np.argmax(scores, axis=1)  # N < T < R+ < R- ties.
    q0 = np.array([0., 1., low, high])[choice]
    q1 = np.array([0., 1., high, low])[choice]
    r0, r1 = (m-h > 0).astype(float), (m+h > 0).astype(float)
    same = r0 == r1
    blind = (m > 0).astype(float)
    return {
        "ADPL": (q0, q1), "LSB": (blind, blind),
        "VPR": (low+lam*r0, low+lam*r1),
        "SPR": (np.where(same, r0, low+lam*r0), np.where(same, r1, low+lam*r1)),
    }


def paper_policies(m, h, truth, epsilon):
    fitted = policies(m, h, epsilon)
    population = policies(truth["M"], truth["H"], epsilon)
    return {"Oracle": population["ADPL"], "OSB": population["LSB"],
            "LSB": fitted["LSB"], "VPR": fitted["VPR"],
            "SPR": fitted["SPR"], "ADPL": fitted["ADPL"]}


def privacy_violation(q0, q1, epsilon: float) -> float:
    """Stable scaled form of all four inequalities, also for very large eps."""
    q0, q1 = np.asarray(q0), np.asarray(q1)
    if not np.isfinite(q0).all() or not np.isfinite(q1).all():
        raise ValueError("Nonfinite channel probability")
    if min(q0.min(), q1.min()) < 0 or max(q0.max(), q1.max()) > 1:
        raise ValueError("Channel probability outside [0,1]")
    if math.isinf(epsilon):
        return 0.
    multiplier = math.exp(-epsilon)
    return float(max(0., np.max(np.concatenate([
        multiplier*q0-q1, multiplier*q1-q0,
        multiplier*(1-q0)-(1-q1), multiplier*(1-q1)-(1-q0)]))))


def evaluate(truth, q0, q1, oracle_welfare):
    value = truth["baseline_mean"]+truth["C0"]*q0+truth["C1"]*q1
    return {
        "welfare": float(value.mean()), "regret": float(oracle_welfare-value.mean()),
        "treatment_probability": float(np.mean((1-truth["p_s1"])*q0+truth["p_s1"]*q1)),
        "state_dependent_fraction": float(np.mean(np.abs(q0-q1) > 1e-12)),
    }


def fit_coordinates(frame, action, outcome, idx, args, seed, propensity_fit):
    nuis, reg, test = (idx[k] for k in ("nuisance", "regression", "test"))
    nuisance_x = frame.iloc[nuis][PUBLIC+["S"]]
    regress_x = frame.iloc[reg][PUBLIC+["S"]]
    n_encoder, propensity = propensity_fit
    x_n, x_r = n_encoder.transform(nuisance_x), n_encoder.transform(regress_x)
    e_raw = predict_one(propensity, x_r)
    e_hat = np.clip(e_raw, args.clip_eta, 1-args.clip_eta)
    predictions = []
    for a in (0, 1):
        mask = action[nuis] == a
        if mask.sum() < 10:
            raise ValueError("Too few observations in a nuisance action arm. Increase --n.")
        model = forest(args, seed+100+a).fit(x_n[mask], outcome[nuis][mask])
        predictions.append(model.predict(x_r))
    phi = aipw(action[reg], outcome[reg], predictions[0], predictions[1], e_hat)
    x_reg = frame.iloc[reg][PUBLIC].to_numpy(float)
    x_test = frame.iloc[test][PUBLIC].to_numpy(float)
    # Repeated queries have identical answers, so evaluate each context once.
    unique_test, inverse = np.unique(x_test, axis=0, return_inverse=True)
    m_model = LocalLinearRegressor().fit(x_reg, phi)
    h_model = LocalLinearRegressor().fit(x_reg, (2*frame.S.to_numpy()[reg]-1)*phi)
    m = m_model.predict(unique_test)[inverse]
    h = h_model.predict(unique_test)[inverse]
    # Count fallback mass on the actual test sample, not just unique queries.
    fallback = []
    for query in unique_test:
        count = m_model.fallback_count_
        m_model.predict(query)
        fallback.append(m_model.fallback_count_ > count)
    fallback_fraction = float(np.asarray(fallback)[inverse].mean())
    return m, h, {"propensity_clip_fraction": float(np.mean(e_raw != e_hat)),
                  "estimated_propensity_min": float(e_hat.min()),
                  "estimated_propensity_max": float(e_hat.max()),
                  "pseudo_outcome_sd": float(phi.std(ddof=1)),
                  "local_linear_bandwidth": m_model.bandwidth_,
                  "local_linear_fallback_fraction": fallback_fraction}


def make_attack_model(seed):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.,
                                         early_stopping=False, random_state=seed)


def setup_attack(test, seed):
    s = test.S.to_numpy(int)
    if min(np.bincount(s, minlength=2)) < 4:
        raise ValueError("Too few test clients in a sensitive state for --attack-audit")
    train, hold = train_test_split(np.arange(len(test)), test_size=.5, random_state=seed, stratify=s)
    enc = encoder(PUBLIC)
    x_train = enc.fit_transform(test.iloc[train][PUBLIC])
    x_hold = enc.transform(test.iloc[hold][PUBLIC])
    p = predict_one(make_attack_model(seed).fit(x_train, s[train]), x_hold)
    return {"train": train, "hold": hold, "x_train": x_train, "x_hold": x_hold,
            "s": s, "uniform": np.random.default_rng(seed+1).random(len(test)),
            "auc_x": float(roc_auc_score(s[hold], p)),
            "logloss_x": float(log_loss(s[hold], p, labels=[0, 1]))}


def attack_metrics(audit, q0, q1, seed):
    d = (audit["uniform"] < np.where(audit["s"] == 1, q1, q0)).astype(int)
    train, hold = audit["train"], audit["hold"]
    model = make_attack_model(seed).fit(
        np.column_stack([audit["x_train"], d[train]]), audit["s"][train])
    p = predict_one(model, np.column_stack([audit["x_hold"], d[hold]]))
    auc = float(roc_auc_score(audit["s"][hold], p))
    loss = float(log_loss(audit["s"][hold], p, labels=[0, 1]))
    return {"auc_x": audit["auc_x"], "auc_xd": auc, "delta_auc": auc-audit["auc_x"],
            "logloss_x": audit["logloss_x"], "logloss_xd": loss,
            "logloss_gain": audit["logloss_x"]-loss}


def interval(values) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(x.mean()) if n else float("nan")
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    se = sd/math.sqrt(n) if n else float("nan")
    half = float(student_t.ppf(.975, n-1)*se) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "se": se,
            "ci95_low": mean-half, "ci95_high": mean+half}


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, paired = [], []
    for (epsilon, method), group in results.groupby(["epsilon", "method"], sort=False):
        row = {"epsilon": epsilon, "method": method,
               "repetitions": group.repetition.nunique()}
        for metric in SCORED_METRICS:
            row.update({f"{metric}_{key}": value for key, value in interval(group[metric]).items()})
        summary.append(row)
    pair_metrics = ["welfare", "regret", "delta_auc", "logloss_gain"]
    for epsilon, group in results.groupby("epsilon", sort=False):
        proposed = group[group.method == "ADPL"].set_index("repetition")
        for method in [m for m in METHODS if m != "ADPL"]:
            baseline = group[group.method == method].set_index("repetition")
            if not proposed.index.equals(baseline.index):
                raise ValueError("Paired methods do not have identical repetition IDs")
            for metric in pair_metrics:
                if not proposed[metric].notna().any():
                    continue
                paired.append({"epsilon": epsilon, "comparison": f"ADPL - {method}",
                               "metric": metric, **interval(proposed[metric]-baseline[metric])})
    return pd.DataFrame(summary), pd.DataFrame(paired)


def save_plots(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    finite = sorted(e for e in summary.epsilon.unique() if np.isfinite(e))
    levels = finite+([math.inf] if np.isinf(summary.epsilon).any() else [])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for method in METHODS:
        data = summary[summary.method == method].set_index("epsilon").loc[levels]
        for ax, metric in zip(axes, ["welfare", "regret"]):
            y = data[f"{metric}_mean"].to_numpy()
            half = data[f"{metric}_ci95_high"].to_numpy()-y
            ax.errorbar(np.arange(len(levels)), y, yerr=half, marker="o", markersize=3,
                        capsize=2, label=method)
    for ax in axes:
        ax.set_xticks(np.arange(len(levels)), ["∞" if math.isinf(e) else f"{e:g}" for e in levels])
        ax.set_xlabel("Privacy budget ε")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Welfare")
    axes[1].set_ylabel("Regret")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Bank Marketing")
    fig.tight_layout()
    fig.savefig(output/"welfare_regret.svg", bbox_inches="tight")
    plt.close(fig)


def save_paper_table(summary, output):
    """Write the paper's six-method, welfare/regret layout with actual run counts."""
    levels = list(dict.fromkeys(summary.epsilon))
    counts = summary.repetitions.unique()
    if len(counts) != 1:
        raise ValueError("Table requires equally many repetitions in every cell")
    repetitions = int(counts[0])
    table = summary.set_index(["method", "epsilon"])
    header = ["Method"]
    for epsilon in levels:
        label = "infinity" if math.isinf(epsilon) else f"{epsilon:g}"
        header.extend([f"epsilon={label} Welfare", f"epsilon={label} Regret"])
    csv_rows, latex_rows = [], []
    for method in METHODS:
        csv_row, tex_row = [method], [method]
        for epsilon in levels:
            record = table.loc[(method, epsilon)]
            for metric in ("welfare", "regret"):
                if method == "Oracle" and metric == "regret":
                    csv_row.append("-")
                    tex_row.append("--")
                    continue
                decimals = 3 if metric == "welfare" else 4
                mean = f"{record[f'{metric}_mean']:.3f}"
                sd = f"{record[f'{metric}_sd']:.{decimals}f}"
                csv_row.append(f"{mean} ± {sd}")
                tex_row.append(f"${mean}\\pm{sd}$")
        csv_rows.append(csv_row)
        latex_rows.append(" & ".join(tex_row)+r" \\")
    pd.DataFrame(csv_rows, columns=header).to_csv(output/"paper_table.csv", index=False)
    groups = [r"\multicolumn{2}{c}{$\epsilon="+
              (r"\infty" if math.isinf(e) else f"{e:g}")+r"$}" for e in levels]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Semi-synthetic results on Bank Marketing. Entries are mean $\pm$ SD over "
             +str(repetitions)+r" independent repetitions. Regret is relative to the private Oracle at the same $\epsilon$. "
             r"Contexts and loan status are real, while actions and net-utility outcomes are simulated.}",
             r"\label{tab:semi-bank}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l"+"rr"*len(levels)+"}", r"\toprule",
             "Method & "+" & ".join(groups)+r" \\",
             " & "+" & ".join([r"Welfare $\uparrow$ & Regret $\downarrow$"]*len(levels))+r" \\",
             r"\midrule", *latex_rows, r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (output/"paper_table.tex").write_text("\n".join(lines)+"\n")


def write_manifest(output, manifest):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, Path):
            return str(x.resolve())
        if isinstance(x, float) and not math.isfinite(x):
            return "inf" if math.isinf(x) else None
        return x
    temp = output/"manifest.json.tmp"
    temp.write_text(json.dumps(clean(manifest), indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(output/"manifest.json")


def run(args):
    started = time.monotonic()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "config": vars(args), "script_sha256": sha256(Path(__file__)), "design": __doc__,
                "dependencies_sha256": {name: sha256(ROOT/name) for name in
                                        ["dgp1.py", "run_main_experiment.py"]},
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
                "ci_scope": "Pointwise Monte Carlo intervals conditional on source data and calibration",
                "completed_repetitions": 0}
    (output/"run_semi_snapshot.py").write_bytes(Path(__file__).read_bytes())
    write_manifest(output, manifest)
    try:
        source, manifest["source"] = load_source(args.data_csv)
        pool, manifest["calibration"] = prepare_benchmark(source, args, output)
        if args.n > len(pool):
            raise ValueError(f"--n={args.n} exceeds non-calibration pool of {len(pool)} real records")
        # Save the full specification before drawing any experiment outcomes.
        (output/"protocol.txt").write_text(__doc__+"\n", encoding="utf-8")
        manifest["protocol_frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(output, manifest)
        records, diagnostics, optimization_audit = [], [], []
        for rep in range(args.repetitions):
            seed = args.seed+1009*rep
            rng = np.random.default_rng(seed)
            frame = pool.iloc[rng.choice(len(pool), args.n, replace=False)].reset_index(drop=True)
            permutation = rng.permutation(args.n)
            n_test = round(.2*args.n)
            n_nuis = (args.n-n_test)//2
            idx = {"test": permutation[:n_test], "nuisance": permutation[n_test:n_test+n_nuis],
                   "regression": permutation[n_test+n_nuis:]}
            labels = np.empty(args.n, dtype=object)
            for split, positions in idx.items():
                labels[positions] = split
            split_frame = pd.DataFrame({"repetition": rep, "seed": seed,
                                        "source_row_id": frame.source_row_id, "split": labels})
            split_frame.to_csv(output/"split_membership.csv", index=False, mode="w" if rep == 0 else "a", header=rep == 0)
            # Same draws and splits for all methods and privacy budgets.
            u_a = rng.random(args.n)
            truth = simulator(frame)
            action = (u_a < truth["propensity"]).astype(int)
            nuisance = frame.iloc[idx["nuisance"]]
            n_enc = encoder(PUBLIC+["S"])
            x_n = n_enc.fit_transform(nuisance[PUBLIC+["S"]])
            propensity = forest(args, seed, classification=True).fit(x_n, action[idx["nuisance"]])
            test = frame.iloc[idx["test"]].reset_index(drop=True)
            audit = setup_attack(test, seed+991) if args.attack_audit else None
            new_rows = []
            y0 = truth["mu0"]+rng.normal(0., args.sigma, args.n)
            y1 = truth["mu1"]+rng.normal(0., args.sigma, args.n)
            outcome = np.where(action == 1, y1, y0)
            m, h, diagnostic = fit_coordinates(frame, action, outcome, idx, args, seed, (n_enc, propensity))
            if diagnostic["local_linear_fallback_fraction"] > 0:
                raise ValueError("Local-linear neighborhoods are rank deficient at some test contexts. "
                                 "This run cannot support the intended comparison. Inspect bandwidth "
                                 "and public-covariate geometry rather than reporting fallback policies.")
            test_truth = {k: v[idx["test"]] for k, v in truth.items()}
            mae_m = float(np.mean(np.abs(m-test_truth["M"])))
            mae_h = float(np.mean(np.abs(h-test_truth["H"])))
            diagnostics.append({"repetition": rep,
                                "n_nuisance": len(idx["nuisance"]), "n_regression": len(idx["regression"]),
                                "n_test": len(idx["test"]), "sensitive_prevalence_test": float(test.S.mean()),
                                "action_prevalence": float(action.mean()),
                                "true_propensity_min": float(truth["propensity"].min()),
                                "true_propensity_max": float(truth["propensity"].max()),
                                "M_mae": mae_m, "H_mae": mae_h,
                                "M_rmse": float(np.sqrt(np.mean((m-test_truth["M"])**2))),
                                "H_rmse": float(np.sqrt(np.mean((h-test_truth["H"])**2))), **diagnostic})
            for epsilon in args.epsilons:
                candidates = paper_policies(m, h, test_truth, epsilon)
                oracle0, oracle1 = candidates["Oracle"]
                oracle_welfare = evaluate(test_truth, oracle0, oracle1, 0.)["welfare"]
                fitted_adpl = channel_scores(m, h, *candidates["ADPL"])
                fitted_spr = channel_scores(m, h, *candidates["SPR"])
                if np.min(fitted_adpl-fitted_spr) < -1e-10:
                    raise AssertionError("ADPL failed to maximize its fitted four-channel objective")
                lam = 1. if math.isinf(epsilon) else math.tanh(epsilon/2)
                adpl_eval = evaluate(test_truth, *candidates["ADPL"], oracle_welfare)
                spr_eval = evaluate(test_truth, *candidates["SPR"], oracle_welfare)
                regret_bound = 2*mae_m+lam*mae_h
                if adpl_eval["regret"] > regret_bound+1e-10:
                    raise AssertionError("ADPL exceeded the pointwise coordinate-error regret bound")
                true_spr = policies(test_truth["M"], test_truth["H"], epsilon)["SPR"]
                true_spr_regret = evaluate(test_truth, *true_spr, oracle_welfare)["regret"]
                if true_spr_regret < -1e-10:
                    raise AssertionError("True-coordinate SPR exceeded the private oracle")
                optimization_audit.append({"repetition": rep, "epsilon": epsilon,
                    "fitted_ADPL_minus_SPR_mean": float(np.mean(fitted_adpl-fitted_spr)),
                    "fitted_ADPL_minus_SPR_min": float(np.min(fitted_adpl-fitted_spr)),
                    "true_welfare_ADPL_minus_SPR": adpl_eval["welfare"]-spr_eval["welfare"],
                    "true_coordinate_SPR_regret": true_spr_regret,
                    "ADPL_regret": adpl_eval["regret"], "coordinate_error_bound": regret_bound})
                for method, (q0, q1) in candidates.items():
                    violation = privacy_violation(q0, q1, epsilon)
                    if violation > 1e-10:
                        raise AssertionError(f"{method} violates action-LDP at epsilon={epsilon}")
                    row = {"repetition": rep, "seed": seed, "epsilon": epsilon,
                           "method": method, "privacy_violation": violation,
                           **evaluate(test_truth, q0, q1, oracle_welfare),
                           **{k: np.nan for k in SCORED_METRICS if k.startswith(("auc_", "logloss_", "delta_auc"))}}
                    if row["regret"] < -1e-10:
                        raise AssertionError("A feasible policy exceeded the same-budget private oracle")
                    if audit is not None:
                        row.update(attack_metrics(audit, q0, q1, seed+992))
                    new_rows.append(row)
            records.extend(new_rows)
            pd.DataFrame(new_rows).to_csv(output/"results_by_repetition.csv", index=False,
                                          mode="w" if rep == 0 else "a", header=rep == 0)
            pd.DataFrame(diagnostics).to_csv(output/"diagnostics.csv", index=False)
            pd.DataFrame(optimization_audit).to_csv(output/"optimization_audit.csv", index=False)
            summary, paired = summarize(pd.DataFrame(records))
            summary.to_csv(output/"results_summary.csv", index=False)
            paired.to_csv(output/"paired_differences.csv", index=False)
            manifest.update(completed_repetitions=rep+1, elapsed_seconds=time.monotonic()-started)
            write_manifest(output, manifest)
            print(f"Repetition {rep+1}/{args.repetitions} complete ({time.monotonic()-started:.1f}s)", flush=True)
        if not args.no_plots:
            save_plots(summary, output)
        save_paper_table(summary, output)
        manifest.update(status="complete", elapsed_seconds=time.monotonic()-started)
        write_manifest(output, manifest)
        display = paired[(paired.metric == "welfare") & paired.comparison.isin(["ADPL - LSB", "ADPL - SPR"])]
        print(display[["epsilon", "comparison", "mean", "ci95_low", "ci95_high"]].to_string(index=False))
        print(f"Saved results: {output}")
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.monotonic()-started)
        write_manifest(output, manifest)
        raise


def self_test():
    """Check scientific invariants against independent LP and algebraic oracles."""
    from scipy.optimize import linprog
    rng = np.random.default_rng(2026)
    m, h = rng.normal(size=(2, 30))
    for epsilon in (0., .5, 1., 4., math.inf):
        ps = policies(m, h, epsilon)
        for q0, q1 in ps.values():
            assert privacy_violation(q0, q1, epsilon) <= 1e-12
        q0, q1 = ps["ADPL"]
        if math.isfinite(epsilon):
            e = math.exp(epsilon)
            matrix = [[1, -e], [-e, 1], [-1, e], [e, -1]]
            bound = [0, 0, e-1, e-1]
            for i in range(len(m)):
                c = np.array([.5*(m[i]-h[i]), .5*(m[i]+h[i])])
                answer = linprog(-c, A_ub=matrix, b_ub=bound, bounds=[(0, 1), (0, 1)], method="highs")
                assert answer.success
                assert np.isclose(-answer.fun, c @ [q0[i], q1[i]])
        assert np.all(channel_scores(m, h, *ps["ADPL"]) >= channel_scores(m, h, *ps["SPR"])-1e-12)
    zero = policies(m, h, 0.)["ADPL"]
    assert np.array_equal(zero[0], zero[1])
    infinite = policies(m, h, math.inf)
    assert np.allclose(channel_scores(m, h, *infinite["ADPL"]), channel_scores(m, h, *infinite["SPR"]))
    # Expected AIPW remains tau if either nuisances mu or propensity are true.
    mu0, mu1, e = .2, .6, .3
    for fit0, fit1, fit_e in ((mu0, mu1, .8), (.05, .95, e)):
        target = sum((e if a else 1-e)*aipw(a, mu1 if a else mu0, fit0, fit1, fit_e) for a in (0, 1))
        assert np.isclose(target, mu1-mu0)
    # Paired inference must retain covariance, even when marginals are noisy.
    rows = []
    for r in range(5):
        for method in METHODS:
            w = 100*r+(1. if method == "ADPL" else 0.)
            rows.append({"repetition": r, "epsilon": 1., "method": method,
                         **{k: (w if k == "welfare" else 0.) for k in SCORED_METRICS}})
    _, paired = summarize(pd.DataFrame(rows))
    pair = paired[(paired.comparison == "ADPL - SPR") & (paired.metric == "welfare")].iloc[0]
    assert pair["mean"] == pair.ci95_low == pair.ci95_high == 1.
    frame = pd.DataFrame({"X1": [-1., 0., 1.], "X2": [1., 0., -1.],
                          "S": [0, 1, 1], "p_s1": [0., .4, 1.]})
    truth = simulator(frame)
    assert np.allclose((1-truth["p_s1"])*truth["tau0"], truth["C0"])
    assert np.allclose(truth["p_s1"]*truth["tau1"], truth["C1"])
    assert np.all((truth["propensity"] >= .1) & (truth["propensity"] <= .9))
    q0, q1 = np.array([.1, .3, .6]), np.array([.5, .8, .2])
    p=truth["p_s1"]
    by_enumeration = np.mean((1-p)*(truth["mu0_s0"]+q0*truth["tau0"])
                             +p*(truth["mu0_s1"]+q1*truth["tau1"]))
    assert np.isclose(evaluate(truth, q0, q1, 0.)["welfare"], by_enumeration)
    for epsilon in (0., .5, 1., 4., math.inf):
        collection=paper_policies(np.array([.1,-.1,.2]),np.array([1.,.1,-.2]),truth,epsilon)
        assert list(collection)==METHODS
        value=evaluate(truth,*collection["Oracle"],0.)["welfare"]
        for method, (q0,q1) in collection.items():
            assert evaluate(truth,q0,q1,value)["regret"] >= -1e-12
        assert evaluate(truth,*collection["Oracle"],value)["regret"] == 0.
        if epsilon==0.:
            assert np.array_equal(collection["Oracle"][0],collection["OSB"][0])
    # The empirical support used by the default run admits local-linear fits.
    grid = np.array([(x, y) for x in np.linspace(-1, 1, 6) for y in np.linspace(-1, 1, 4)])
    xr = np.repeat(grid, 167, axis=0)
    local = LocalLinearRegressor().fit(xr, .6*xr[:, 0]+H_SCALE*xr[:, 1])
    assert np.allclose(local.predict(grid), .6*grid[:, 0]+H_SCALE*grid[:, 1])
    assert local.fallback_count_ == 0
    # Verify the transfer uses exactly the paper's structural response functions.
    from dgp1 import generate_main_dgp
    original = generate_main_dgp(100, seed=123)
    transferred = simulator(original)
    for key in ("M", "H", "tau0", "tau1", "mu0", "mu1"):
        assert np.allclose(transferred[key], original[key])
    assert np.allclose(transferred["propensity"], original.e0)
    print("Self-test passed: LP, LDP, DR, paired CI, support weighting, local-linear reproduction, original DGP equivalence.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-csv", type=Path, default=ROOT/"dataset/semi_bank/bank-full.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"semi_bank_aligned_results")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--n", type=int, default=10000, help="Real benchmark records per repetition, without replacement")
    parser.add_argument("--epsilons", type=floats, default=floats("0.5,1,2,4,inf"))
    parser.add_argument("--sigma", type=float, default=.5, help="Potential-outcome noise SD, matching dgp1.py")
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--calibration-seed", type=int, default=1729)
    parser.add_argument("--calibration-fraction", type=float, default=.20)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--min-leaf", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--clip-eta", type=float, default=.05)
    parser.add_argument("--attack-audit", action="store_true", help="Optional independently fitted sensitive-state attackers")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1 or args.n < 500 or args.trees < 1 or args.min_leaf < 1:
        parser.error("Require repetitions>=1, n>=500, trees>=1 and min-leaf>=1")
    if not 0 < args.clip_eta < .5 or not 0 < args.calibration_fraction < 1:
        parser.error("Require clip-eta in (0,.5) and calibration-fraction in (0,1)")
    if not math.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("Require finite positive sigma")
    if args.n_jobs == 0 or min(args.seed, args.calibration_seed) < 0:
        parser.error("n-jobs must be nonzero and seeds nonnegative")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        self_test()
    else:
        run(arguments)
