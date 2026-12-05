"""
Main synthetic-data DGP for:
Offline Causal Policy Learning under Action-Disclosure Privacy.

Main function:
    generate_main_dgp(...)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd


H_SCALE: Final[float] = 0.6 / np.tanh(0.5)


def _expit(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)

    nonnegative = z >= 0
    out[nonnegative] = 1.0 / (1.0 + np.exp(-z[nonnegative]))

    exp_z = np.exp(z[~nonnegative])
    out[~nonnegative] = exp_z / (1.0 + exp_z)
    return out


def add_oracle_policy_columns(
    data: pd.DataFrame,
    epsilon: float = 1.0,
) -> pd.DataFrame:
    """
    Add the population-optimal epsilon-action-LDP policy columns.

    The fixed tie order is N < T < R+ < R-.
    """
    required = {"M", "H", "S"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if np.isnan(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be nonnegative; np.inf is allowed.")

    lambda_epsilon = 1.0 if np.isinf(epsilon) else float(np.tanh(epsilon / 2.0))

    result = data.copy()
    m = result["M"].to_numpy(dtype=float)
    h = result["H"].to_numpy(dtype=float)
    s = result["S"].to_numpy(dtype=int)

    # Scores are ordered according to the paper's fixed tie order.
    scores = np.column_stack(
        [
            np.zeros_like(m),                  # N
            m,                                 # T
            0.5 * (m + lambda_epsilon * h),    # R+
            0.5 * (m - lambda_epsilon * h),    # R-
        ]
    )

    mechanism_index = np.argmax(scores, axis=1)
    mechanism_names = np.array(["N", "T", "R+", "R-"], dtype=object)

    q0_by_mechanism = np.array(
        [
            0.0,
            1.0,
            (1.0 - lambda_epsilon) / 2.0,
            (1.0 + lambda_epsilon) / 2.0,
        ]
    )
    q1_by_mechanism = np.array(
        [
            0.0,
            1.0,
            (1.0 + lambda_epsilon) / 2.0,
            (1.0 - lambda_epsilon) / 2.0,
        ]
    )

    q0_star = q0_by_mechanism[mechanism_index]
    q1_star = q1_by_mechanism[mechanism_index]

    result["epsilon"] = float(epsilon)
    result["lambda_epsilon"] = lambda_epsilon
    result["G_N"] = scores[:, 0]
    result["G_T"] = scores[:, 1]
    result["G_R_plus"] = scores[:, 2]
    result["G_R_minus"] = scores[:, 3]
    result["oracle_mechanism"] = mechanism_names[mechanism_index]
    result["q0_star"] = q0_star
    result["q1_star"] = q1_star
    result["qS_star"] = np.where(s == 1, q1_star, q0_star)

    return result


def generate_main_dgp(
    n: int,
    seed: int | None = 123,
    sigma: float = 0.5,
    epsilon: float | None = 1.0,
) -> pd.DataFrame:
    """
    Generate the main synthetic dataset.

    Observed-data columns:
        X1, X2, S, A, Y

    The returned DataFrame additionally contains latent potential outcomes,
    true nuisance functions, true M/H coordinates, and optional oracle-policy
    columns for evaluation.

    Parameters
    ----------
    n:
        Number of iid observations.
    seed:
        Random seed. Use None for nondeterministic generation.
    sigma:
        Standard deviation of each potential-outcome noise term.
    epsilon:
        Privacy budget used only for oracle-policy columns. Set to None to
        omit those columns. np.inf is allowed.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite number.")

    rng = np.random.default_rng(seed)

    # 1. Public covariates.
    x1 = rng.uniform(-1.0, 1.0, size=n)
    x2 = rng.uniform(-1.0, 1.0, size=n)

    # 2. Sensitive state.
    p_s1 = 0.25 + 0.5 * _expit(1.2 * x1 - 0.8 * x2)
    s = rng.binomial(1, p_s1, size=n).astype(np.int8)

    # 3. True support-weighted policy-learning coordinates.
    m = 0.6 * x1
    h = H_SCALE * x2

    # 4. State-specific treatment effects implied by M and H.
    tau0 = (m - h) / (2.0 * (1.0 - p_s1))
    tau1 = (m + h) / (2.0 * p_s1)
    tau_s = np.where(s == 1, tau1, tau0)

    # 5. Conditional mean under no treatment.
    baseline = (
        0.5 * np.sin(np.pi * x1)
        + 0.3 * np.square(x2)
        + 0.25 * (2.0 * s - 1.0)
        + 0.2 * s * x1
    )

    mu0 = baseline
    mu1 = baseline + tau_s

    # 6. Potential outcomes.
    xi0 = rng.normal(loc=0.0, scale=sigma, size=n)
    xi1 = rng.normal(loc=0.0, scale=sigma, size=n)
    y0 = mu0 + xi0
    y1 = mu1 + xi1

    # 7. Historical observational logging action.
    logit_e0 = (
        0.7 * x1
        - 0.6 * x2
        + 0.8 * (2.0 * s - 1.0)
        + 0.4 * x1 * x2
    )
    e0 = 0.1 + 0.8 * _expit(logit_e0)
    a = rng.binomial(1, e0, size=n).astype(np.int8)

    # 8. Observed outcome by consistency.
    y = np.where(a == 1, y1, y0)

    data = pd.DataFrame(
        {
            # Observed variables.
            "X1": x1,
            "X2": x2,
            "S": s,
            "A": a,
            "Y": y,
            # Sensitive-state model.
            "p_s1": p_s1,
            # True policy coordinates and treatment effects.
            "M": m,
            "H": h,
            "tau0": tau0,
            "tau1": tau1,
            "tauS": tau_s,
            # Outcome nuisance functions and latent variables.
            "baseline": baseline,
            "mu0": mu0,
            "mu1": mu1,
            "xi0": xi0,
            "xi1": xi1,
            "Y0": y0,
            "Y1": y1,
            # Logging propensity.
            "logit_e0": logit_e0,
            "e0": e0,
        }
    )

    if epsilon is not None:
        data = add_oracle_policy_columns(data, epsilon=epsilon)

    return data


def _parse_epsilon(value: str) -> float | None:
    value_lower = value.strip().lower()
    if value_lower in {"none", "null"}:
        return None
    if value_lower in {"inf", "infinity", "+inf", "+infinity"}:
        return np.inf
    return float(value)


def main() -> None:
    """Command-line interface for generating and saving CSV files.

    Generates N datasets using different random seeds and saves them to the
    'dataset' directory with filenames like 'synthetic_main_dgp_0.csv'.
    """
    parser = argparse.ArgumentParser(description="Generate the main synthetic DGP.")
    parser.add_argument("--n", type=int, default=10000, help="Sample size.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=123,
        help="Base random seed. Each dataset uses seed = base_seed + i.",
    )
    parser.add_argument("--num_datasets", type=int, default=100, help="Number of datasets to generate.")
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument(
        "--epsilon",
        type=_parse_epsilon,
        default=1.0,
        help="Privacy budget; accepts a number, 'inf', or 'none'.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset",
        help="Output directory for CSV files.",
    )
    args = parser.parse_args()

    if args.num_datasets <= 0:
        raise ValueError("num_datasets must be a positive integer.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.num_datasets} dataset(s) to: {output_dir.resolve()}")

    for i in range(args.num_datasets):
        seed = args.base_seed + i
        dataset = generate_main_dgp(
            n=args.n,
            seed=seed,
            sigma=args.sigma,
            epsilon=args.epsilon,
        )

        output_path = output_dir / f"synthetic_main_dgp_{i}.csv"
        dataset.to_csv(output_path, index=False)

        print(f"  [{i+1}/{args.num_datasets}] Saved {len(dataset):,} rows to: {output_path.name} (seed={seed})")

    print(f"\nAll {args.num_datasets} dataset(s) generated successfully.")
    print(f"Columns ({len(dataset.columns)}): {', '.join(dataset.columns)}")


if __name__ == "__main__":
    main()
