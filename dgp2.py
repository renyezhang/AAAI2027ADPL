"""
Nonlinear partial-support synthetic DGP for:
Offline Causal Policy Learning under Action-Disclosure Privacy.

This is the second synthetic setting, designed to complement the main DGP:
- nonlinear covariate and outcome structure;
- partial lack of sensitive-state overlap;
- heteroskedastic, correlated potential-outcome noise;
- nonlinear observational logging policy;
- exact population M/H coordinates and epsilon-private oracle columns.

Main function:
    generate_nonlinear_partial_support_dgp(...)

Command-line usage example:
    python dgp2.py \
        --n 10000 \
        --base_seed 123 \
        --num_datasets 100 \
        --epsilon 1.0 \
        --output_dir dataset_dgp2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _expit(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)

    nonnegative = z >= 0
    out[nonnegative] = 1.0 / (1.0 + np.exp(-z[nonnegative]))

    exp_z = np.exp(z[~nonnegative])
    out[~nonnegative] = exp_z / (1.0 + exp_z)
    return out


def _quintic_smoothstep(u: np.ndarray) -> np.ndarray:
    """Quintic smoothstep 6u^5 - 15u^4 + 10u^3 on [0, 1]."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    # Polynomial roundoff near u=1 can exceed one by a few ulps and make
    # rng.binomial reject otherwise valid synthetic probabilities.
    return np.clip(6.0 * u**5 - 15.0 * u**4 + 10.0 * u**3, 0.0, 1.0)


def add_oracle_policy_columns(
    data: pd.DataFrame,
    epsilon: float = 1.0,
) -> pd.DataFrame:
    """
    Add the population-optimal epsilon-action-LDP policy columns.

    The fixed tie order is N < T < R+ < R-, matching the paper.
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

    # Scores are ordered according to the fixed tie order.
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
        ],
        dtype=float,
    )
    q1_by_mechanism = np.array(
        [
            0.0,
            1.0,
            (1.0 + lambda_epsilon) / 2.0,
            (1.0 - lambda_epsilon) / 2.0,
        ],
        dtype=float,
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


def generate_nonlinear_partial_support_dgp(
    n: int,
    seed: int | None = 123,
    epsilon: float | None = 1.0,
    support_cutoff: float = 0.8,
    noise_scale: float = 1.0,
    noise_correlation: float = 0.4,
) -> pd.DataFrame:
    """
    Generate the nonlinear partial-support synthetic dataset.

    Observed-data columns:
        X1, X2, S, A, Y

    The returned DataFrame additionally contains latent potential outcomes,
    true nuisance functions, true M/H coordinates, support indicators, and
    optional oracle-policy columns for evaluation.

    Parameters
    ----------
    n:
        Number of iid observations.
    seed:
        Random seed. Use None for nondeterministic generation.
    epsilon:
        Privacy budget used only for oracle-policy columns. Set to None to
        omit those columns. np.inf is allowed.
    support_cutoff:
        c in the sensitive-state model. With the default c=0.8,
        S=0 almost surely when X1 <= -0.8 and S=1 almost surely when
        X1 >= 0.8.
    noise_scale:
        Positive multiplier applied to the conditional noise standard
        deviation 0.35 + 0.15 X2^2 + 0.10 S.
    noise_correlation:
        Correlation between the two potential-outcome noise terms.
        Must lie strictly between -1 and 1.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer.")
    if not np.isfinite(support_cutoff) or not 0.0 < support_cutoff < 1.0:
        raise ValueError("support_cutoff must be a finite number in (0, 1).")
    if not np.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("noise_scale must be a positive finite number.")
    if not np.isfinite(noise_correlation) or not -1.0 < noise_correlation < 1.0:
        raise ValueError("noise_correlation must lie strictly between -1 and 1.")

    rng = np.random.default_rng(seed)

    # 1. Public covariates.
    x1 = rng.uniform(-1.0, 1.0, size=n)

    # X2 is a symmetric mixture: 50% transformed Uniform(0,1) and
    # 50% transformed Beta(2,2). The uniform component ensures full support.
    x2_component = rng.binomial(1, 0.5, size=n).astype(np.int8)
    b_uniform = rng.uniform(0.0, 1.0, size=n)
    b_beta = rng.beta(2.0, 2.0, size=n)
    b_mixture = np.where(x2_component == 0, b_uniform, b_beta)
    x2 = 2.0 * b_mixture - 1.0

    # 2. Sensitive state with partial lack of overlap.
    c = float(support_cutoff)
    smoothstep_u = (x1 + c) / (2.0 * c)
    interior_probability = _quintic_smoothstep(smoothstep_u)
    p_s1 = np.where(
        x1 <= -c,
        0.0,
        np.where(x1 >= c, 1.0, interior_probability),
    )
    s = rng.binomial(1, p_s1, size=n).astype(np.int8)

    no_s1_support = x1 <= -c
    no_s0_support = x1 >= c
    sensitive_overlap = ~(no_s1_support | no_s0_support)

    # 3. State-specific treatment effects.
    personalization_signal = (
        0.9 * np.sin(np.pi * x2)
        + 0.2 * x1 * x2
    )
    tau0 = -personalization_signal
    tau1 = personalization_signal
    tau_s = np.where(s == 1, tau1, tau0)

    # 4. True support-weighted policy-learning coordinates.
    # C0 = (1-p) * tau0 and C1 = p * tau1.
    c0 = (1.0 - p_s1) * tau0
    c1 = p_s1 * tau1
    m = c0 + c1
    h = c1 - c0

    # Under this DGP, these identities hold exactly:
    # M = (2p_s1 - 1) * personalization_signal and H = personalization_signal.

    # 5. Conditional mean under no treatment.
    baseline = (
        0.35 * np.cos(np.pi * x1 * x2)
        + 0.25 * np.square(x1)
        - 0.30 * x2
        + 0.20 * (2.0 * s - 1.0) * x1
    )
    mu0 = baseline
    mu1 = baseline + tau_s

    # 6. Heteroskedastic and correlated potential-outcome noise.
    sigma_conditional = noise_scale * (
        0.35 + 0.15 * np.square(x2) + 0.10 * s
    )
    z0 = rng.normal(loc=0.0, scale=1.0, size=n)
    z1 = rng.normal(loc=0.0, scale=1.0, size=n)

    rho = float(noise_correlation)
    xi0 = sigma_conditional * z0
    xi1 = sigma_conditional * (
        rho * z0 + np.sqrt(1.0 - rho**2) * z1
    )

    y0 = mu0 + xi0
    y1 = mu1 + xi1

    # 7. Nonlinear historical observational logging action.
    logit_e0 = (
        0.7 * np.sin(np.pi * x1)
        - 0.6 * x2
        + 0.8 * (2.0 * s - 1.0)
        + 0.5 * x1 * x2
        - 0.3 * np.square(x2)
    )
    e0 = 0.12 + 0.76 * _expit(logit_e0)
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
            # X2 mixture construction.
            "X2_component": x2_component,
            "X2_base": b_mixture,
            # Sensitive-state model and support regions.
            "p_s1": p_s1,
            "smoothstep_u": np.clip(smoothstep_u, 0.0, 1.0),
            "no_s1_support": no_s1_support.astype(np.int8),
            "no_s0_support": no_s0_support.astype(np.int8),
            "sensitive_overlap": sensitive_overlap.astype(np.int8),
            # True policy coordinates and treatment effects.
            "personalization_signal": personalization_signal,
            "C0": c0,
            "C1": c1,
            "M": m,
            "H": h,
            "tau0": tau0,
            "tau1": tau1,
            "tauS": tau_s,
            # Outcome nuisance functions and latent variables.
            "baseline": baseline,
            "mu0": mu0,
            "mu1": mu1,
            "sigma_conditional": sigma_conditional,
            "noise_rho": np.full(n, rho, dtype=float),
            "z0": z0,
            "z1": z1,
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
    """Generate N CSV datasets using consecutive random seeds."""
    parser = argparse.ArgumentParser(
        description="Generate the nonlinear partial-support synthetic DGP."
    )
    parser.add_argument("--n", type=int, default=10000, help="Sample size.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=123,
        help="Base random seed. Dataset i uses seed = base_seed + i.",
    )
    parser.add_argument(
        "--num_datasets",
        type=int,
        default=100,
        help="Number of datasets to generate.",
    )
    parser.add_argument(
        "--epsilon",
        type=_parse_epsilon,
        default=1.0,
        help="Privacy budget; accepts a number, 'inf', or 'none'.",
    )
    parser.add_argument(
        "--support_cutoff",
        type=float,
        default=0.8,
        help="Sensitive-state support cutoff c; default 0.8.",
    )
    parser.add_argument(
        "--noise_scale",
        type=float,
        default=1.0,
        help="Multiplier for the conditional outcome-noise standard deviation.",
    )
    parser.add_argument(
        "--noise_correlation",
        type=float,
        default=0.4,
        help="Correlation between potential-outcome noise terms.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset_dgp2",
        help="Output directory for CSV files.",
    )
    parser.add_argument(
        "--file_prefix",
        type=str,
        default="synthetic_nonlinear_partial_support_dgp",
        help="Prefix used for output CSV filenames.",
    )
    args = parser.parse_args()

    if args.num_datasets <= 0:
        raise ValueError("num_datasets must be a positive integer.")
    if not args.file_prefix.strip():
        raise ValueError("file_prefix must be nonempty.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.num_datasets} dataset(s) to: {output_dir.resolve()}")

    last_dataset: pd.DataFrame | None = None
    for i in range(args.num_datasets):
        seed = args.base_seed + i
        dataset = generate_nonlinear_partial_support_dgp(
            n=args.n,
            seed=seed,
            epsilon=args.epsilon,
            support_cutoff=args.support_cutoff,
            noise_scale=args.noise_scale,
            noise_correlation=args.noise_correlation,
        )

        output_path = output_dir / f"{args.file_prefix}_{i}.csv"
        dataset.to_csv(output_path, index=False)
        last_dataset = dataset

        print(
            f"  [{i + 1}/{args.num_datasets}] "
            f"Saved {len(dataset):,} rows to: {output_path.name} "
            f"(seed={seed})"
        )

    print(f"\nAll {args.num_datasets} dataset(s) generated successfully.")
    if last_dataset is not None:
        print(
            f"Columns ({len(last_dataset.columns)}): "
            f"{', '.join(last_dataset.columns)}"
        )


if __name__ == "__main__":
    main()
