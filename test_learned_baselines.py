"""Scientific invariants for the learned-comparator experiment."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from learned_baselines import fitted_score_audit, plugin_coordinates
from run_main_experiment import (canonical_policy, sensitive_blind_policy,
                                posthoc_randomized_response_policy,
                                strengthened_posthoc_rr_policy, action_ldp_violation,
                                save_comparison_tables, TABLE_METHODS,
                                build_parser, config_from_args, run_experiment)


class LearnedBaselineTests(unittest.TestCase):
    def test_existing_running_manifest_is_never_modified_by_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"manifest.json"
            original = '{"status": "running", "completed_repetitions": 3}'
            path.write_text(original)
            config = config_from_args(build_parser().parse_args(["--output-dir", directory]))
            with self.assertRaises(FileExistsError):
                run_experiment(config)
            self.assertEqual(path.read_text(), original)

    def test_all_fitted_dominance_and_privacy_against_independent_lp(self):
        from scipy.optimize import linprog
        rng = np.random.default_rng(29)
        m, h = rng.normal(size=(2, 50))
        m[:5], h[:5] = [0, 1, -1, 1, -1], [0, 1, 1, -1, -1]
        for epsilon in (0., .5, 1., 2., 4., math.inf):
            policies = {"ADPL": canonical_policy(m, h, epsilon), "LSB": sensitive_blind_policy(m),
                        "VPR": posthoc_randomized_response_policy(m, h, epsilon),
                        "SPR": strengthened_posthoc_rr_policy(m, h, epsilon),
                        "independent": canonical_policy(-m, h[::-1], epsilon)}
            fitted_score_audit(m, h, policies)
            for policy in policies.values():
                self.assertLessEqual(action_ldp_violation(policy["q0"], policy["q1"], epsilon), 1e-10)
            for i in range(len(m)):
                c = np.array([(m[i]-h[i])/2, (m[i]+h[i])/2])
                kwargs = {}
                if math.isfinite(epsilon):
                    r = math.exp(epsilon)
                    kwargs = {"A_ub": [[1, -r], [-r, 1], [-1, r], [r, -1]],
                              "b_ub": [0, 0, r-1, r-1]}
                optimum = linprog(-c, bounds=[(0, 1), (0, 1)], **kwargs)
                self.assertTrue(optimum.success)
                policy = policies["ADPL"]
                self.assertAlmostEqual(-optimum.fun, c@[policy["q0"][i], policy["q1"][i]])

    def test_plugin_does_not_require_both_sensitive_states(self):
        class Outcome:
            def __init__(self, treated):
                self.treated = treated
            def predict(self, xs):
                return self.treated*(2*xs[:, -1]-1)
        x = np.arange(40.)[:, None]
        for state in (0, 1):
            m, h = plugin_coordinates(Outcome(0), Outcome(1), x, np.full(40, state), x,
                                      seed=1, trees=5, min_leaf=2)
            np.testing.assert_allclose(m, 2*state-1)
            np.testing.assert_allclose(h, 1.)

    def test_paired_interval_uses_within_repetition_differences(self):
        rows = []
        for rep in range(4):
            for method in TABLE_METHODS:
                value = 100*rep+(1 if method == "orthogonal_private" else 0)
                rows.append({"epsilon": 1., "repetition": rep, "method": method,
                             "welfare": value, "regret": -value})
        results = pd.DataFrame(rows)
        summary = results.groupby(["method", "epsilon"]).agg(
            repetitions=("repetition", "nunique"), welfare_mean=("welfare", "mean"),
            welfare_sd=("welfare", "std"), regret_mean=("regret", "mean"), regret_sd=("regret", "std"),
        ).reset_index()
        with tempfile.TemporaryDirectory() as directory:
            save_comparison_tables(results, summary, Path(directory), "test")
            paired = pd.read_csv(Path(directory)/"paired_differences.csv")
            row = paired[(paired.comparison == "ADPL - PI") & (paired.metric == "welfare")].iloc[0]
            self.assertEqual(row["mean"], 1.)
            self.assertEqual(row.ci95_low, 1.)
            self.assertEqual(row.ci95_high, 1.)


if __name__ == "__main__":
    unittest.main()
