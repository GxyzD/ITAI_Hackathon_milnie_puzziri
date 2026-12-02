"""Regression checks for ES starvation and the shared evaluation budget."""
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import solver_v2 as solver


class SearchBudgetTests(unittest.TestCase):
    def test_es_runs_after_local_search_exhausts_its_allowance(self):
        root = Path(__file__).resolve().parent
        case = json.loads((root / "benchmarks_v2/cases/easy_morning_s11.json").read_text())

        def unchanged_neighbors(routes, truck_ids):
            return itertools.repeat(solver._plan_from_routes(routes, truck_ids))

        def unchanged_mutant(routes, truck_ids, rng):
            return solver._plan_from_routes(routes, truck_ids)

        with patch.object(solver, "MERGE_VISITS", False, create=True), \
             patch.object(solver, "_neighborhood", unchanged_neighbors), \
             patch.object(solver, "_random_mutant", side_effect=unchanged_mutant) as mutants, \
             patch.object(solver, "explicit", wraps=solver.explicit) as paths:
            solution, _, metrics, _, _ = solver.solve(case)

        self.assertTrue(metrics["complete"])
        self.assertTrue(solution["routes"])
        self.assertEqual(mutants.call_count, solver.ES_STALE_ROUNDS * solver.ES_LAMBDA)
        # One baseline replay and two road objectives per candidate.
        self.assertEqual(paths.call_count, 1 + 2 * solver.MAX_SEARCH_EVALUATIONS)

    def test_real_starvation_case_is_feasible_and_deterministic(self):
        root = Path(__file__).resolve().parent
        case = json.loads((root / "benchmarks_v2/cases/medium_evening_s58.json").read_text())
        with patch.object(solver, "_random_mutant", wraps=solver._random_mutant) as mutants:
            first = solver.solve(case)
        self.assertGreater(mutants.call_count, 0)
        self.assertTrue(first[2]["complete"])
        self.assertEqual(first, solver.solve(case))


if __name__ == "__main__":
    unittest.main()
