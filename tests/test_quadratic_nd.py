from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quadratic_2d import Quadratic, analyze_bound_attainment
from quadratic_nd import QuadraticND, analyze_attainment, run_trajectory
from verify_signable import predecessors, value


def path_model() -> QuadraticND:
    return QuadraticND(
        ((F(2), F(-1), F(0)), (F(-1), F(2), F(-1)), (F(0), F(-1), F(2))),
        (F(-3), F(-4), F(-3)), F(1, 4), F(1),
    )


class NDTests(unittest.TestCase):
    def test_three_dimensional_threshold_and_all_minimizers_match_inverse_cell(self) -> None:
        model = path_model()
        result = analyze_attainment(model, F(13))
        self.assertEqual(result.status, "attainable")
        self.assertEqual(result.total_error_bound, F(10))
        self.assertEqual(result.minimum_attainment_budget, F(13))
        self.assertEqual(len(result.vertices), 2)
        origin = (F(0),) * 3
        vertex = next(v for v in result.vertices if v.terminal_candidate == origin)
        self.assertEqual(vertex.terminal_candidate, origin)
        points = predecessors(model.hessian, model.continuous_minimum, model.learning_rate, model.grid_spacing)
        best = min(value(model.hessian, model.continuous_minimum, p) for p in points)
        expected = {p for p in points if value(model.hessian, model.continuous_minimum, p) == best}
        self.assertEqual(set(vertex.predecessors), expected)
        self.assertEqual(len(expected), 3)
        self.assertEqual(len(result.cheapest_attaining_starts), 6)
        self.assertEqual(analyze_attainment(model, F(1299, 100)).status, "insufficient_budget")

    def test_connected_models_scale_without_enumerating_all_sign_vectors(self) -> None:
        from exact_linalg import inverse, matvec

        for n in (8, 16, 32, 54):
            hessian = tuple(
                tuple(F(3 if i == j else -1 if abs(i - j) == 1 else 0) for j in range(n))
                for i in range(n)
            )
            minimum = tuple(-4 * x for x in matvec(inverse(hessian), (F(1),) * n))
            model = QuadraticND(hessian, minimum, F(1, 8), F(1))
            result = analyze_attainment(model, F(1000))
            self.assertEqual(len(result.vertices), 2)
            origin = (F(0),) * n
            vertex = next(v for v in result.vertices if v.terminal_candidate == origin)
            self.assertEqual(vertex.status, "attainable")
            self.assertEqual(len(vertex.predecessors), n)
            trace = run_trajectory(model, vertex.predecessors[0], F(1000))
            self.assertEqual(trace.terminal, origin)
            self.assertEqual(trace.total_stopping_error, result.total_error_bound)

    def test_trajectory_is_exact_descending_and_budget_checked(self) -> None:
        model = path_model()
        result = run_trajectory(model, (F(1), F(0), F(0)), F(13))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.trace, ((F(1), F(0), F(0)), (F(0),) * 3))
        self.assertEqual(result.objective_values, (F(13), F(10)))
        with self.assertRaisesRegex(ValueError, "budget"):
            run_trajectory(model, result.starting_point, F(12))
        with self.assertRaisesRegex(ValueError, "grid"):
            run_trajectory(model, (F(1, 2), F(0), F(0)), F(13))
        self.assertEqual(run_trajectory(model, (F(0),) * 3, F(13)).status, "excluded_fixed_start")
        slow = QuadraticND(((F(1),),), (F(0),), F(1, 4), F(1))
        with self.assertRaisesRegex(ValueError, "update limit"):
            run_trajectory(slow, (F(20),), F(200), max_updates=1)

    def test_disconnected_components_include_all_eligible_terminals_and_ties(self) -> None:
        model = QuadraticND(
            tuple(tuple(F(i == j) for j in range(3)) for i in range(3)),
            (F(0),) * 3, F(1, 4), F(1),
        )
        result = analyze_attainment(model, F(17, 2))
        self.assertEqual(len(result.vertices), 8)
        self.assertEqual(result.total_error_bound, F(6))
        self.assertTrue(all(v.status == "attainable" and len(v.predecessors) == 3 for v in result.vertices))
        self.assertEqual(len(result.cheapest_attaining_starts), 24)

    def test_nonzero_sign_flip_and_disconnected_graph(self) -> None:
        model = QuadraticND(
            ((F(2), F(1), F(0)), (F(1), F(2), F(0)), (F(0), F(0), F(1))),
            (F(-2), F(2), F(-2)), F(1, 4), F(1),
        )
        result = analyze_attainment(model, F(20))
        self.assertEqual(len(result.vertices), 4)
        self.assertEqual(result.total_error_bound, F(6))
        for vertex in result.vertices:
            if vertex.predecessors:
                self.assertEqual(len(vertex.predecessors), 1)
                self.assertEqual(model.rounded_step(vertex.predecessors[0]), vertex.terminal_candidate)

    def test_grid_and_parity_obstructions(self) -> None:
        for rate, status in ((F(1, 3), "not_on_grid"), (F(1, 2), "halfway_parity_failure")):
            model = QuadraticND(((F(1),),), (F(0),), rate, F(1))
            result = analyze_attainment(model, F(10))
            self.assertEqual(result.status, "unattainable_for_model")
            self.assertIsNone(result.minimum_attainment_budget)
            self.assertEqual({v.status for v in result.vertices}, {status})

    def test_arbitrary_spd_trajectory_allowed_but_non_signable_formula_rejected(self) -> None:
        hessian = (
            (F(5), F(3, 2), F(1, 3)),
            (F(3, 2), F(5), F(3, 2)),
            (F(1, 3), F(3, 2), F(3, 2)),
        )
        model = QuadraticND(hessian, (F(0),) * 3, F(9, 82), F(1))
        with self.assertRaisesRegex(ValueError, "sign condition"):
            analyze_attainment(model, F(100))
        result = run_trajectory(model, (F(1), F(0), F(0)), F(100))
        self.assertIn(result.status, ("completed", "excluded_fixed_start"))

    def test_dimension_and_exact_input_validation(self) -> None:
        for hessian, minimum, rate, spacing in (
            ((), (), F(1, 4), F(1)),
            (((F(1), F(0)),), (F(0),), F(1, 4), F(1)),
            (((F(1), F(1)), (F(0), F(1))), (F(0), F(0)), F(1, 4), F(1)),
            (((F(-1),),), (F(0),), F(1, 4), F(1)),
            (((F(2),),), (F(0),), F(1, 2), F(1)),
            (((F(1),),), (F(0),), F(0), F(1)),
            (((F(1),),), (F(0),), F(1, 4), F(0)),
            (((F(1),),), (F(0), F(0)), F(1, 4), F(1)),
        ):
            with self.subTest(hessian=hessian, rate=rate), self.assertRaises(ValueError):
                QuadraticND(hessian, minimum, rate, spacing)
        with self.assertRaises(TypeError):
            QuadraticND(((1.0,),), (F(0),), F(1, 4), F(1))
        with self.assertRaises(ValueError):
            run_trajectory(path_model(), (F(0),), F(13))
        with self.assertRaises(TypeError):
            analyze_attainment(path_model(), 13.0)

    def test_candidate_cap_fails_explicitly(self) -> None:
        n = 18
        model = QuadraticND(
            tuple(tuple(F(i == j) for j in range(n)) for i in range(n)),
            (F(0),) * n, F(1, 4), F(1),
        )
        with self.assertRaisesRegex(ValueError, "candidate"):
            analyze_attainment(model, F(100))

    def test_two_dimensional_results_match_existing_runner(self) -> None:
        old = Quadratic(F(1), F(3), F(1, 22), F(1), F(13, 75), F(3, 25), F(1, 2))
        new = QuadraticND(
            ((F(57, 25), F(-24, 25)), (F(-24, 25), F(43, 25))),
            (F(13, 75), F(3, 25)), F(1, 22), F(1),
        )
        previous = analyze_bound_attainment(old, F(19687, 150))
        result = analyze_attainment(new, F(19687, 150))
        self.assertEqual(result.status, previous.status)
        self.assertEqual(result.total_error_bound, previous.total_error_bound)
        self.assertEqual(result.minimum_attainment_budget, previous.minimum_attainment_budget)
        for before, after in zip(previous.vertices, result.vertices):
            self.assertEqual(after.terminal_candidate, before.terminal_candidate)
            self.assertEqual(after.status, before.status)
            self.assertEqual(after.predecessors, (before.predecessor,) if before.predecessor else ())

    def test_cli_exact_json_and_explicit_errors(self) -> None:
        command = (sys.executable, "-B", str(Path(__file__).resolve().parents[1] / "code" / "quadratic_nd.py"))
        config = {
            "hessian": [[2, -1, 0], [-1, 2, -1], [0, -1, 2]],
            "continuous_minimum": [-3, -4, -3],
            "learning_rate": "1/4", "grid_spacing": 1,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            args = (*command, "--model", str(path), "--initial-error-budget", "13")
            bound = json.loads(subprocess.check_output((*args, "--bound-attainment"), text=True))
            self.assertEqual(bound["total_error_bound"], "10")
            trajectory = json.loads(subprocess.check_output((*args, "--start", "1", "0", "0"), text=True))
            self.assertEqual(trajectory["objective_values"], ["13", "10"])
            for invalid in (0.25, None, True):
                config["learning_rate"] = invalid
                path.write_text(json.dumps(config), encoding="utf-8")
                failed = subprocess.run((*args, "--bound-attainment"), capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("error:", failed.stderr)
                self.assertNotIn("Traceback", failed.stderr)


if __name__ == "__main__":
    unittest.main()
