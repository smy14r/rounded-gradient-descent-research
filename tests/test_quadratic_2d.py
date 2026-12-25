from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import unittest

from quadratic_2d import (
    Quadratic, analyze, analyze_bound_attainment, analyze_diagonal, analyze_rotated, grid_minimum,
    minimum_predecessor, nontrivial_predecessors, orientation_aware_bound,
    round_to_grid, sublevel_points,
)


def model(**changes: F) -> Quadratic:
    parameters = {
        "minimum_curvature": F(1),
        "maximum_curvature": F(1),
        "learning_rate": F(1, 3),
        "grid_spacing": F(1),
        "continuous_minimum_x": F(0),
        "continuous_minimum_y": F(0),
        "rotation_parameter": F(0),
    }
    parameters.update(changes)
    return Quadratic(**parameters)


class RoundingTests(unittest.TestCase):
    def test_halfway_rounding_uses_even_index_for_both_signs(self) -> None:
        for value, expected in (
            ("1/2", 0), ("3/2", 2), ("5/2", 2),
            ("-1/2", 0), ("-3/2", -2), ("-5/2", -2),
        ):
            with self.subTest(value=value):
                self.assertEqual(round_to_grid(F(value), F(1)), F(expected))
        self.assertEqual(round_to_grid(F(3, 32), F(1, 16)), F(1, 8))

    def test_nonhalfway_rounding_is_exact(self) -> None:
        self.assertEqual(round_to_grid(F(49, 100), F(1)), F(0))
        self.assertEqual(round_to_grid(F(51, 100), F(1)), F(1))
        self.assertEqual(round_to_grid(F(-51, 100), F(1)), F(-1))


class CommandLineTests(unittest.TestCase):
    def test_readable_options_preserve_legacy_results_and_emit_readable_names(self) -> None:
        readable = (
            "--minimum-curvature", "1", "--maximum-curvature", "3",
            "--learning-rate", "1/22", "--grid-spacing", "1",
            "--continuous-minimum-x", "13/75", "--continuous-minimum-y", "3/25",
            "--rotation-parameter", "1/2", "--initial-error-budget", "19687/150",
        )
        legacy = (
            "--a", "1", "--b", "3", "--eta", "1/22", "--delta", "1",
            "--p", "13/75", "--q", "3/25", "--rotation-t", "1/2",
            "--e0", "19687/150",
        )
        command = (
            sys.executable, "-B", str(Path(__file__).resolve().parents[1] / "code" / "quadratic_2d.py"),
            "--bound-attainment",
        )
        results = [
            json.loads(subprocess.check_output((*command, *options), text=True))
            for options in (readable, legacy)
        ]
        self.assertEqual(results[0], results[1])
        result = results[0]
        self.assertEqual(result["initial_error_budget"], "19687/150")
        self.assertNotIn("initial_budget", result)
        self.assertEqual(set(result["model"]), {
            "minimum_curvature", "maximum_curvature", "learning_rate", "grid_spacing",
            "continuous_minimum_x", "continuous_minimum_y", "rotation_parameter",
        })
        self.assertEqual(result["minimum_attainment_budget"], "19687/150")
        self.assertEqual(result["vertices"][1]["predecessor"], ["10", "13"])


class QuadraticTests(unittest.TestCase):
    def test_rotated_gradient_matches_exact_directional_derivatives(self) -> None:
        quadratic = model(
            maximum_curvature=F(10), learning_rate=F(1, 20), continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2), rotation_parameter=F(1, 2)
        )
        self.assertEqual(quadratic.cosine, F(3, 5))
        self.assertEqual(quadratic.sine, F(4, 5))
        point = F(2), F(-1)
        epsilon = F(1, 100)
        for axis, derivative in enumerate(quadratic.gradient(point)):
            before, after = list(point), list(point)
            before[axis] -= epsilon
            after[axis] += epsilon
            difference = (
                quadratic.value((after[0], after[1]))
                - quadratic.value((before[0], before[1]))
            ) / (2 * epsilon)
            self.assertEqual(difference, derivative)

    def test_invalid_parameters_are_rejected(self) -> None:
        for changes in (
            {"minimum_curvature": F(0)}, {"maximum_curvature": F(0)}, {"learning_rate": F(0)}, {"learning_rate": F(1)},
            {"grid_spacing": F(0)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                model(**changes)
        with self.assertRaises(TypeError):
            Quadratic(F(1), F(1), F(1, 3), F(1), F(0), F(0), 0.5)

    def test_unrestricted_placement_preserves_even_shifts_but_not_odd_shifts(self) -> None:
        original = model(learning_rate=F(1, 2))
        point = F(1), F(0)
        even_shift = model(learning_rate=F(1, 2), continuous_minimum_x=F(-2))
        shifted_point = point[0] - 2, point[1]
        self.assertEqual(even_shift.value(shifted_point), original.value(point))
        self.assertEqual(
            even_shift.rounded_step(shifted_point),
            (original.rounded_step(point)[0] - 2, original.rounded_step(point)[1]),
        )
        odd_shift = model(learning_rate=F(1, 2), continuous_minimum_x=F(1))
        self.assertNotEqual(
            odd_shift.rounded_step((point[0] + 1, point[1])),
            (original.rounded_step(point)[0] + 1, original.rounded_step(point)[1]),
        )

    def test_sublevel_enumeration_includes_boundary_points(self) -> None:
        points = sublevel_points(model(), F(1, 2))
        self.assertEqual(
            set(points),
            {(F(0), F(0)), (F(1), F(0)), (F(-1), F(0)),
             (F(0), F(1)), (F(0), F(-1))},
        )
        with self.assertRaises(ValueError):
            sublevel_points(model(), F(1_000_000))

    def test_grid_minimum_includes_all_tied_minimizers(self) -> None:
        minimum = grid_minimum(model(maximum_curvature=F(2), learning_rate=F(1, 4), continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2)))
        self.assertEqual(minimum.value, F(11, 36))
        self.assertEqual(set(minimum.points), {(F(0), F(0)), (F(0), F(1))})

    def test_rotated_grid_minimum_is_not_assumed_to_be_nearest(self) -> None:
        quadratic = model(
            maximum_curvature=F(100), learning_rate=F(1, 200), continuous_minimum_x=F(49, 100), continuous_minimum_y=F(1, 10),
            rotation_parameter=F(1, 2),
        )
        minimum = grid_minimum(quadratic)
        self.assertLess(minimum.value, quadratic.value((F(0), F(0))))
        self.assertEqual(minimum.value, quadratic.value((F(1), F(1))))


class AnalysisTests(unittest.TestCase):
    def test_unrestricted_attainment_matches_translated_forward_analysis(self) -> None:
        original = model(learning_rate=F(1, 4))
        shifted = model(
            learning_rate=F(1, 4), continuous_minimum_x=F(-6), continuous_minimum_y=F(4)
        )
        threshold = F(13, 2)
        result = analyze_bound_attainment(shifted, threshold)
        self.assertEqual(result.status, "attainable")
        self.assertEqual(result.minimum_attainment_budget, threshold)
        self.assertEqual(analyze(shifted, threshold).max_total_error, F(4))
        self.assertEqual(
            {item.terminal_candidate for item in result.vertices},
            {(item.terminal_candidate[0] - 6, item.terminal_candidate[1] + 4)
             for item in analyze_bound_attainment(original, threshold).vertices},
        )
        self.assertEqual(
            analyze_bound_attainment(shifted, threshold - F(1, 100)).status,
            "insufficient_budget",
        )

    def test_near_singular_inverse_cell_includes_distant_predecessors(self) -> None:
        quadratic = model(
            maximum_curvature=F(3), learning_rate=F(32, 99),
            rotation_parameter=F(1, 2), continuous_minimum_x=F(-2211, 1600),
            continuous_minimum_y=F(-2673, 1600),
        )
        terminal = F(0), F(0)
        distant = F(19), F(-13)
        self.assertEqual(quadratic.rounded_step(terminal), terminal)
        self.assertEqual(quadratic.rounded_step(distant), terminal)
        self.assertIn(distant, nontrivial_predecessors(quadratic, terminal, F(10_000)))
        self.assertEqual(
            minimum_predecessor(quadratic, terminal),
            analyze_bound_attainment(quadratic, F(10_000)).vertices[-1].predecessor,
        )

    def test_bound_attainment_distinguishes_grid_and_halfway_obstructions(self) -> None:
        result = analyze_bound_attainment(model(), F(8))
        self.assertEqual(result.status, "unattainable_for_model")
        self.assertIsNone(result.minimum_attainment_budget)
        self.assertEqual({item.status for item in result.vertices}, {"not_on_grid"})
        result = analyze_bound_attainment(model(learning_rate=F(1, 2)), F(8))
        self.assertEqual(result.status, "unattainable_for_model")
        self.assertEqual(
            {item.status for item in result.vertices}, {"halfway_parity_failure"}
        )

    def test_bound_attainment_budget_is_exact_and_inclusive(self) -> None:
        quadratic = model(learning_rate=F(1, 4))
        threshold = F(13, 2)
        result = analyze_bound_attainment(quadratic, threshold)
        self.assertEqual(result.status, "attainable")
        self.assertEqual(result.minimum_attainment_budget, threshold)
        self.assertEqual(len(result.vertices), 4)
        for item in result.vertices:
            self.assertEqual(item.status, "attainable")
            self.assertNotEqual(item.predecessor, item.terminal_candidate)
            self.assertEqual(quadratic.rounded_step(item.predecessor), item.terminal_candidate)
            self.assertEqual(quadratic.value(item.terminal_candidate), result.total_error_bound)
            self.assertEqual(quadratic.value(item.predecessor), threshold)
        below = analyze_bound_attainment(quadratic, threshold - F(1, 100))
        self.assertEqual(below.status, "insufficient_budget")
        self.assertEqual(below.minimum_attainment_budget, threshold)
        self.assertEqual(
            {item.status for item in below.vertices}, {"insufficient_budget"}
        )
        reference = analyze(quadratic, threshold)
        self.assertEqual(reference.max_total_error, result.total_error_bound)
        self.assertLess(
            analyze(quadratic, threshold - F(1, 100)).max_total_error,
            result.total_error_bound,
        )

    def test_rotated_bound_attainment_matches_reference_and_cell_minima(self) -> None:
        quadratic = model(
            maximum_curvature=F(3), learning_rate=F(1, 22), continuous_minimum_x=F(13, 75), continuous_minimum_y=F(3, 25), rotation_parameter=F(1, 2)
        )
        budget = F(19729, 150)
        result = analyze_bound_attainment(quadratic, budget)
        self.assertEqual(result.status, "attainable")
        self.assertEqual(len(result.vertices), 2)
        attained = [item for item in result.vertices if item.status == "attainable"]
        self.assertEqual(len(attained), 1)
        item = attained[0]
        self.assertEqual(item.terminal_candidate, (F(10), F(12)))
        predecessors = nontrivial_predecessors(quadratic, item.terminal_candidate, budget)
        threshold = min(map(quadratic.value, predecessors))
        self.assertEqual(result.minimum_attainment_budget, threshold)
        self.assertEqual(
            analyze_bound_attainment(quadratic, threshold).status, "attainable"
        )
        self.assertEqual(
            analyze_bound_attainment(quadratic, threshold - F(1, 1000)).status,
            "insufficient_budget",
        )
        self.assertEqual(analyze_rotated(quadratic, budget).max_total_error, result.total_error_bound)

    def test_bound_attainment_matches_small_parameter_family(self) -> None:
        for maximum_curvature in (F(1), F(2)):
            for learning_rate in (F(1, 4) / maximum_curvature, F(1, 2) / maximum_curvature):
                for t in (F(0), F(1, 2), F(-1, 2)):
                    for placement in (F(0), F(1, 3)):
                        quadratic = model(maximum_curvature=maximum_curvature, learning_rate=learning_rate, rotation_parameter=t, continuous_minimum_x=placement)
                        with self.subTest(maximum_curvature=maximum_curvature, learning_rate=learning_rate, t=t, placement=placement):
                            result = analyze_bound_attainment(quadratic, F(12))
                            reference = analyze(quadratic, F(12))
                            self.assertEqual(
                                result.status == "attainable",
                                reference.max_total_error == result.total_error_bound,
                            )

    def test_even_rotated_equality_candidates_have_outward_predecessors(self) -> None:
        for t in (F(1, 2), F(-1, 2)):
            quadratic = model(maximum_curvature=F(3), learning_rate=F(1, 300), rotation_parameter=t)
            result = analyze_bound_attainment(quadratic, F(100_000))
            self.assertEqual({item.status for item in result.vertices}, {"attainable"})
            for item in result.vertices:
                gx, gy = item.gradient
                sx, sy = (1 if gx > 0 else -1), (1 if gy > 0 else -1)
                x, y = item.terminal_candidate
                for start in ((x + sx, y), (x, y + sy)):
                    self.assertEqual(quadratic.rounded_step(start), item.terminal_candidate)
                    self.assertGreater(quadratic.value(start), result.total_error_bound)
                predecessors = nontrivial_predecessors(
                    quadratic, item.terminal_candidate, item.minimum_predecessor_budget
                )
                self.assertEqual(
                    min(map(quadratic.value, predecessors)), item.minimum_predecessor_budget
                )

    def test_bound_attainment_validates_budget(self) -> None:
        with self.assertRaises(ValueError):
            analyze_bound_attainment(model(), F(0))
        with self.assertRaises(TypeError):
            analyze_bound_attainment(model(), 1.0)

    def test_closed_form_attainment_avoids_inverse_cell_resource_limit(self) -> None:
        learning_rate = F(999999, 1000000)
        placement = 1 / (2 * learning_rate)
        quadratic = model(learning_rate=learning_rate, continuous_minimum_x=placement, continuous_minimum_y=placement)
        terminal = F(0), F(0)
        with self.assertRaises(ValueError):
            minimum_predecessor(quadratic, terminal)
        result = analyze_bound_attainment(quadratic, F(4))
        self.assertEqual(result.status, "attainable")
        expected = orientation_aware_bound(quadratic) + placement + F(1, 2)
        self.assertEqual(result.minimum_attainment_budget, expected)
        vertex = next(item for item in result.vertices if item.status == "attainable")
        self.assertEqual(quadratic.rounded_step(vertex.predecessor), terminal)
        self.assertEqual(quadratic.value(vertex.predecessor), expected)

    def test_closed_form_attainment_budget_matches_slice_minima(self) -> None:
        checked = 0
        for minimum_curvature, maximum_curvature in ((F(1), F(1)), (F(1), F(3)), (F(2), F(7))):
            for t in (F(0), F(1, 3), F(1, 2), F(-1, 2), F(2)):
                for grid_spacing in (F(1), F(1, 16)):
                    denominator = (t.numerator**2 + t.denominator**2)**2
                    learning_rate = 1 / (4 * minimum_curvature * maximum_curvature * denominator)
                    quadratic = model(minimum_curvature=minimum_curvature, maximum_curvature=maximum_curvature, learning_rate=learning_rate, grid_spacing=grid_spacing, rotation_parameter=t)
                    c, s = quadratic.cosine, quadratic.sine
                    hxx, hyy = minimum_curvature*c*c+maximum_curvature*s*s, minimum_curvature*s*s+maximum_curvature*c*c
                    expected = (
                        orientation_aware_bound(quadratic)
                        + grid_spacing**2 / (2 * learning_rate) + grid_spacing**2 * min(hxx, hyy) / 2
                    )
                    with self.subTest(minimum_curvature=minimum_curvature, maximum_curvature=maximum_curvature, t=t, grid_spacing=grid_spacing):
                        result = analyze_bound_attainment(quadratic, 2 * expected)
                        self.assertEqual(result.minimum_attainment_budget, expected)
                        for item in result.vertices:
                            self.assertEqual(item.status, "attainable")
                            reference = minimum_predecessor(quadratic, item.terminal_candidate)
                            self.assertEqual(quadratic.value(reference), expected)
                            self.assertEqual(quadratic.value(item.predecessor), expected)
                            self.assertEqual(
                                quadratic.rounded_step(item.predecessor), item.terminal_candidate
                            )
                            checked += 1
        self.assertGreaterEqual(checked, 60)

    def test_complete_cheapest_predecessor_sets_match_full_cell_enumeration(self) -> None:
        quadratics = (
            model(learning_rate=F(1, 4)),
            model(learning_rate=F(1, 4), grid_spacing=F(1, 16), rotation_parameter=F(-1, 2)),
            model(maximum_curvature=F(3), learning_rate=F(1, 300), rotation_parameter=F(1, 2)),
            model(maximum_curvature=F(3), learning_rate=F(1, 300), rotation_parameter=F(-1, 2)),
            model(maximum_curvature=F(3), learning_rate=F(1, 22), continuous_minimum_x=F(13, 75), continuous_minimum_y=F(3, 25),
                  rotation_parameter=F(1, 2)),
        )
        for quadratic in quadratics:
            c, s = quadratic.cosine, quadratic.sine
            hxx = quadratic.minimum_curvature*c*c + quadratic.maximum_curvature*s*s
            hyy = quadratic.minimum_curvature*s*s + quadratic.maximum_curvature*c*c
            result = analyze_bound_attainment(quadratic, F(100_000))
            for item in result.vertices:
                if item.minimum_predecessor_budget is None:
                    continue
                with self.subTest(model=quadratic, terminal=item.terminal_candidate):
                    x, y = item.terminal_candidate
                    gx, gy = item.gradient
                    sx, sy = (1 if gx > 0 else -1), (1 if gy > 0 else -1)
                    expected = set()
                    if hxx <= hyy:
                        expected.add((x + sx*quadratic.grid_spacing, y))
                    if hyy <= hxx:
                        expected.add((x, y + sy*quadratic.grid_spacing))
                    actual = set(nontrivial_predecessors(
                        quadratic, item.terminal_candidate, item.minimum_predecessor_budget
                    ))
                    self.assertEqual(actual, expected)
                    self.assertTrue(actual)
                    self.assertEqual(
                        {quadratic.value(start) for start in actual},
                        {item.minimum_predecessor_budget},
                    )

    def test_feasible_mixed_sign_predecessor_is_strictly_more_expensive(self) -> None:
        quadratic = model(
            minimum_curvature=F(2), maximum_curvature=F(3), learning_rate=F(3, 10), rotation_parameter=F(1, 2),
            continuous_minimum_x=F(71, 90), continuous_minimum_y=F(13, 15),
        )
        terminal = F(0), F(0)
        mixed_start = F(-3), F(1)
        result = analyze_bound_attainment(quadratic, F(100))
        vertex = next(item for item in result.vertices if item.terminal_candidate == terminal)
        self.assertEqual(quadratic.rounded_step(mixed_start), terminal)
        self.assertGreater(
            quadratic.value(mixed_start), vertex.minimum_predecessor_budget
        )
        predecessors = set(nontrivial_predecessors(
            quadratic, terminal, vertex.minimum_predecessor_budget
        ))
        self.assertEqual(predecessors, {(F(0), F(-1))})
        self.assertNotIn(mixed_start, predecessors)

    def test_rotated_slice_thresholds_and_maxima_match_independent_enumeration(self) -> None:
        for maximum_curvature in (F(1), F(3)):
            for rate in (F(1, 4), F(1, 2), F(9, 10)):
                for t in (F(0), F(1, 2), F(-1, 2), F(1)):
                    quadratic = model(
                        maximum_curvature=maximum_curvature, learning_rate=rate/maximum_curvature, continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2), rotation_parameter=t
                    )
                    budget = F(8)
                    with self.subTest(maximum_curvature=maximum_curvature, rate=rate, t=t):
                        result = analyze_rotated(quadratic, budget)
                        reference = analyze(quadratic, budget)
                        self.assertEqual(result.status, reference.status)
                        self.assertEqual(result.max_algorithmic_error, reference.max_algorithmic_error)
                        self.assertEqual(result.max_total_error, reference.max_total_error)
                        self.assertEqual(
                            {item.terminal for item in result.terminals if item.reachable},
                            {item.terminal for item in reference.reachability_certificates
                             if item.nontrivial_predecessors},
                        )
                        for item in result.terminals:
                            threshold = item.minimum_predecessor_budget
                            if threshold is None:
                                self.assertFalse(
                                    nontrivial_predecessors(quadratic, item.terminal, budget)
                                )
                                continue
                            self.assertIsNotNone(item.predecessor)
                            self.assertEqual(
                                quadratic.rounded_step(item.predecessor), item.terminal
                            )
                            predecessors = nontrivial_predecessors(
                                quadratic, item.terminal, threshold
                            )
                            self.assertTrue(predecessors)
                            self.assertEqual(
                                min(map(quadratic.value, predecessors)), threshold
                            )
                            self.assertFalse(nontrivial_predecessors(
                                quadratic, item.terminal, threshold / 2
                            ))
                        self.assertLessEqual(
                            result.orientation_aware_total_error_bound,
                            result.orientation_independent_total_error_bound,
                        )
                        if result.attaining_start is not None:
                            self.assertNotEqual(result.attaining_start, result.worst_terminal)
                            self.assertLessEqual(quadratic.value(result.attaining_start), budget)
                            self.assertEqual(
                                quadratic.rounded_step(result.attaining_start), result.worst_terminal
                            )

    def test_orientation_bound_is_attained_by_a_rotated_nontrivial_trajectory(self) -> None:
        quadratic = model(
            maximum_curvature=F(3), learning_rate=F(1, 22), continuous_minimum_x=F(13, 75), continuous_minimum_y=F(3, 25), rotation_parameter=F(1, 2)
        )
        terminal = F(10), F(12)
        start = F(11), F(12)
        self.assertEqual(quadratic.rounded_step(terminal), terminal)
        self.assertEqual(quadratic.rounded_step(start), terminal)
        bound = orientation_aware_bound(quadratic)
        self.assertEqual(quadratic.value(terminal), bound)
        self.assertLess(bound, quadratic.grid_spacing**2 / (4 * quadratic.minimum_curvature * quadratic.learning_rate**2))
        result = analyze_rotated(quadratic, quadratic.value(start))
        self.assertEqual(result.max_total_error, bound)
        self.assertEqual(result.max_algorithmic_error, bound - result.representation_error)

    def test_slice_search_parity_and_no_nonself_predecessors(self) -> None:
        quadratic = model(learning_rate=F(1, 4))
        self.assertIsNone(minimum_predecessor(quadratic, (F(0), F(0))))
        quadratic = model(learning_rate=F(1, 2))
        predecessor = minimum_predecessor(quadratic, (F(0), F(0)))
        self.assertEqual(quadratic.value(predecessor), F(1, 2))
        quadratic = model(learning_rate=F(2, 3), continuous_minimum_x=F(3, 4))
        predecessor = minimum_predecessor(quadratic, (F(1), F(0)))
        self.assertEqual(predecessor, (F(1), F(-1)))
        self.assertEqual(quadratic.value(predecessor), F(17, 32))
        self.assertNotEqual(quadratic.rounded_step((F(0), F(0))), (F(1), F(0)))

    def test_rotated_empty_cases_and_validation(self) -> None:
        quadratic = model(rotation_parameter=F(1, 2), continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2))
        result = analyze_rotated(quadratic, F(1, 100))
        self.assertEqual(result.status, "empty_allowed_start_set")
        self.assertIsNone(result.max_algorithmic_error)
        self.assertIsNone(result.attaining_start)
        with self.assertRaises(ValueError):
            analyze_rotated(quadratic, F(0))
        with self.assertRaises(TypeError):
            analyze_rotated(quadratic, 0.5)
        with self.assertRaises(ValueError):
            minimum_predecessor(quadratic, (F(1, 2), F(0)))
        with self.assertRaises(ValueError):
            minimum_predecessor(quadratic, (F(100), F(0)))
        with self.assertRaises(ValueError):
            analyze_rotated(model(learning_rate=F(1, 1000)), F(8))
        with self.assertRaises(ValueError):
            minimum_predecessor(model(learning_rate=F(999999, 1000000)), (F(0), F(0)))

    def test_diagonal_characterization_matches_enumeration_and_budget_thresholds(self) -> None:
        for maximum_curvature in (F(1), F(3)):
            for rate in (F(1, 4), F(1, 2), F(9, 10)):
                for placement in (F(0), F(1, 3), F(1, 2)):
                    quadratic = model(maximum_curvature=maximum_curvature, learning_rate=rate/maximum_curvature, continuous_minimum_x=placement, continuous_minimum_y=F(1, 2))
                    for budget in (F(1, 10), F(1), F(8)):
                        with self.subTest(maximum_curvature=maximum_curvature, rate=rate, placement=placement, budget=budget):
                            analytical = analyze_diagonal(quadratic, budget)
                            reference = analyze(quadratic, budget)
                            self.assertEqual(analytical.status, reference.status)
                            self.assertEqual(
                                analytical.max_algorithmic_error, reference.max_algorithmic_error
                            )
                            self.assertEqual(
                                {item.terminal for item in analytical.terminals if item.reachable},
                                {item.terminal for item in reference.reachability_certificates
                                 if item.nontrivial_predecessors},
                            )
                            if analytical.attaining_start is not None:
                                self.assertNotEqual(
                                    analytical.attaining_start, analytical.worst_terminal
                                )
                                self.assertEqual(
                                    quadratic.rounded_step(analytical.attaining_start),
                                    analytical.worst_terminal,
                                )
                                self.assertLessEqual(
                                    quadratic.value(analytical.attaining_start), budget
                                )

    def test_diagonal_threshold_is_exact_and_inclusive(self) -> None:
        quadratic = model()
        result = analyze_diagonal(quadratic, F(8))
        for item in result.terminals:
            threshold = item.minimum_predecessor_budget
            if threshold is None:
                continue
            self.assertEqual(quadratic.rounded_step(item.predecessor), item.terminal)
            at_threshold = nontrivial_predecessors(quadratic, item.terminal, threshold)
            self.assertTrue(at_threshold)
            self.assertFalse(
                nontrivial_predecessors(
                    quadratic, item.terminal, threshold - F(1, 1000)
                )
            )

    def test_diagonal_rejects_rotation_and_invalid_budget(self) -> None:
        with self.assertRaises(ValueError):
            analyze_diagonal(model(rotation_parameter=F(1, 2)), F(8))
        with self.assertRaises(ValueError):
            analyze_diagonal(model(), F(0))
        with self.assertRaises(TypeError):
            analyze_diagonal(model(), 1.0)

    def test_inverse_cells_match_forward_predecessors_for_rotated_models(self) -> None:
        for t in (F(0), F(1, 2), F(-1, 2)):
            quadratic = model(
                maximum_curvature=F(10), learning_rate=F(1, 20), continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2), rotation_parameter=t
            )
            states = sublevel_points(quadratic, F(8))
            for terminal in states:
                if quadratic.rounded_step(terminal) != terminal:
                    continue
                expected = {
                    start for start in states
                    if start != terminal and quadratic.rounded_step(start) == terminal
                }
                self.assertEqual(
                    set(nontrivial_predecessors(quadratic, terminal, F(8))), expected
                )

    def test_inverse_cell_halfway_boundaries_obey_terminal_parity(self) -> None:
        quadratic = model(learning_rate=F(1, 2))
        self.assertEqual(
            set(nontrivial_predecessors(quadratic, (F(0), F(0)), F(1, 2))),
            {(F(-1), F(0)), (F(1), F(0)), (F(0), F(-1)), (F(0), F(1))},
        )
        quadratic = model(learning_rate=F(2, 3), continuous_minimum_x=F(3, 4))
        self.assertEqual(
            set(nontrivial_predecessors(quadratic, (F(1), F(0)), F(8))),
            {(F(1), F(-1)), (F(1), F(1)),
             (F(2), F(-1)), (F(2), F(0)), (F(2), F(1))},
        )

    def test_predecessor_validation_and_search_limit(self) -> None:
        with self.assertRaises(ValueError):
            nontrivial_predecessors(model(), (F(1, 2), F(0)), F(8))
        with self.assertRaises(ValueError):
            nontrivial_predecessors(model(), (F(4), F(0)), F(8))
        with self.assertRaises(ValueError):
            nontrivial_predecessors(model(), (F(0), F(0)), F(0))
        with self.assertRaises(ValueError):
            nontrivial_predecessors(
                model(learning_rate=F(999, 1000)), (F(0), F(0)), F(8)
            )

    def test_reachable_worst_error_requires_nonzero_updates(self) -> None:
        quadratic = model()
        result = analyze(quadratic, F(8))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.max_algorithmic_error, F(1))
        self.assertGreater(result.worst_update_count, 0)
        self.assertNotEqual(result.worst_start, result.worst_terminal)
        self.assertEqual(result.worst_trace[0], result.worst_start)
        self.assertEqual(result.worst_trace[-1], result.worst_terminal)
        self.assertEqual(
            quadratic.rounded_step(result.worst_terminal), result.worst_terminal
        )
        certificate = next(
            item for item in result.reachability_certificates
            if item.terminal == result.worst_terminal
        )
        self.assertTrue(certificate.nontrivial_predecessors)
        for current, following in zip(result.worst_trace, result.worst_trace[1:]):
            self.assertEqual(quadratic.rounded_step(current), following)
            self.assertLess(quadratic.value(following), quadratic.value(current))
        exact = result.worst_start
        for _ in range(result.worst_update_count):
            exact = quadratic.exact_step(exact)
        self.assertEqual(result.exact_baseline_point, exact)

    def test_error_decomposition_and_enumerated_worst_case(self) -> None:
        quadratic = model(continuous_minimum_x=F(1, 3), continuous_minimum_y=F(1, 2))
        result = analyze(quadratic, F(8))
        self.assertGreater(result.representation_error, 0)
        self.assertEqual(
            result.max_total_error,
            result.representation_error + result.max_algorithmic_error,
        )
        terminal_values = []
        for start in sublevel_points(quadratic, F(8)):
            if quadratic.rounded_step(start) == start:
                continue
            seen = set()
            point = start
            while quadratic.rounded_step(point) != point:
                self.assertNotIn(point, seen)
                seen.add(point)
                point = quadratic.rounded_step(point)
            terminal_values.append(quadratic.value(point))
        self.assertEqual(result.max_total_error, max(terminal_values))

    def test_empty_allowed_set_is_reported_without_success_shaped_errors(self) -> None:
        result = analyze(model(), F(1, 2))
        self.assertEqual(result.status, "empty_allowed_start_set")
        self.assertEqual(result.allowed_start_count, 0)
        self.assertIsNone(result.max_algorithmic_error)
        self.assertIsNone(result.worst_update_count)
        self.assertEqual(result.worst_trace, ())
        below_grid_minimum = analyze(model(continuous_minimum_x=F(1, 2), continuous_minimum_y=F(1, 2)), F(1, 10))
        self.assertEqual(below_grid_minimum.state_count, 0)
        self.assertEqual(below_grid_minimum.representation_error, F(1, 4))

    def test_invalid_initial_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze(model(), F(0))
        with self.assertRaises(TypeError):
            analyze(model(), 0.5)


if __name__ == "__main__":
    unittest.main()
