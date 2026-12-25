"""Exact checks of the review draft, using complete inverse-cell boxes."""

from fractions import Fraction as F
from itertools import product
import json
from math import ceil, floor, prod
import random

from exact_linalg import Matrix, Vector, inverse, matvec, positive_definite
from quadratic_nd import QuadraticND, analyze_attainment

MAX_BOX_POINTS = 250_000


def value(matrix: Matrix, minimum: Vector, point: Vector) -> F:
    offset = tuple(x - h for x, h in zip(point, minimum))
    return sum((x * g for x, g in zip(offset, matvec(matrix, offset))), F(0)) / 2


def update(matrix: Matrix, minimum: Vector, eta: F, delta: F, point: Vector) -> Vector:
    gradient = matvec(matrix, tuple(x - h for x, h in zip(point, minimum)))
    return tuple(F(round((x - eta * g) / delta)) * delta for x, g in zip(point, gradient))


def predecessors(matrix: Matrix, minimum: Vector, eta: F, delta: F) -> tuple[Vector, ...]:
    """All nonzero grid predecessors of the even-index terminal at the origin."""
    n = len(matrix)
    transition = tuple(tuple(F(i == j) - eta * matrix[i][j] for j in range(n)) for i in range(n))
    if not positive_definite(matrix) or not positive_definite(transition):
        raise ValueError("H and I-eta*H must be positive definite.")
    transition_inverse = inverse(transition)
    offset = tuple(eta * x for x in matvec(matrix, minimum))
    corners = [
        matvec(transition_inverse, tuple(delta * sign / 2 - h for sign, h in zip(signs, offset)))
        for signs in product((-1, 1), repeat=n)
    ]
    ranges = [
        range(ceil(min(corner[i] for corner in corners) / delta),
              floor(max(corner[i] for corner in corners) / delta) + 1)
        for i in range(n)
    ]
    count = prod(len(indices) for indices in ranges)
    if count > MAX_BOX_POINTS:
        raise ValueError(f"Complete inverse-cell box needs {count} points; cap is {MAX_BOX_POINTS}.")
    origin = (F(0),) * n
    result = []
    for indices in product(*ranges):
        point = tuple(delta * index for index in indices)
        if point != origin and update(matrix, minimum, eta, delta, point) == origin:
            result.append(point)
    return tuple(result)


def equality_cases(matrix: Matrix, eta: F, delta: F) -> tuple[F, tuple[Vector, ...]]:
    inv = inverse(matrix)
    signs = tuple(tuple(F(x) for x in s) for s in product((-1, 1), repeat=len(matrix)))
    costs = {s: sum((x * y for x, y in zip(s, matvec(inv, s))), F(0)) for s in signs}
    maximum = max(costs.values())
    return delta**2 * maximum / (8 * eta**2), tuple(s for s in signs if costs[s] == maximum)


def check_signable(matrix: Matrix, eta: F, delta: F) -> int:
    bound, signs = equality_cases(matrix, eta, delta)
    inv = inverse(matrix)
    absolute_bound = delta**2 * sum((abs(x) for row in inv for x in row), F(0)) / (8 * eta**2)
    if bound != absolute_bound:
        raise AssertionError("Entrywise-absolute bound is not attained.")
    origin = (F(0),) * len(matrix)
    diagonal = min(matrix[i][i] for i in range(len(matrix)))
    threshold = bound + delta**2 / (2 * eta) + delta**2 * diagonal / 2
    for epsilon in signs:
        minimum = tuple(-delta * x / (2 * eta) for x in matvec(inv, epsilon))
        if update(matrix, minimum, eta, delta, origin) != origin:
            raise AssertionError("Constructed terminal is not fixed.")
        points = predecessors(matrix, minimum, eta, delta)
        actual_cost = min(value(matrix, minimum, point) for point in points)
        actual = {point for point in points if value(matrix, minimum, point) == actual_cost}
        expected = {
            tuple(delta * epsilon[j] if i == j else F(0) for j in range(len(matrix)))
            for i in range(len(matrix)) if matrix[i][i] == diagonal
        }
        if actual_cost != threshold or actual != expected:
            raise AssertionError("Threshold or complete minimizing set disagrees with enumeration.")
        result = analyze_attainment(QuadraticND(matrix, minimum, eta, delta), threshold)
        vertex = next(v for v in result.vertices if v.terminal_candidate == origin)
        if (
            result.status != "attainable" or result.total_error_bound != bound
            or result.minimum_attainment_budget != actual_cost
            or set(vertex.predecessors) != actual
        ):
            raise AssertionError("The nD runner disagrees with complete inverse-cell enumeration.")
        signed_transition = tuple(
            tuple(F(i == j) - eta * epsilon[i] * matrix[i][j] * epsilon[j]
                  for j in range(len(matrix))) for i in range(len(matrix))
        )
        margin = min(1 - entry for row in signed_transition for entry in row)
        t = min(delta / (4 * eta), delta * margin / (2 * eta))
        direction = matvec(inv, epsilon)
        start = min(expected)
        for divisor in (1, 10, 100):
            shift = t / divisor
            perturbed = tuple(h + shift * b for h, b in zip(minimum, direction))
            if (
                update(matrix, perturbed, eta, delta, origin) != origin
                or update(matrix, perturbed, eta, delta, start) != origin
                or not value(matrix, perturbed, origin) < bound
                or not value(matrix, perturbed, start) < threshold
            ):
                raise AssertionError("Interior perturbation witness failed.")
    return len(signs)


def main() -> None:
    rng = random.Random(20261222)
    checked_vertices = 0
    for index in range(60):
        n = 3 if index < 40 else 4
        edges = [[F(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i):
                if index % 2 or i == j + 1:
                    edges[i][j] = edges[j][i] = F(rng.randrange(1, 5), 4)
        flip = [rng.choice((-1, 1)) for _ in range(n)]
        matrix = tuple(tuple(
            sum(edges[i], F(0)) + F(rng.randrange(1, 4)) if i == j
            else -edges[i][j] * flip[i] * flip[j]
            for j in range(n)) for i in range(n))
        row_bound = max(sum((abs(x) for x in row), F(0)) for row in matrix)
        eta = F(1, 2) / row_bound
        checked_vertices += check_signable(matrix, eta, F(1 if index % 3 else 1, 1 if index % 3 else 2))
    checked_vertices += check_signable(
        ((F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(2))),
        F(1, 4), F(1),
    )
    h2 = ((F(57, 25), F(-24, 25)), (F(-24, 25), F(43, 25)))
    eta2 = F(32, 99)
    minimum2 = (F(-2211, 1600), F(-2673, 1600))
    points2 = predecessors(h2, minimum2, eta2, F(1))
    outside = tuple(point for point in points2 if any(abs(x) > 15 for x in point))
    if (F(19), F(-13)) not in outside:
        raise AssertionError("Distant inverse-cell predecessor was missed.")
    h3 = ((F(5), F(3, 2), F(1, 3)),
          (F(3, 2), F(5), F(3, 2)),
          (F(1, 3), F(3, 2), F(3, 2)))
    eta3 = F(9, 82)
    bound3, signs3 = equality_cases(h3, eta3, F(1))
    epsilon3 = signs3[0]
    minimum3 = tuple(-x / (2 * eta3) for x in matvec(inverse(h3), epsilon3))
    points3 = predecessors(h3, minimum3, eta3, F(1))
    threshold3 = min(value(h3, minimum3, p) for p in points3)
    proposed3 = bound3 + 1 / (2 * eta3) + min(h3[i][i] for i in range(3)) / 2
    if threshold3 - proposed3 != F(7, 4):
        raise AssertionError("Unrestricted three-dimensional counterexample did not reproduce.")
    print(json.dumps({
        "arithmetic": "exact fractions; complete inverse-cell boxes; actual rounded map",
        "signable_models": 61,
        "checked_equality_vertices": checked_vertices,
        "interior_perturbations_per_vertex": 3,
        "near_singular_nonself_predecessors": len(points2),
        "near_singular_predecessors_outside_window": [[str(x) for x in p] for p in outside],
        "unrestricted_3d_counterexample": {
            "maximizing_sign": [str(x) for x in epsilon3],
            "minimum": [str(x) for x in minimum3],
            "bound": str(bound3),
            "proposed_threshold": str(proposed3),
            "actual_threshold": str(threshold3),
            "excess": str(threshold3 - proposed3),
        },
        "status": "passed",
        "limitations": "Finite examples, not universal proof or independent specialist assessment.",
    }, indent=2))


if __name__ == "__main__":
    main()
