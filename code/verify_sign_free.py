"""Exact finite checks of the sign-free predecessor bound and equality set."""

from fractions import Fraction as F
from itertools import product
import json
import random

from exact_linalg import inverse, matvec
from verify_signable import predecessors, update, value


def main() -> None:
    rng = random.Random(20261223)
    counts = {
        "models": 0,
        "terminals": 0,
        "equal_thresholds": 0,
        "strict_thresholds": 0,
        "no_nonself_predecessors": 0,
        "nonself_predecessors": 0,
        "nonmaximizing_signs": 0,
    }
    for index in range(36):
        n = 2 + index % 3
        factor = tuple(
            tuple(F(rng.randrange(-3, 4), 4) for _ in range(n))
            for _ in range(n)
        )
        hessian = tuple(
            tuple(
                sum((factor[k][i] * factor[k][j] for k in range(n)), F(0))
                + F(i == j)
                for j in range(n)
            )
            for i in range(n)
        )
        row_bound = max(sum((abs(x) for x in row), F(0)) for row in hessian)
        eta = (F(3, 4) if index % 2 else F(1, 3)) / row_bound
        delta = F(1, 2) if index % 2 else F(1)
        inv = inverse(hessian)
        signs = tuple(product((-1, 1), repeat=n))
        sign_costs = {
            epsilon: sum(
                (F(epsilon[i]) * x for i, x in enumerate(matvec(inv, epsilon))),
                F(0),
            )
            for epsilon in signs
        }
        maximum = max(sign_costs.values())
        diagonal = min(hessian[i][i] for i in range(n))
        origin = (F(0),) * n
        counts["models"] += 1
        for epsilon in signs:
            minimum = tuple(-delta * x / (2 * eta) for x in matvec(inv, epsilon))
            if update(hessian, minimum, eta, delta, origin) != origin:
                raise AssertionError("Constructed terminal is not fixed.")
            lower = (
                value(hessian, minimum, origin)
                + delta**2 / (2 * eta)
                + delta**2 * diagonal / 2
            )
            axes = tuple(
                i for i in range(n)
                if hessian[i][i] == diagonal
                and all(
                    epsilon[i] * epsilon[j] * hessian[i][j] <= 0
                    for j in range(n) if j != i
                )
            )
            expected = {
                tuple(delta * epsilon[j] if i == j else F(0) for j in range(n))
                for i in axes
            }
            points = predecessors(hessian, minimum, eta, delta)
            costs = {point: value(hessian, minimum, point) for point in points}
            if any(cost < lower for cost in costs.values()):
                raise AssertionError("A predecessor violates the sign-free lower bound.")
            if not costs:
                if expected:
                    raise AssertionError("A correctly signed axis predecessor was missed.")
                counts["no_nonself_predecessors"] += 1
            else:
                best = min(costs.values())
                if (best == lower) != bool(expected):
                    raise AssertionError("The local equality criterion disagrees with enumeration.")
                if best == lower:
                    actual = {point for point, cost in costs.items() if cost == best}
                    if actual != expected:
                        raise AssertionError("The complete lower-bound equality set is incorrect.")
                    counts["equal_thresholds"] += 1
                else:
                    counts["strict_thresholds"] += 1
            counts["terminals"] += 1
            counts["nonself_predecessors"] += len(points)
            counts["nonmaximizing_signs"] += int(sign_costs[epsilon] != maximum)
    print(json.dumps({
        "seed": 20261223,
        "arithmetic": "exact fractions; complete inverse-cell boxes; actual rounded map",
        **counts,
        "status": "passed",
        "limitations": "Finite checks, not universal proof or independent specialist assessment.",
    }, indent=2))


if __name__ == "__main__":
    main()
