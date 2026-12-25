"""Exact n-dimensional rounded quadratic trajectories and signable attainment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from exact_linalg import Matrix, Vector, inverse, matvec, positive_definite
from quadratic_2d import MAX_CANDIDATE_POINTS, fraction_argument, json_fraction, round_to_grid


def _vector(point: Vector, dimension: int) -> None:
    if len(point) != dimension:
        raise ValueError(f"Expected a vector of dimension {dimension}.")
    if not isinstance(point, tuple) or any(not isinstance(x, F) for x in point):
        raise TypeError("Vectors must be tuples of Fractions, not floats.")


def _budget(budget: F) -> None:
    if not isinstance(budget, F):
        raise TypeError("Initial budget must be a Fraction.")
    if budget <= 0:
        raise ValueError("Initial budget must be positive.")


@dataclass(frozen=True)
class QuadraticND:
    hessian: Matrix
    continuous_minimum: Vector
    learning_rate: F
    grid_spacing: F

    def __post_init__(self) -> None:
        n = len(self.hessian)
        if n == 0 or any(len(row) != n for row in self.hessian):
            raise ValueError("Hessian must be nonempty and square.")
        if (
            not isinstance(self.hessian, tuple)
            or any(not isinstance(row, tuple) for row in self.hessian)
            or any(not isinstance(x, F) for row in self.hessian for x in row)
        ):
            raise TypeError("Hessian must be a tuple of Fraction rows.")
        _vector(self.continuous_minimum, n)
        if not isinstance(self.learning_rate, F) or not isinstance(self.grid_spacing, F):
            raise TypeError("Learning rate and grid spacing must be Fractions.")
        if not positive_definite(self.hessian):
            raise ValueError("Hessian must be symmetric positive definite.")
        if self.grid_spacing <= 0:
            raise ValueError("Grid spacing must be positive.")
        transition = tuple(
            tuple(F(i == j) - self.learning_rate * self.hessian[i][j] for j in range(n))
            for i in range(n)
        )
        if self.learning_rate <= 0 or not positive_definite(transition):
            raise ValueError("Learning rate must satisfy 0 < learning_rate < 1/lambda_max(H).")

    def gradient(self, point: Vector) -> Vector:
        _vector(point, len(self.hessian))
        return matvec(self.hessian, tuple(x - h for x, h in zip(point, self.continuous_minimum)))

    def value(self, point: Vector) -> F:
        gradient = self.gradient(point)
        return sum((g * (x - h) for g, x, h in zip(gradient, point, self.continuous_minimum)), F(0)) / 2

    def exact_step(self, point: Vector) -> Vector:
        return tuple(x - self.learning_rate * g for x, g in zip(point, self.gradient(point)))

    def rounded_step(self, point: Vector) -> Vector:
        return tuple(round_to_grid(x, self.grid_spacing) for x in self.exact_step(point))


@dataclass(frozen=True)
class Trajectory:
    study_kind: str
    status: str
    model: QuadraticND
    initial_error_budget: F
    starting_point: Vector
    terminal: Vector
    trace: tuple[Vector, ...]
    objective_values: tuple[F, ...]
    update_count: int
    total_stopping_error: F


def run_trajectory(
    model: QuadraticND, start: Vector, initial_error_budget: F, max_updates: int = 10_000,
) -> Trajectory:
    """Follow one start, not all starts in a budget sublevel set."""
    _budget(initial_error_budget)
    _vector(start, len(model.hessian))
    if any((x / model.grid_spacing).denominator != 1 for x in start):
        raise ValueError("Starting point must be on the grid.")
    if not isinstance(max_updates, int) or isinstance(max_updates, bool) or max_updates <= 0:
        raise ValueError("Maximum updates must be a positive integer.")
    initial_value = model.value(start)
    if initial_value > initial_error_budget:
        raise ValueError("Starting objective exceeds the initial budget.")
    trace, values = [start], [initial_value]
    while True:
        target = model.rounded_step(trace[-1])
        if target == trace[-1]:
            break
        if len(trace) - 1 >= max_updates:
            raise ValueError(f"Trajectory exceeded the update limit of {max_updates}; no terminal certified.")
        objective = model.value(target)
        if objective >= values[-1]:
            raise RuntimeError("A nonzero rounded update did not strictly decrease the objective.")
        trace.append(target)
        values.append(objective)
    return Trajectory(
        "exact_nd_single_trajectory",
        "completed" if len(trace) > 1 else "excluded_fixed_start",
        model, initial_error_budget, start, trace[-1], tuple(trace), tuple(values),
        len(trace) - 1, values[-1],
    )


def _signing_components(hessian: Matrix) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    n = len(hessian)
    signs = [0] * n
    components: list[tuple[int, ...]] = []
    for root in range(n):
        if signs[root]:
            continue
        signs[root] = 1
        pending, component = [root], []
        while pending:
            i = pending.pop()
            component.append(i)
            for j, entry in enumerate(hessian[i]):
                if j == i or entry == 0:
                    continue
                required = signs[i] * (-1 if entry > 0 else 1)
                if signs[j] == 0:
                    signs[j] = required
                    pending.append(j)
                elif signs[j] != required:
                    raise ValueError(
                        "Hessian fails the sign condition; the nD closed-form attainment theorem does not apply."
                    )
        components.append(tuple(component))
    return tuple(signs), tuple(components)


@dataclass(frozen=True)
class AttainmentVertex:
    gradient: Vector
    terminal_candidate: Vector
    status: str
    minimum_predecessor_budget: F | None
    predecessors: tuple[Vector, ...]


@dataclass(frozen=True)
class Attainment:
    study_kind: str
    status: str
    model: QuadraticND
    initial_error_budget: F
    total_error_bound: F
    minimum_attainment_budget: F | None
    vertices: tuple[AttainmentVertex, ...]
    cheapest_attaining_starts: tuple[Vector, ...]


def analyze_attainment(model: QuadraticND, initial_error_budget: F) -> Attainment:
    """Apply the sign-conditioned theorem; never enumerate all budget starts."""
    _budget(initial_error_budget)
    signing, components = _signing_components(model.hessian)
    count = 1 << len(components)
    if count > MAX_CANDIDATE_POINTS:
        raise ValueError(
            f"Attainment analysis needs {count} equality candidates; limit is {MAX_CANDIDATE_POINTS}."
        )
    inv = inverse(model.hessian)
    r = model.grid_spacing / (2 * model.learning_rate)
    bound = model.grid_spacing**2 * sum((abs(x) for row in inv for x in row), F(0)) / (
        8 * model.learning_rate**2
    )
    diagonal = min(model.hessian[i][i] for i in range(len(model.hessian)))
    critical = bound + model.grid_spacing**2 / (2 * model.learning_rate) + model.grid_spacing**2 * diagonal / 2
    vertices: list[AttainmentVertex] = []
    for flips in product((-1, 1), repeat=len(components)):
        signs = list(signing)
        for component, flip in zip(components, flips):
            for i in component:
                signs[i] *= flip
        epsilon = tuple(F(s) for s in signs)
        gradient = tuple(r * s for s in epsilon)
        terminal = tuple(h + offset for h, offset in zip(model.continuous_minimum, matvec(inv, gradient)))
        indices = tuple(x / model.grid_spacing for x in terminal)
        predecessors: tuple[Vector, ...] = ()
        threshold: F | None = None
        if any(index.denominator != 1 for index in indices):
            status = "not_on_grid"
        elif any(int(index) % 2 != 0 for index in indices):
            status = "halfway_parity_failure"
        else:
            predecessors = tuple(
                tuple(x + (model.grid_spacing * epsilon[j] if i == j else F(0))
                      for j, x in enumerate(terminal))
                for i in range(len(model.hessian)) if model.hessian[i][i] == diagonal
            )
            threshold = critical
            if (
                model.rounded_step(terminal) != terminal or model.value(terminal) != bound
                or any(model.rounded_step(p) != terminal or model.value(p) != critical for p in predecessors)
            ):
                raise RuntimeError("The nD closed-form attainment certificate failed.")
            status = "attainable" if critical <= initial_error_budget else "insufficient_budget"
        vertices.append(AttainmentVertex(gradient, terminal, status, threshold, predecessors))
    eligible = any(v.minimum_predecessor_budget is not None for v in vertices)
    status = (
        "unattainable_for_model" if not eligible
        else "attainable" if critical <= initial_error_budget else "insufficient_budget"
    )
    starts = tuple(sorted({p for v in vertices if v.status == "attainable" for p in v.predecessors}))
    return Attainment(
        "sign_conditioned_nd_bound_attainment_novelty_unverified", status, model,
        initial_error_budget, bound, critical if eligible else None, tuple(vertices), starts,
    )


def _exact_number(value: object) -> F:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("Model numbers must be JSON integers or rational strings, not floats or booleans.")
    try:
        return F(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Invalid rational model number: {value!r}.") from error


def load_model(path: Path) -> QuadraticND:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {"hessian", "continuous_minimum", "learning_rate", "grid_spacing"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError(f"Model JSON must contain exactly these fields: {', '.join(sorted(required))}.")
    matrix, minimum = data["hessian"], data["continuous_minimum"]
    if (
        not isinstance(matrix, list) or any(not isinstance(row, list) for row in matrix)
        or not isinstance(minimum, list)
    ):
        raise ValueError("Hessian must be a JSON array of rows and continuous_minimum an array.")
    return QuadraticND(
        tuple(tuple(_exact_number(x) for x in row) for row in matrix),
        tuple(_exact_number(x) for x in minimum),
        _exact_number(data["learning_rate"]), _exact_number(data["grid_spacing"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-error-budget", type=fraction_argument, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bound-attainment", action="store_true")
    mode.add_argument("--start", nargs="+", type=fraction_argument)
    parser.add_argument("--max-updates", type=int, default=10_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        model = load_model(args.model)
        result: Attainment | Trajectory
        if args.bound_attainment:
            result = analyze_attainment(model, args.initial_error_budget)
        else:
            result = run_trajectory(model, tuple(args.start), args.initial_error_budget, args.max_updates)
        payload = json.dumps(asdict(result), default=json_fraction, indent=2) + "\n"
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(payload)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(payload, end="")


if __name__ == "__main__":
    main()
