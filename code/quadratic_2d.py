"""Exact, exploratory experiments for rounded quadratic gradient descent."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
import json
from math import ceil, floor, isqrt
from pathlib import Path


Point = tuple[Fraction, Fraction]
MAX_CANDIDATE_POINTS = 250_000


def round_to_grid(value: Fraction, grid_spacing: Fraction) -> Fraction:
    if grid_spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    scaled = value / grid_spacing
    lower = scaled.numerator // scaled.denominator
    remainder = scaled - lower
    if remainder > Fraction(1, 2) or (
        remainder == Fraction(1, 2) and lower % 2 != 0
    ):
        lower += 1
    return lower * grid_spacing


@dataclass(frozen=True)
class Quadratic:
    minimum_curvature: Fraction
    maximum_curvature: Fraction
    learning_rate: Fraction
    grid_spacing: Fraction
    continuous_minimum_x: Fraction
    continuous_minimum_y: Fraction
    rotation_parameter: Fraction

    def __post_init__(self) -> None:
        for field in fields(self):
            if not isinstance(getattr(self, field.name), Fraction):
                raise TypeError(f"{field.name} must be a Fraction, not a float.")
        if not 0 < self.minimum_curvature <= self.maximum_curvature:
            raise ValueError("Curvatures must satisfy 0 < minimum_curvature <= maximum_curvature.")
        if not 0 < self.learning_rate < 1 / self.maximum_curvature:
            raise ValueError("Learning rate must satisfy 0 < learning_rate < 1/maximum_curvature.")
        if self.grid_spacing <= 0:
            raise ValueError("Grid spacing must be positive.")

    @property
    def cosine(self) -> Fraction:
        return (1 - self.rotation_parameter**2) / (1 + self.rotation_parameter**2)

    @property
    def sine(self) -> Fraction:
        return 2 * self.rotation_parameter / (1 + self.rotation_parameter**2)

    def value(self, point: Point) -> Fraction:
        x, y = point[0] - self.continuous_minimum_x, point[1] - self.continuous_minimum_y
        u = self.cosine * x + self.sine * y
        v = -self.sine * x + self.cosine * y
        return (self.minimum_curvature * u**2 + self.maximum_curvature * v**2) / 2

    def gradient(self, point: Point) -> Point:
        x, y = point[0] - self.continuous_minimum_x, point[1] - self.continuous_minimum_y
        c, s = self.cosine, self.sine
        u, v = c * x + s * y, -s * x + c * y
        return self.minimum_curvature * u * c - self.maximum_curvature * v * s, self.minimum_curvature * u * s + self.maximum_curvature * v * c

    def exact_step(self, point: Point) -> Point:
        gx, gy = self.gradient(point)
        return point[0] - self.learning_rate * gx, point[1] - self.learning_rate * gy

    def rounded_step(self, point: Point) -> Point:
        x, y = self.exact_step(point)
        return round_to_grid(x, self.grid_spacing), round_to_grid(y, self.grid_spacing)


def sublevel_points(model: Quadratic, budget: Fraction) -> tuple[Point, ...]:
    """Enumerate every grid point with f <= budget using a certified outer box."""
    if budget < 0:
        raise ValueError("Sublevel budget must be nonnegative.")
    radius_squared = 2 * budget / (model.minimum_curvature * model.grid_spacing**2)
    radius = isqrt(radius_squared.numerator // radius_squared.denominator) + 1
    centers = (
        model.continuous_minimum_x // model.grid_spacing,
        model.continuous_minimum_y // model.grid_spacing,
    )
    width = 2 * radius + 3
    if width**2 > MAX_CANDIDATE_POINTS:
        raise ValueError(
            f"Enumeration needs {width**2} candidate points; limit is "
            f"{MAX_CANDIDATE_POINTS}. Reduce the budget or use a coarser grid."
        )
    points: list[Point] = []
    for i in range(centers[0] - radius - 1, centers[0] + radius + 2):
        for j in range(centers[1] - radius - 1, centers[1] + radius + 2):
            point = i * model.grid_spacing, j * model.grid_spacing
            if model.value(point) <= budget:
                points.append(point)
    return tuple(points)


@dataclass(frozen=True)
class GridMinimum:
    value: Fraction
    points: tuple[Point, ...]
    certificate_budget: Fraction


def grid_minimum(model: Quadratic) -> GridMinimum:
    nearest = round_to_grid(model.continuous_minimum_x, model.grid_spacing), round_to_grid(model.continuous_minimum_y, model.grid_spacing)
    budget = model.value(nearest)
    candidates = sublevel_points(model, budget)
    best = min(model.value(point) for point in candidates)
    return GridMinimum(
        best,
        tuple(point for point in candidates if model.value(point) == best),
        budget,
    )


@dataclass(frozen=True)
class ReachabilityCertificate:
    terminal: Point
    nontrivial_predecessors: tuple[Point, ...]


@dataclass(frozen=True)
class DiagonalTerminal:
    terminal: Point
    minimum_predecessor_budget: Fraction | None
    predecessor: Point | None
    reachable: bool


@dataclass(frozen=True)
class DiagonalAnalysis:
    study_kind: str
    status: str
    model: Quadratic
    initial_error_budget: Fraction
    terminals: tuple[DiagonalTerminal, ...]
    representation_error: Fraction
    max_algorithmic_error: Fraction | None
    worst_terminal: Point | None
    attaining_start: Point | None


def _axis_fixed_indices(rate: Fraction, placement: Fraction) -> tuple[int, ...]:
    radius = 1 / (2 * rate)
    low, high = placement - radius, placement + radius
    if floor(high) - ceil(low) + 1 > MAX_CANDIDATE_POINTS:
        raise ValueError("Too many axis fixed points; increase the learning rate.")
    return tuple(
        k for k in range(ceil(low), floor(high) + 1)
        if abs(rate * (k - placement)) < Fraction(1, 2) or k % 2 == 0
    )


def _axis_predecessor_minima(
    k: int, rate: Fraction, placement: Fraction
) -> tuple[int, int | None]:
    alpha = 1 - rate
    low = (k - Fraction(1, 2) - rate * placement) / alpha
    high = (k + Fraction(1, 2) - rate * placement) / alpha
    if k % 2 == 0:
        lower, upper = ceil(low), floor(high)
    else:
        lower, upper = floor(low) + 1, ceil(high) - 1
    candidates = {
        max(lower, min(upper, floor(placement))),
        max(lower, min(upper, ceil(placement))),
        k - 1,
        k + 1,
        lower,
        upper,
    }
    valid = tuple(sorted(i for i in candidates if lower <= i <= upper))
    best = min(valid, key=lambda i: (i - placement)**2)
    changed = tuple(i for i in valid if i != k)
    return best, min(changed, key=lambda i: (i - placement)**2) if changed else None


def analyze_diagonal(model: Quadratic, initial_error_budget: Fraction) -> DiagonalAnalysis:
    """Exact separable characterization, without enumerating starts or trajectories."""
    if model.rotation_parameter != 0:
        raise ValueError("Diagonal analysis currently requires rotation_parameter=0.")
    if not isinstance(initial_error_budget, Fraction):
        raise TypeError("Initial budget must be a Fraction.")
    if initial_error_budget <= 0:
        raise ValueError("Initial budget must be positive.")
    r, s = model.continuous_minimum_x / model.grid_spacing, model.continuous_minimum_y / model.grid_spacing
    xs = _axis_fixed_indices(model.learning_rate * model.minimum_curvature, r)
    ys = _axis_fixed_indices(model.learning_rate * model.maximum_curvature, s)
    if len(xs) * len(ys) > MAX_CANDIDATE_POINTS:
        raise ValueError("Too many terminal pairs; increase the learning rate.")
    x_minima = {k: _axis_predecessor_minima(k, model.learning_rate * model.minimum_curvature, r) for k in xs}
    y_minima = {k: _axis_predecessor_minima(k, model.learning_rate * model.maximum_curvature, s) for k in ys}
    terminals: list[DiagonalTerminal] = []
    for i in xs:
        for j in ys:
            best_x, changed_x = x_minima[i]
            best_y, changed_y = y_minima[j]
            candidates: list[Point] = []
            if changed_x is not None:
                candidates.append((changed_x * model.grid_spacing, best_y * model.grid_spacing))
            if changed_y is not None:
                candidates.append((best_x * model.grid_spacing, changed_y * model.grid_spacing))
            predecessor = min(candidates, key=model.value) if candidates else None
            threshold = model.value(predecessor) if predecessor is not None else None
            terminals.append(DiagonalTerminal(
                (i * model.grid_spacing, j * model.grid_spacing),
                threshold,
                predecessor,
                threshold is not None and threshold <= initial_error_budget,
            ))
    nearest = round_to_grid(model.continuous_minimum_x, model.grid_spacing), round_to_grid(model.continuous_minimum_y, model.grid_spacing)
    representation = model.value(nearest)
    reachable = tuple(item for item in terminals if item.reachable)
    worst = max(reachable, key=lambda item: model.value(item.terminal)) if reachable else None
    return DiagonalAnalysis(
        "analytical_diagonal_characterization_novelty_unverified",
        "completed" if worst is not None else "empty_allowed_start_set",
        model,
        initial_error_budget,
        tuple(terminals),
        representation,
        model.value(worst.terminal) - representation if worst is not None else None,
        worst.terminal if worst is not None else None,
        worst.predecessor if worst is not None else None,
    )


def _curvature_entries(model: Quadratic) -> tuple[Fraction, Fraction, Fraction]:
    c, s = model.cosine, model.sine
    return (
        model.minimum_curvature * c**2 + model.maximum_curvature * s**2,
        (model.minimum_curvature - model.maximum_curvature) * c * s,
        model.minimum_curvature * s**2 + model.maximum_curvature * c**2,
    )


def _inverse_cell_geometry(model: Quadratic, terminal: Point) -> tuple[Point, Point]:
    hxx, hxy, hyy = _curvature_entries(model)
    axx, axy, ayy = 1 - model.learning_rate * hxx, -model.learning_rate * hxy, 1 - model.learning_rate * hyy
    determinant = axx * ayy - axy**2
    invxx, invxy, invyy = ayy / determinant, -axy / determinant, axx / determinant
    dx, dy = terminal[0] - model.continuous_minimum_x, terminal[1] - model.continuous_minimum_y
    return (
        (model.continuous_minimum_x + invxx * dx + invxy * dy, model.continuous_minimum_y + invxy * dx + invyy * dy),
        (model.grid_spacing * (abs(invxx) + abs(invxy)) / 2,
         model.grid_spacing * (abs(invxy) + abs(invyy)) / 2),
    )


def orientation_aware_bound(model: Quadratic) -> Fraction:
    hxx, hxy, hyy = _curvature_entries(model)
    return model.grid_spacing**2 * (hxx + hyy + 2 * abs(hxy)) / (
        8 * model.learning_rate**2 * model.minimum_curvature * model.maximum_curvature
    )


def _slice_interval(
    slope: Fraction, offset: Fraction, target: Fraction, grid_spacing: Fraction
) -> tuple[int, int] | None:
    """Integer y indices mapping into one parity-sensitive target cell."""
    even = int(target / grid_spacing) % 2 == 0
    if slope == 0:
        raise ValueError("A zero-slope constraint must be checked before slicing.")
    first = (target - grid_spacing / 2 - offset) / (slope * grid_spacing)
    second = (target + grid_spacing / 2 - offset) / (slope * grid_spacing)
    low, high = min(first, second), max(first, second)
    lower = ceil(low) if even else floor(low) + 1
    upper = floor(high) if even else ceil(high) - 1
    return (lower, upper) if lower <= upper else None


def minimum_predecessor(model: Quadratic, terminal: Point) -> Point | None:
    """Minimize f over the non-self inverse-cell lattice points by vertical slices."""
    if any((coordinate / model.grid_spacing).denominator != 1 for coordinate in terminal):
        raise ValueError("Terminal must be a grid point.")
    if model.rounded_step(terminal) != terminal:
        raise ValueError("Terminal must be a fixed point.")
    center, radii = _inverse_cell_geometry(model, terminal)
    lower = ceil((center[0] - radii[0]) / model.grid_spacing)
    upper = floor((center[0] + radii[0]) / model.grid_spacing)
    if upper - lower + 1 > MAX_CANDIDATE_POINTS:
        raise ValueError("Too many inverse-cell slices; use a smaller learning rate.")
    hxx, hxy, hyy = _curvature_entries(model)
    axx, axy, ayy = 1 - model.learning_rate * hxx, -model.learning_rate * hxy, 1 - model.learning_rate * hyy
    best: Point | None = None
    for i in range(lower, upper + 1):
        x = i * model.grid_spacing
        offset_x = model.continuous_minimum_x + axx * (x - model.continuous_minimum_x) - axy * model.continuous_minimum_y
        offset_y = model.continuous_minimum_y + axy * (x - model.continuous_minimum_x) - ayy * model.continuous_minimum_y
        interval_y = _slice_interval(ayy, offset_y, terminal[1], model.grid_spacing)
        if interval_y is None:
            continue
        low, high = interval_y
        if axy == 0:
            if round_to_grid(offset_x, model.grid_spacing) != terminal[0]:
                continue
        else:
            interval_x = _slice_interval(axy, offset_x, terminal[0], model.grid_spacing)
            if interval_x is None:
                continue
            low, high = max(low, interval_x[0]), min(high, interval_x[1])
        if low > high:
            continue
        optimum = (model.continuous_minimum_y - hxy * (x - model.continuous_minimum_x) / hyy) / model.grid_spacing
        candidates = {
            max(low, min(high, floor(optimum))),
            max(low, min(high, ceil(optimum))),
        }
        if x == terminal[0]:
            terminal_index = int(terminal[1] / model.grid_spacing)
            candidates.update((terminal_index - 1, terminal_index + 1))
        for j in sorted(candidates):
            point = x, j * model.grid_spacing
            if not low <= j <= high or point == terminal:
                continue
            if model.rounded_step(point) != terminal:
                raise RuntimeError("Slice certificate does not map to its terminal.")
            if best is None or model.value(point) < model.value(best):
                best = point
    return best


@dataclass(frozen=True)
class BoundVertex:
    gradient: Point
    terminal_candidate: Point
    status: str
    minimum_predecessor_budget: Fraction | None
    predecessor: Point | None


@dataclass(frozen=True)
class BoundAttainment:
    study_kind: str
    status: str
    model: Quadratic
    initial_error_budget: Fraction
    total_error_bound: Fraction
    minimum_attainment_budget: Fraction | None
    vertices: tuple[BoundVertex, ...]


def analyze_bound_attainment(model: Quadratic, initial_error_budget: Fraction) -> BoundAttainment:
    """Check equality candidates and their exact closed-form predecessor budgets."""
    if not isinstance(initial_error_budget, Fraction):
        raise TypeError("Initial budget must be a Fraction.")
    if initial_error_budget <= 0:
        raise ValueError("Initial budget must be positive.")
    hxx, hxy, hyy = _curvature_entries(model)
    scale = model.grid_spacing / (2 * model.learning_rate)
    bound = orientation_aware_bound(model)
    critical_budget = bound + model.grid_spacing**2 / (2 * model.learning_rate) + (
        model.grid_spacing**2 * min(hxx, hyy) / 2
    )
    vertices: list[BoundVertex] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            if hxy * sx * sy > 0:
                continue
            gx, gy = scale * sx, scale * sy
            terminal = (
                model.continuous_minimum_x + (hyy * gx - hxy * gy) / (model.minimum_curvature * model.maximum_curvature),
                model.continuous_minimum_y + (hxx * gy - hxy * gx) / (model.minimum_curvature * model.maximum_curvature),
            )
            indices = tuple(coordinate / model.grid_spacing for coordinate in terminal)
            predecessor: Point | None = None
            threshold: Fraction | None = None
            if any(index.denominator != 1 for index in indices):
                status = "not_on_grid"
            elif any(int(index) % 2 != 0 for index in indices):
                status = "halfway_parity_failure"
            else:
                predecessor = (
                    (terminal[0] + model.grid_spacing * sx, terminal[1])
                    if hxx <= hyy
                    else (terminal[0], terminal[1] + model.grid_spacing * sy)
                )
                threshold = critical_budget
                if (
                    model.rounded_step(predecessor) != terminal
                    or model.value(predecessor) != threshold
                    or model.value(terminal) != bound
                ):
                    raise RuntimeError("The closed-form attainment certificate failed.")
                status = "attainable" if threshold <= initial_error_budget else "insufficient_budget"
            vertices.append(BoundVertex((gx, gy), terminal, status, threshold, predecessor))
    thresholds = tuple(
        item.minimum_predecessor_budget for item in vertices
        if item.minimum_predecessor_budget is not None
    )
    minimum = min(thresholds) if thresholds else None
    status = (
        "unattainable_for_model" if minimum is None
        else "attainable" if minimum <= initial_error_budget
        else "insufficient_budget"
    )
    return BoundAttainment(
        "closed_form_bound_attainment_novelty_unverified", status, model, initial_error_budget,
        bound, minimum, tuple(vertices),
    )


@dataclass(frozen=True)
class TerminalBudget:
    terminal: Point
    minimum_predecessor_budget: Fraction | None
    predecessor: Point | None
    reachable: bool


@dataclass(frozen=True)
class RotatedAnalysis:
    study_kind: str
    status: str
    model: Quadratic
    initial_error_budget: Fraction
    terminals: tuple[TerminalBudget, ...]
    representation_error: Fraction
    max_algorithmic_error: Fraction | None
    max_total_error: Fraction | None
    worst_terminal: Point | None
    attaining_start: Point | None
    orientation_aware_total_error_bound: Fraction
    orientation_independent_total_error_bound: Fraction


def analyze_rotated(model: Quadratic, initial_error_budget: Fraction) -> RotatedAnalysis:
    if not isinstance(initial_error_budget, Fraction):
        raise TypeError("Initial budget must be a Fraction.")
    if initial_error_budget <= 0:
        raise ValueError("Initial budget must be positive.")
    hxx, hxy, hyy = _curvature_entries(model)
    scale = model.grid_spacing / (2 * model.learning_rate * model.minimum_curvature * model.maximum_curvature)
    rx, ry = scale * (hyy + abs(hxy)), scale * (hxx + abs(hxy))
    xs = range(ceil((model.continuous_minimum_x - rx) / model.grid_spacing), floor((model.continuous_minimum_x + rx) / model.grid_spacing) + 1)
    ys = range(ceil((model.continuous_minimum_y - ry) / model.grid_spacing), floor((model.continuous_minimum_y + ry) / model.grid_spacing) + 1)
    if len(xs) * len(ys) > MAX_CANDIDATE_POINTS:
        raise ValueError("Too many fixed-point box candidates; increase the learning rate.")
    bound = orientation_aware_bound(model)
    terminals: list[TerminalBudget] = []
    for i in xs:
        for j in ys:
            point = i * model.grid_spacing, j * model.grid_spacing
            if model.rounded_step(point) != point:
                continue
            if model.value(point) > bound:
                raise RuntimeError("Fixed point violated the orientation-aware bound.")
            predecessor = minimum_predecessor(model, point)
            threshold = model.value(predecessor) if predecessor is not None else None
            terminals.append(TerminalBudget(
                point, threshold, predecessor,
                threshold is not None and threshold <= initial_error_budget,
            ))
    minimum = grid_minimum(model)
    reachable = tuple(item for item in terminals if item.reachable)
    worst = max(reachable, key=lambda item: model.value(item.terminal)) if reachable else None
    total = model.value(worst.terminal) if worst is not None else None
    return RotatedAnalysis(
        "inverse_cell_slice_characterization_novelty_unverified",
        "completed" if worst is not None else "empty_allowed_start_set",
        model, initial_error_budget, tuple(terminals), minimum.value,
        total - minimum.value if total is not None else None,
        total, worst.terminal if worst is not None else None,
        worst.predecessor if worst is not None else None,
        bound, model.grid_spacing**2 / (4 * model.minimum_curvature * model.learning_rate**2),
    )


def nontrivial_predecessors(
    model: Quadratic, terminal: Point, budget: Fraction
) -> tuple[Point, ...]:
    """Find all budget-feasible predecessors using the inverse rounding cell."""
    if budget <= 0:
        raise ValueError("Predecessor budget must be positive.")
    if any((coordinate / model.grid_spacing).denominator != 1 for coordinate in terminal):
        raise ValueError("Terminal must be a grid point.")
    if model.rounded_step(terminal) != terminal:
        raise ValueError("Terminal must be a fixed point.")
    center, radii = _inverse_cell_geometry(model, terminal)
    ranges: list[range] = []
    for coordinate, radius in zip(center, radii):
        low, high = (coordinate - radius) / model.grid_spacing, (coordinate + radius) / model.grid_spacing
        lower = low.numerator // low.denominator
        upper = -((-high.numerator) // high.denominator)
        ranges.append(range(lower, upper + 1))
    candidate_count = len(ranges[0]) * len(ranges[1])
    if candidate_count > MAX_CANDIDATE_POINTS:
        raise ValueError(
            f"Inverse-cell search needs {candidate_count} candidate points; limit "
            f"is {MAX_CANDIDATE_POINTS}. Use a smaller learning rate."
        )
    closed = tuple(
        int(coordinate / model.grid_spacing) % 2 == 0 for coordinate in terminal
    )
    predecessors: list[Point] = []
    for i in ranges[0]:
        for j in ranges[1]:
            point = i * model.grid_spacing, j * model.grid_spacing
            if point == terminal or model.value(point) > budget:
                continue
            exact = model.exact_step(point)
            inside = True
            for coordinate, target, include_boundary in zip(exact, terminal, closed):
                distance = abs(coordinate - target)
                if distance > model.grid_spacing / 2 or (
                    distance == model.grid_spacing / 2 and not include_boundary
                ):
                    inside = False
                    break
            if inside:
                predecessors.append(point)
    return tuple(predecessors)


@dataclass(frozen=True)
class Experiment:
    study_kind: str
    status: str
    model: Quadratic
    initial_error_budget: Fraction
    grid_minimum: GridMinimum
    state_count: int
    excluded_fixed_start_count: int
    allowed_start_count: int
    reachable_terminal_count: int
    reachability_certificates: tuple[ReachabilityCertificate, ...]
    representation_error: Fraction
    max_algorithmic_error: Fraction | None
    max_total_error: Fraction | None
    max_fixed_point_algorithmic_error: Fraction | None
    orientation_independent_total_error_bound: Fraction
    worst_start: Point | None
    worst_terminal: Point | None
    worst_trace: tuple[Point, ...]
    worst_update_count: int | None
    exact_baseline_point: Point | None
    exact_baseline_total_error: Fraction | None


def analyze(model: Quadratic, initial_error_budget: Fraction) -> Experiment:
    if not isinstance(initial_error_budget, Fraction):
        raise TypeError("Initial budget must be a Fraction.")
    if initial_error_budget <= 0:
        raise ValueError("Initial budget must be positive.")
    minimum = grid_minimum(model)
    states = sublevel_points(model, initial_error_budget)
    values = {point: model.value(point) for point in states}
    transitions = {point: model.rounded_step(point) for point in states}
    fixed = tuple(point for point in states if transitions[point] == point)
    allowed = tuple(point for point in states if transitions[point] != point)
    for point, target in transitions.items():
        if target not in values:
            raise RuntimeError("Rounded update left the certified sublevel set.")
        if point != target and values[target] >= values[point]:
            raise RuntimeError("A nonzero rounded update did not strictly decrease f.")

    terminals = {point: point for point in fixed}
    for start in allowed:
        path: list[Point] = []
        point = start
        while point not in terminals:
            path.append(point)
            point = transitions[point]
        for predecessor in path:
            terminals[predecessor] = terminals[point]
    reachable = {terminals[start] for start in allowed}
    certificates = tuple(
        ReachabilityCertificate(point, nontrivial_predecessors(model, point, initial_error_budget))
        for point in fixed
    )
    certified_reachable = {
        certificate.terminal
        for certificate in certificates
        if certificate.nontrivial_predecessors
    }
    if certified_reachable != reachable:
        raise RuntimeError("Inverse-cell certificates disagree with trajectory reachability.")

    worst_start: Point | None = None
    worst_terminal: Point | None = None
    trace: list[Point] = []
    updates: int | None = None
    exact_point: Point | None = None
    algorithmic: Fraction | None = None
    total: Fraction | None = None
    if allowed:
        worst_start = max(allowed, key=lambda start: values[terminals[start]])
        worst_terminal = terminals[worst_start]
        trace = [worst_start]
        while transitions[trace[-1]] != trace[-1]:
            trace.append(transitions[trace[-1]])
        updates = len(trace) - 1
        exact_point = worst_start
        for _ in range(updates):
            exact_point = model.exact_step(exact_point)
        total = values[worst_terminal]
        algorithmic = total - minimum.value

    bound = model.grid_spacing**2 / (4 * model.minimum_curvature * model.learning_rate**2)
    if any(values[point] > bound for point in fixed):
        raise RuntimeError("A fixed point violated the orientation-independent bound.")
    return Experiment(
        study_kind="exploratory_exact_enumeration",
        status="completed" if allowed else "empty_allowed_start_set",
        model=model,
        initial_error_budget=initial_error_budget,
        grid_minimum=minimum,
        state_count=len(states),
        excluded_fixed_start_count=len(fixed),
        allowed_start_count=len(allowed),
        reachable_terminal_count=len(reachable),
        reachability_certificates=certificates,
        representation_error=minimum.value,
        max_algorithmic_error=algorithmic,
        max_total_error=total,
        max_fixed_point_algorithmic_error=(
            max(values[point] for point in fixed) - minimum.value if fixed else None
        ),
        orientation_independent_total_error_bound=bound,
        worst_start=worst_start,
        worst_terminal=worst_terminal,
        worst_trace=tuple(trace),
        worst_update_count=updates,
        exact_baseline_point=exact_point,
        exact_baseline_total_error=(
            model.value(exact_point) if exact_point is not None else None
        ),
    )


def fraction_argument(value: str) -> Fraction:
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(
            f"Expected a rational number such as 1/16, got {value!r}."
        ) from error


def json_fraction(value: object) -> str:
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-curvature", "--a", type=fraction_argument, default=Fraction(1))
    parser.add_argument("--maximum-curvature", "--b", type=fraction_argument, default=Fraction(10))
    parser.add_argument("--rotation-parameter", "--rotation-t", type=fraction_argument, default=Fraction(1, 2))
    parser.add_argument("--grid-spacing", "--delta", type=fraction_argument, default=Fraction(1, 16))
    parser.add_argument("--learning-rate", "--eta", type=fraction_argument)
    parser.add_argument("--continuous-minimum-x", "--p", type=fraction_argument)
    parser.add_argument("--continuous-minimum-y", "--q", type=fraction_argument)
    parser.add_argument("--initial-error-budget", "--e0", type=fraction_argument)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagonal-analysis", action="store_true")
    mode.add_argument("--rotated-analysis", action="store_true")
    mode.add_argument("--bound-attainment", action="store_true")
    args = parser.parse_args()
    try:
        if args.maximum_curvature <= 0:
            raise ValueError("maximum_curvature must be positive.")
        model = Quadratic(
            minimum_curvature=args.minimum_curvature,
            maximum_curvature=args.maximum_curvature,
            learning_rate=args.learning_rate if args.learning_rate is not None else Fraction(1, 2) / args.maximum_curvature,
            grid_spacing=args.grid_spacing,
            continuous_minimum_x=args.continuous_minimum_x if args.continuous_minimum_x is not None else args.grid_spacing / 3,
            continuous_minimum_y=args.continuous_minimum_y if args.continuous_minimum_y is not None else args.grid_spacing / 2,
            rotation_parameter=args.rotation_parameter,
        )
        budget = args.initial_error_budget if args.initial_error_budget is not None else 8 * model.maximum_curvature * model.grid_spacing**2
        result: BoundAttainment | DiagonalAnalysis | RotatedAnalysis | Experiment
        if args.bound_attainment:
            result = analyze_bound_attainment(model, budget)
        elif args.diagonal_analysis:
            result = analyze_diagonal(model, budget)
        elif args.rotated_analysis:
            result = analyze_rotated(model, budget)
        else:
            result = analyze(model, budget)
    except ValueError as error:
        parser.error(str(error))
    payload = json.dumps(asdict(result), default=json_fraction, indent=2) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
