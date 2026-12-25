"""Exact rational matrix operations shared by the runner and verifier."""

from fractions import Fraction as F


Vector = tuple[F, ...]
Matrix = tuple[Vector, ...]


def matvec(matrix: Matrix, vector: Vector) -> Vector:
    if any(len(row) != len(vector) for row in matrix):
        raise ValueError("Matrix and vector dimensions do not match.")
    return tuple(sum((a * b for a, b in zip(row, vector)), F(0)) for row in matrix)


def _check_square(matrix: Matrix) -> None:
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError("Matrix must be nonempty and square.")


def inverse(matrix: Matrix) -> Matrix:
    _check_square(matrix)
    n = len(matrix)
    rows = [list(row) + [F(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            raise ValueError("Matrix is singular.")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        divisor = rows[i][i]
        rows[i] = [value / divisor for value in rows[i]]
        for j in range(n):
            if j != i:
                factor = rows[j][i]
                rows[j] = [a - factor * b for a, b in zip(rows[j], rows[i])]
    return tuple(tuple(row[n:]) for row in rows)


def positive_definite(matrix: Matrix) -> bool:
    _check_square(matrix)
    n = len(matrix)
    if any(matrix[i][j] != matrix[j][i] for i in range(n) for j in range(i)):
        return False
    rows = [list(row) for row in matrix]
    for i in range(n):
        if rows[i][i] <= 0:
            return False
        for j in range(i + 1, n):
            factor = rows[j][i] / rows[i][i]
            for k in range(i + 1, n):
                rows[j][k] -= factor * rows[i][k]
    return True
