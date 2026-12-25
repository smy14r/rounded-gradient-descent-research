# Rounded Gradient Descent Research

Exact-arithmetic code supporting **Sharp Predecessor Bounds and Attainment
Thresholds for Rounded Quadratic Gradient Descent**.

In this project, I study how deterministic nearest rounding affects stopping points and minimum
attainment budgets for positive-definite quadratics, in 2D and n dimensions.
The main general-Hessian result is a predecessor lower bound with an exact local
equality criterion. Signable Hessians admit a closed-form attainment threshold
when an eligible terminal exists.

## Quick start

Python standard library only; tested with Python 3.13.5. Run from this folder:

```bash
PYTHONPATH=code python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 -B code/verify_signable.py
python3 -B code/verify_sign_free.py
python3 -B code/quadratic_nd.py --model examples/quadratic_3d.json --initial-error-budget 13 --bound-attainment
```

Expected: **46 passing tests**, both verifiers report `passed`, and the example
has stopping-error bound **10** and minimum attainment budget **13**.
The test command above uses a POSIX shell; on Windows, set `PYTHONPATH` to the
`code` directory before running the same unittest command.

## Project structure

| Folder | Contents |
|---|---|
| [code/](./code/) | Exact 2D/nD runners, rational matrix helpers, two verifiers |
| [tests/](./tests/) | 35 original 2D tests and 11 additional research tests |
| [examples/](./examples/) | Reproducible three-dimensional model |
| [verification/](./verification/) | Checked outputs and SHA-256 checksums |
| [supplement/](./supplement/) | Versioned, self-contained supplementary ZIP |

The signable verifier checks 61 models and 128 maximizing vertices.
The sign-free verifier checks 36 models, 336 terminal cases and 2,064
predecessors, with 80 equality cases and 256 strict cases.
See [verification instructions](./verification/README.md) for details.

## Scope and publication

Only the final iterate is rounded, with ties to even; intermediate arithmetic
is exact. The attainment runner supports signable Hessians; trajectory mode
supports arbitrary SPD Hessians at admissible rates. No external dataset is
needed. Finite checks share matrix helpers and are not independent specialist
certification, proof of novelty, or a hardware guarantee.

I used AI tools to assist with exploration, drafting and computational work.
I provide the code, tests and verification materials here for reproducibility;
manuscript drafts, correspondence and personal submission details are excluded.

## License

I have not selected an open-source license for this repository.
