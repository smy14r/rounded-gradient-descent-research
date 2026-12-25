# Verification

[results.json](./results.json) records execution from this organized project.

| Check | Result |
|---|---|
| Research tests | 46 passed |
| Signable models / maximizing vertices | 61 / 128 |
| Interior perturbations per vertex | 3 |
| General SPD models / terminal cases | 36 / 336 |
| Non-self predecessors | 2,064 |
| Equality / strict cases | 80 / 256 |
| Non-maximizing gradient sign cases | 262 |
| Example stopping bound / attainment budget | 10 / 13 |

The verifiers also reproduce 48 predecessors for the separate near-singular
2D example and an exact 7/4 threshold excess in the general 3D counterexample.
Fixed seeds are recorded in the scripts. Enumeration caps fail explicitly;
large-dimensional tests exercise candidates and trajectories, not exhaustive
large-dimensional reachability.

From the project root, validate the snapshot on macOS:

```bash
shasum -a 256 -c verification/SHA256SUMS.txt
```

On GNU/Linux, use `sha256sum -c verification/SHA256SUMS.txt`.
The manifest covers the code, tests, example, documentation and recorded
results; it excludes itself and the supplementary ZIP to avoid circular hashes.

Shared exact matrix helpers mean these finite checks are not an independently
implemented verification or a substitute for mathematical proof.
