# Reproduction guide

## 1. Preserve causal prefixes

Each acquisition used at cutoff `t` must have a timestamp no later than `t`.
Keep every field and all of its cutoffs in one split. For spatial experiments,
assign complete spatial blocks rather than individual rows.

## 2. Produce paired posterior streams

UCAC consumes two leaf-posterior trajectories with identical class order and
cutoff grid:

- a history-informed stream;
- a current-season stream.

The controller does not require a particular backbone. Dataset adapters in this
repository export the common `[N, T, C]` interface used by HSC, the rich-action
oracle, and the deployable controller.

## 3. Freeze the hierarchy and HSC reference

Build the crop hierarchy using training/development data only. Select the HSC
operating point on the declared selection role, then reuse the same hierarchy,
cutoff grid, and matched reference for every controller comparison.

## 4. Fit and evaluate UCAC

The ordered evaluator applies proposal-hazard refusal before risk--value action
ranking. No feasible non-default action yields exact HSC fallback. Use paired
differences and the declared statistical unit (field or spatial block) for
confidence intervals.

The principal modules are:

- `ptcr.hsc`
- `ptcr.rich_action_oracle`
- `ptcr.branch_local_prior_controller`
- `ptcr.evaluate_composite_ucac`
- `ptcr.evaluate_composite_ucac_nrw`

Use `--help` on the installed console commands for complete file contracts.

## 5. Verify reported tables

`results/paper/` contains only compact, machine-readable values. It does not
contain labels, geometries, raw posterior arrays, or checkpoints.

```bash
python scripts/verify_release.py
```

The verifier checks table schemas and hashes and fails if the expected headline
rows are missing or numerically inconsistent.
