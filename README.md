# UCAC for progressive crop recognition

This repository contains the reference implementation and machine-readable
result tables for **Unified Counterfactual Action Control (UCAC)**, a controller
for irreversible progressive crop recognition from satellite time series.

UCAC is residual to a matched hierarchical selective classifier (HSC). At each
cutoff it first estimates the hazard of accepting the history-informed proposal,
then ranks only risk-feasible attenuation actions, and otherwise returns the
exact HSC action. The implementation supports hold, global prior attenuation,
branch-local attenuation, prefix-causal evaluation, and paired uncertainty
estimation.

## Repository contents

- `src/ptcr/`: controller, oracle, HSC, statistics, dataset adapters, and evaluators;
- `scripts/`: dataset-level training, export, confirmation, and audit entry points;
- `tests/`: synthetic and contract tests for action legality, causal cutoffs,
  split isolation, calibration, and statistical summaries;
- `results/paper/`: compact CSV tables used for the reported analyses. The
  `foregrounded_audit_stats.csv` contract contains the all-population CatCrops
  stress-test means, the N0 scalar gate statistics, and the retrospective NRW
  ordered-controller rows; `figure1_catcrops_history_effects.csv` explicitly
  labels its conditional previous-differs stratum estimand;
- `docs/`: data acquisition and reproduction notes.

Raw satellite archives, posterior caches, and checkpoints are not redistributed.
They remain governed by their original providers and are intentionally ignored by
Git.

## Installation

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.
Optional extras are available as `figures` and `gee`.

## Quick verification

The release can be checked without downloading a dataset:

```bash
python scripts/verify_release.py
python -m pytest -q \
  tests/test_hsc.py \
  tests/test_rich_action_oracle.py \
  tests/test_branch_local_prior_controller.py \
  tests/test_evaluate_composite_ucac.py \
  tests/test_statistics.py
```

Run the complete synthetic/contract suite with:

```bash
python -m pytest -q
```

## Reproduction levels

1. **Result-table verification.** `python scripts/verify_release.py` checks the
   committed tables, identifiers, headline effects, and SHA-256 manifest.
2. **Controller replay.** With frozen prefix-posterior caches, run the relevant
   evaluator in `src/ptcr/` or `scripts/`; no backbone retraining is required.
3. **End-to-end reproduction.** Acquire the original datasets, create the
   prefix-causal packs, train the posterior producers, and then replay the
   controller protocol. See `docs/data.md` and `docs/reproduction.md`.

Examples of the public command-line interfaces:

```bash
ucac-evaluate-composite --help
ucac-evaluate-nrw --help
ucac-audit-splits --help
```

## Evidence scope

The included tables keep the experimental roles separate. NRW provides the
geographically locked hazard-specialisation confirmation, Quinton supplies
independent-field and year/seed robustness, CatCrops supplies mechanism and
utility--safety analyses, and SandboxNL supplies a weak-effect/exact-fallback
boundary. These populations are not pooled as interchangeable replications.
The prospective NRW external-v3 blind summary is a safety-preserving transfer
diagnostic: its composite did not clear the predeclared margin over the
branch-only ablation, so it is not labelled a complete-method confirmation.

The compact result package also includes a role-aware cross-dataset map and a
baseline-comparability matrix. Datasets without a previous-year history
variable are not treated as positive evidence for the history-action estimand.
Detailed freeze rules, hashes, and audit manifests are retained as
reproducibility records rather than additional scientific claims.

## Citation

The article citation will be added after publication. Until then, cite the
software using `CITATION.cff`.

## License

The code in this repository is released under the MIT License. Dataset licenses
and licenses of optional upstream baselines remain separate and must be followed
independently.
