import itertools
from pathlib import Path

import numpy as np
import pytest

from ptcr.eval_occupancy_ltt import (
    _file_sha256,
    _fixed_random_partition,
    _hard_traj,
    _ltt_certify,
    _ltt_certify_finite_population,
    _paired_bootstrap_mean_ci,
    _parcel_ids_hash,
    _safe_output_path,
    _select_certified_max_utility,
)


def test_ltt_certifies_clear_safe_candidate_but_not_borderline() -> None:
    losses = np.stack([np.zeros(1000), np.full(1000, 0.09)])
    certified, risk = _ltt_certify(losses, rho=0.10, delta=0.05)

    assert certified.tolist() == [True, False]
    assert risk.tolist() == pytest.approx([0.0, 0.09])


def test_ltt_bonferroni_accounts_for_grid_size() -> None:
    k = 1000
    gap = np.sqrt(-np.log(0.04) / (2 * k))
    candidate = np.full(k, 0.10 - gap)

    one, _ = _ltt_certify(candidate[None, :], rho=0.10, delta=0.05)
    two, _ = _ltt_certify(np.stack([candidate, candidate]), rho=0.10, delta=0.05)

    assert one.tolist() == [True]
    assert two.tolist() == [False, False]


def test_finite_population_ltt_targets_unsampled_remainder() -> None:
    losses = np.zeros((1, 2000))
    certified, risk = _ltt_certify_finite_population(
        losses, population_size=10_000, rho=0.10, delta=0.05
    )

    assert certified.tolist() == [True]
    assert risk.tolist() == [0.0]


def test_finite_population_remainder_bound_is_more_conservative_than_iid() -> None:
    k = 1000
    gap = np.sqrt(-np.log(0.04) / (2 * k))
    candidate = np.full((1, k), 0.10 - gap)

    iid, _ = _ltt_certify(candidate, rho=0.10, delta=0.05)
    finite, _ = _ltt_certify_finite_population(
        candidate, population_size=2 * k, rho=0.10, delta=0.05
    )

    assert iid.tolist() == [True]
    assert finite.tolist() == [False]


def test_finite_population_ltt_requires_a_deployment_remainder() -> None:
    with pytest.raises(ValueError):
        _ltt_certify_finite_population(np.zeros((1, 10)), population_size=10)


def test_finite_population_certificate_has_exhaustive_design_based_coverage() -> None:
    """Enumerate every size-five calibration sample from binary populations."""
    population_size = 10
    n_cal = 5
    rho = 0.8
    delta = 0.2
    worst_false_certificate_rate = 0.0
    for n_wrong in range(population_size + 1):
        losses = np.array([1.0] * n_wrong + [0.0] * (population_size - n_wrong))
        failures = 0
        samples = 0
        for sample in itertools.combinations(range(population_size), n_cal):
            cal_idx = np.fromiter(sample, dtype=np.int64)
            remainder = np.ones(population_size, dtype=bool)
            remainder[cal_idx] = False
            certified, _ = _ltt_certify_finite_population(
                losses[cal_idx][None, :],
                population_size=population_size,
                rho=rho,
                delta=delta,
            )
            failures += bool(certified[0] and losses[remainder].mean() > rho)
            samples += 1
        worst_false_certificate_rate = max(
            worst_false_certificate_rate, failures / samples
        )

    assert 0 < worst_false_certificate_rate <= delta


def test_fixed_partition_is_reproducible_and_stays_in_population() -> None:
    population = np.array([2, 4, 8, 16, 32, 64])
    cal_a, test_a = _fixed_random_partition(population, n_cal=2, split_seed=7)
    cal_b, test_b = _fixed_random_partition(population, n_cal=2, split_seed=7)

    np.testing.assert_array_equal(cal_a, cal_b)
    np.testing.assert_array_equal(test_a, test_b)
    assert set(cal_a).isdisjoint(test_a)
    assert set(np.concatenate([cal_a, test_a])) == set(population)


@pytest.mark.parametrize("n_cal", [0, 6, 7])
def test_fixed_partition_rejects_invalid_calibration_size(n_cal: int) -> None:
    with pytest.raises(ValueError):
        _fixed_random_partition(np.arange(6), n_cal=n_cal, split_seed=0)


def test_parcel_hash_is_order_invariant_and_membership_sensitive() -> None:
    assert _parcel_ids_hash(["parcel-b", "parcel-a"]) == _parcel_ids_hash(
        ["parcel-a", "parcel-b"]
    )
    assert _parcel_ids_hash(["parcel-a"]) != _parcel_ids_hash(["parcel-b"])


def test_file_hash_streams_full_sha256(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"ptcr-artifact")

    full = _file_sha256(path)
    assert len(full) == 64
    assert _file_sha256(path, 16) == full[:16]


def test_output_path_is_restricted_to_run_directory() -> None:
    run = Path("run")
    assert _safe_output_path(run, "ap_ltt_fixed_split0.json") == run / "ap_ltt_fixed_split0.json"

    for invalid in ("../result.json", "nested/result.json", "", ".", ".."):
        with pytest.raises(ValueError):
            _safe_output_path(run, invalid)


def test_no_certified_candidate_uses_root_fallback() -> None:
    assert _select_certified_max_utility(
        np.array([False, False]), np.array([0.2, 0.8])
    ) is None
    assert _select_certified_max_utility(
        np.array([True, False, True]), np.array([0.2, 0.9, 0.7])
    ) == 2


def test_batched_bootstrap_matches_single_allocation() -> None:
    values = np.array([-0.2, -0.1, 0.0, 0.3, 0.5])
    mean, low, high = _paired_bootstrap_mean_ci(
        values, n_bootstrap=31, seed=9, batch_size=4
    )
    rng = np.random.default_rng(9)
    expected = values[rng.integers(0, len(values), size=(31, len(values)))].mean(axis=1)

    assert mean == pytest.approx(values.mean())
    assert low == pytest.approx(np.quantile(expected, 0.025))
    assert high == pytest.approx(np.quantile(expected, 0.975))


def test_hard_trajectory_row_selection_matches_one_hot_reference() -> None:
    rng = np.random.default_rng(17)
    n, cutoffs, nodes = 9, 4, 6
    logits = rng.normal(size=(n, cutoffs, nodes))
    information = rng.random(nodes)
    # Nested reachability: ROOT can reach all nodes; each other state can
    # reach itself and a deterministic suffix, which is sufficient to exercise
    # changing held nodes without relying on a particular taxonomy.
    subtree = np.triu(np.ones((nodes, nodes), dtype=np.float64))
    subtree[0] = 1.0

    expected = np.empty((n, cutoffs), dtype=np.int32)
    held = np.zeros(n, dtype=np.int64)
    eye = np.eye(nodes)
    for cutoff in range(cutoffs):
        score = logits[:, cutoff] - 0.7 * information[None, :]
        reachable = eye[held] @ subtree
        held = np.where(reachable >= 0.5, score, -1e9).argmax(axis=1)
        expected[:, cutoff] = held

    np.testing.assert_array_equal(
        _hard_traj(logits, information, subtree, bias=0.7), expected
    )
