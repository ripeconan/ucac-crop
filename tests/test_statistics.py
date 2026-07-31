import numpy as np
import pytest

from ptcr.statistics import paired_cluster_bootstrap
from ptcr.summarize_cat_hsc_statistics import per_sample_auc_correct_information
from ptcr.summarize_prohoc_statistics import per_sample_hcat_auc
from ptcr.hsc import HcatHierarchy
from ptcr.summarize_early_stopping_statistics import per_sample_flat_utility


def test_cluster_bootstrap_preserves_constant_paired_effect() -> None:
    baseline = np.array([0.1, 0.3, 0.2, 0.7, 0.4])
    candidate = baseline + 0.05
    clusters = np.array(["a", "a", "b", "c", "c"])
    result = paired_cluster_bootstrap(
        candidate, baseline, clusters, replicates=200, seed=7
    )
    assert result["mean_difference"] == pytest.approx(0.05)
    assert result["lower"] == pytest.approx(0.05)
    assert result["upper"] == pytest.approx(0.05)
    assert result["clusters"] == 3
    assert result["sampling_method"] == "exact_multinomial_cluster_types"


def test_cluster_type_compression_matches_uncompressed_estimand() -> None:
    baseline = np.zeros(8)
    candidate = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
    clusters = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    result = paired_cluster_bootstrap(
        candidate, baseline, clusters, replicates=1000, seed=42
    )
    assert result["mean_difference"] == pytest.approx(0.5)
    assert result["unique_cluster_types"] == 2
    assert result["lower"] <= 0.5 <= result["upper"]


def test_cluster_bootstrap_rejects_unpaired_inputs() -> None:
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(
            np.array([1.0]),
            np.array([1.0, 2.0]),
            np.array([0]),
        )


def test_per_sample_auc_correct_information() -> None:
    predictions = np.array([[0, 2], [1, 1]])
    labels = np.array([1, 0])
    result = per_sample_auc_correct_information(predictions, labels, [1, 2])
    np.testing.assert_allclose(result, [0.25, 0.75])


def test_per_sample_hcat_auc_uses_correct_information() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010101", "3301010102"))
    targets = hierarchy.encode_targets(["3301010101"])
    root = 0
    leaf = int(hierarchy.leaf_indices[0])
    values = np.array([[root, leaf]])
    np.testing.assert_allclose(
        per_sample_hcat_auc(hierarchy, values, targets, [1, 2]), [0.25]
    )


def test_flat_policy_utility_combines_error_and_waiting_cost() -> None:
    utility = per_sample_flat_utility(
        np.array([0, 0, 1]), np.array([0, 2, 1]), np.array([0, 1, 1]), 0.1
    )
    np.testing.assert_allclose(utility, [0.0, -1.2, -0.1])
