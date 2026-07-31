from types import SimpleNamespace

import numpy as np

from ptcr.ects import (
    PolicyDecision,
    _EconomyPriorCostView,
    _confusion_matrix_allow_empty,
    _fit_with_fixed_output_classes,
    _rollout_teaser_vectorized,
    _validate_cost_matrix_contract,
    first_stop,
    policy_metrics,
    rollout_trigger,
)
from ptcr.evaluate_ects import _stratified_fit_indices


class FakePastTrigger:
    require_past_probas = True

    def predict(self, X, X_probas):
        assert len(X) == len(X_probas)
        assert len(X[0]) in {10, 20, 30}
        assert X_probas.ndim == 3
        return X_probas[:, -1].max(axis=1) >= 0.8


class FakeFitTrigger:
    def _fit(self, values, targets):
        self.fit_shape = values.shape
        self.fit_targets = targets.copy()


class FakeAcceptanceModel:
    def predict(self, values):
        return np.where(values[:, 0] >= 0.8, 1, -1)


class FakeTeaser:
    best_v = 2
    master_clfs = [FakeAcceptanceModel()] * 3

    def _generate_features(self, probas):
        return probas


def test_first_stop_forces_horizon() -> None:
    mask = np.array([[False, True, True], [False, False, False]])
    np.testing.assert_array_equal(first_stop(mask), [1, 2])


def test_rollout_uses_past_probabilities_and_first_trigger() -> None:
    posterior = np.array(
        [
            [[0.6, 0.4], [0.85, 0.15], [0.9, 0.1]],
            [[0.55, 0.45], [0.6, 0.4], [0.7, 0.3]],
        ],
        dtype=np.float32,
    )
    decision = rollout_trigger(FakePastTrigger(), posterior, [10, 20, 30])
    np.testing.assert_array_equal(decision.stop_index, [1, 2])
    np.testing.assert_array_equal(decision.predictions, [0, 0])


def test_vectorized_teaser_requires_accepted_stable_window() -> None:
    posterior = np.array(
        [
            [[0.9, 0.1], [0.85, 0.15], [0.7, 0.3]],
            [[0.9, 0.1], [0.1, 0.9], [0.05, 0.95]],
        ]
    )
    masks = _rollout_teaser_vectorized(FakeTeaser(), posterior)
    np.testing.assert_array_equal(
        masks, [[False, True, True], [False, False, False]]
    )


def test_policy_metrics_excludes_unknown_flat_labels() -> None:
    posterior = np.array(
        [[[0.9, 0.1], [0.8, 0.2]], [[0.2, 0.8], [0.1, 0.9]]], dtype=np.float32
    )
    decision = PolicyDecision(np.array([0, 1]), np.array([0, 1]))
    metrics = policy_metrics(posterior, np.array([0, -1]), decision, [5, 10], 0.1)
    assert metrics["accuracy"] == 1.0
    assert metrics["known_label_samples"] == 1
    assert metrics["unknown_label_samples"] == 1
    assert metrics["flat_bayes_risk"] == 0.05


def test_stratified_fit_cap_is_deterministic_and_retains_classes() -> None:
    labels = np.array([0] * 20 + [1] * 5 + [2] * 2)
    first = _stratified_fit_indices(labels, 10, seed=7)
    second = _stratified_fit_indices(labels, 10, seed=7)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 10
    np.testing.assert_array_equal(np.unique(labels[first]), [0, 1, 2])


def test_fixed_output_adapter_retains_validation_absent_class() -> None:
    trigger = FakeFitTrigger()
    values = np.full((3, 2, 4), 0.25)
    labels = np.array([0, 1, 1])
    fitted = _fit_with_fixed_output_classes(
        trigger, values, labels, np.array([5, 10]), SimpleNamespace()
    )
    np.testing.assert_array_equal(fitted.classes_, [0, 1, 2, 3])
    np.testing.assert_allclose(fitted.class_prior, [1 / 3, 2 / 3, 0, 0])
    assert fitted.n_classes == 4
    assert fitted.fit_shape == (3, 2, 4)


def test_economy_prior_cost_view_maps_compressed_classes_only_for_tuple_row() -> None:
    values = np.arange(2 * 4 * 4).reshape(2, 4, 4)
    view = _EconomyPriorCostView(values, np.array([0, 2, 3]))
    np.testing.assert_array_equal(view[1, 1, :], values[1, 2, [0, 2, 3]])
    np.testing.assert_array_equal(view[1], values[1])


def test_empty_economy_group_returns_nan_for_upstream_uniform_fill() -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("sklearn should not receive an empty group")

    matrix = _confusion_matrix_allow_empty(
        fail_if_called,
        np.array([], dtype=int),
        np.array([], dtype=int),
        labels=np.arange(3),
        normalize="all",
    )
    assert matrix.shape == (3, 3)
    assert np.isnan(matrix).all()


def test_ml_edm_cost_contract_is_unit_error_plus_step_delay() -> None:
    error = 1.0 - np.eye(2)
    values = np.stack([error, error + 0.1, error + 0.2])
    _validate_cost_matrix_contract(SimpleNamespace(values=values), 2, 3, 0.1)


def test_ml_edm_cost_contract_rejects_changed_upstream_semantics() -> None:
    values = np.zeros((3, 2, 2))
    try:
        _validate_cost_matrix_contract(SimpleNamespace(values=values), 2, 3, 0.1)
    except RuntimeError as error:
        assert "semantics differ" in str(error)
    else:
        raise AssertionError("changed cost semantics should fail closed")
