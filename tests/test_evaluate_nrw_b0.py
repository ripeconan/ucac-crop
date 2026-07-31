import numpy as np

from ptcr.evaluate_nrw_b0 import (
    block_folds,
    build_official_hierarchy,
    build_nrw_features,
    history_posterior,
    select_history_lambda,
    train_transition_matrix,
)


def test_transition_matrix_is_train_only_smoothed_and_stochastic():
    previous = np.array([0, 0, 1, 1, 0])
    labels = np.array([0, 0, 1, 1, 1])
    roles = np.array(["train", "train", "train", "train", "evaluation"])
    transition = train_transition_matrix(previous, labels, roles, classes=2)
    assert np.allclose(transition.sum(axis=1), 1.0)
    assert transition[0, 0] > transition[0, 1]
    assert transition[1, 1] > transition[1, 0]


def test_lambda_selection_uses_selection_nll_and_prefers_history_when_helpful():
    current = np.full((6, 2, 2), 0.5, dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 0, 1])
    previous = labels.copy()
    roles = np.array(["train", "train", "train", "train", "selection", "selection"])
    transition = train_transition_matrix(previous, labels, roles, classes=2)
    result = select_history_lambda(current, labels, previous, roles, transition)
    assert result["lambda_star"] > 0
    assert result["history_independent_value"] is True
    posterior = history_posterior(current, previous, transition, result["lambda_star"])
    assert posterior[4, 0, 0] > 0.5
    assert posterior[5, 0, 1] > 0.5


def test_official_hierarchy_maps_code_and_other_tokens_to_same_group():
    tokens = ["CODE_115", "OTHER_Getreide", "CODE_220"]
    official = {"leaves": [
        {"code": 115, "group": "Getreide"},
        {"code": 220, "group": "Eiweisspflanzen"},
    ]}
    hierarchy = build_official_hierarchy(tokens, official)
    assert hierarchy.n_classes == 3
    assert hierarchy.descendants[0].all()
    getreide_nodes = [i for i, row in enumerate(hierarchy.descendants)
                      if np.array_equal(row, [True, True, False])]
    assert len(getreide_nodes) == 1


def test_block_folds_keep_blocks_intact_and_have_three_blocks_each():
    blocks = np.repeat([f"b{i:02d}" for i in range(15)], 6)
    folds, mapping = block_folds(blocks)
    assert sorted(np.bincount(list(mapping.values())).tolist()) == [3, 3, 3, 3, 3]
    for block in np.unique(blocks):
        assert len(np.unique(folds[blocks == block])) == 1


def test_nrw_erosion_uses_leaf_node_indices_not_class_indices():
    tokens = ["CODE_115", "OTHER_Getreide", "CODE_220"]
    official = {"leaves": [
        {"code": 115, "group": "Getreide"},
        {"code": 220, "group": "Eiweisspflanzen"},
    ]}
    hierarchy = build_official_hierarchy(tokens, official)
    history = np.array([[[0.8, 0.1, 0.1], [0.6, 0.3, 0.1]]], dtype=np.float32)
    current = history.copy()
    features = build_nrw_features(history, current, np.array([1]), hierarchy)
    # Selected leaf mass falls from .8 to .6, hence cumulative erosion .2.
    from ptcr.actionability_probe import FEATURE_NAMES
    index = FEATURE_NAMES.index("h_branch_mass_erosion")
    assert np.allclose(features[0, :, index], [0.0, 0.2])
