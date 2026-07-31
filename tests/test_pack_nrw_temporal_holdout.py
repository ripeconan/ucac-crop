from ptcr.pack_nrw_temporal_holdout import frozen_code_index


def test_future_code_uses_exact_then_frozen_other_group():
    class_map = {
        "code_to_index": {"100": 0},
        "token_to_index": {"CODE_100": 0, "OTHER_CEREAL": 1, "OTHER_LEGACY_OTHER": 2},
    }
    tree = {"leaves": [{"code": 200, "group": "CEREAL"}]}
    assert frozen_code_index(100, class_map, tree) == 0
    assert frozen_code_index(200, class_map, tree) == 1
    assert frozen_code_index(999, class_map, tree) == 2
