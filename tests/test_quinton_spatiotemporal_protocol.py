import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from export_quinton_spatiotemporal_logits import (
    upstream_loader_roles,
    validate_role,
)


def args(year: str, fold: int, manifest: Path | None = None) -> Namespace:
    return Namespace(year=year, fold=fold, frozen_manifest=manifest)


def test_development_export_is_only_2019_fold3() -> None:
    assert validate_role(args("2019", 3)) is None
    with pytest.raises(ValueError, match="2019/fold 3"):
        validate_role(args("2019", 4))


def test_2020_export_requires_complete_authorization(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --frozen-manifest"):
        validate_role(args("2020", 4))
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"allow_2020_export": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        validate_role(args("2020", 4, incomplete))


def test_complete_authorization_unlocks_only_2020_fold4(tmp_path: Path) -> None:
    manifest = tmp_path / "frozen.json"
    payload = {
        "allow_2020_export": True,
        "code_sha256": "code",
        "checkpoint_sha256": {"member": "checkpoint"},
        "controller_sha256": {"member": "controller"},
        "tree_sha256": "tree",
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert validate_role(args("2020", 4, manifest)) == payload
    with pytest.raises(ValueError, match="2020/fold 4"):
        validate_role(args("2020", 3, manifest))


def test_upstream_validation_reproduces_unequal_fold_boundary() -> None:
    field_ids = [f"field-{index:02d}" for index in range(12)]
    roles = upstream_loader_roles(field_ids, seed=1)
    # np.array_split/KFold sizes are 3,3,2,2,2; upstream nevertheless fixes
    # validation size to the first test block (3), leaving train/dev/eval 7/3/2.
    assert {role: len(values) for role, values in roles.items()} == {
        "train": 7,
        "development": 3,
        "evaluation": 2,
    }
    assert not (set(roles["train"]) & set(roles["development"]))
    assert not (set(roles["train"]) & set(roles["evaluation"]))
    assert not (set(roles["development"]) & set(roles["evaluation"]))
    assert set().union(*map(set, roles.values())) == set(field_ids)
