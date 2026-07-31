from __future__ import annotations

import numpy as np
import pytest

from ptcr.evaluate_catcrops_ensemble_joint_ltt import certify_risks


def test_joint_certification_accounts_for_full_multiplicity() -> None:
    risk = np.asarray([0.05, 0.08, 0.11])
    safe_small = certify_risks(risk, n_cal=5000, multiplicity=99)
    safe_joint = certify_risks(risk, n_cal=5000, multiplicity=594)
    assert safe_small.tolist() == [True, False, False]
    assert safe_joint.tolist() == [True, False, False]


def test_joint_certification_rejects_invalid_sample_size() -> None:
    with pytest.raises(ValueError):
        certify_risks(np.asarray([0.0]), n_cal=0, multiplicity=1)
