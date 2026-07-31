import json
from pathlib import Path

import numpy as np

from ptcr.reevaluate_ltt_cache import reevaluate_cache


def test_reevaluate_cache_produces_finite_population_result(tmp_path: Path) -> None:
    n = 2100
    checkpoint_hash = "1" * 16
    split_hash = "2" * 16
    metadata = {
        "region": "EE001",
        "model_seed": "0",
        "checkpoint_hash": checkpoint_hash,
        "split_file_hash": split_hash,
        "evaluator_source_hash": "3" * 16,
        "centers_order": "latitude_longitude",
    }
    np.savez_compressed(
        tmp_path / "ap_ltt_candidate_metrics_split0.npz",
        policy_wrong=np.zeros((21, n)),
        policy_aucst=np.full((21, n), 0.5),
        policy_grid=np.arange(21, dtype=float),
        hsc_wrong=np.zeros((19, n)),
        hsc_aucst=np.full((19, n), 0.4),
        hsc_grid=np.arange(0.05, 1.0, 0.05),
        labels=np.zeros(n, dtype=np.int64),
        source_supported=np.ones(n, dtype=bool),
        centers_latlon=np.zeros((n, 2), dtype=np.float32),
        parcel_ids=np.asarray([f"parcel-{index}" for index in range(n)]),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    source = {
        "region": "EE001",
        "n_cal": 2000,
        "population": {"mode": "source_supported", "target_only_hcats": []},
        "provenance": {
            "model_seed": "0",
            "split_seed": 0,
            "checkpoint_hash": checkpoint_hash,
            "split_file_hash": split_hash,
        },
    }
    (tmp_path / "ap_ltt_fixed_split0.json").write_text(
        json.dumps(source), encoding="utf-8"
    )

    output_path = reevaluate_cache(tmp_path / "ap_ltt_candidate_metrics_split0.npz")
    result = json.loads(output_path.read_text(encoding="utf-8"))

    assert result["protocol"]["risk_bound"] == "finite_population_serfling_remaining"
    assert result["population"]["n_target_eligible"] == n
    assert result["provenance"]["candidate_cache_hash"]
