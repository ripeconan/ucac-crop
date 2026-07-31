import json
from pathlib import Path

from ptcr.summarize_catcrops_positive import summarize


def _write_result(
    root: Path,
    *,
    model: str,
    context: str,
    aucst: float,
    wrong: float,
    accuracy: float,
    wrong_advantage: float,
) -> None:
    tag = "test"
    name = f"cat_positive_{model}_current_year_{context}_s2_seed6_{tag}"
    output = root / name
    output.mkdir()
    result = {
        "model": model,
        "history": "current_year",
        "context": context,
        "features": "s2",
        "seed": 6,
        "best_epoch": 10,
        "parameter_count": 100,
        "heldout_source_evaluation": {
            "hsc": {"aucst": aucst, "wrong": wrong},
            "leaf": {"final_accuracy": accuracy},
            "branch_margin": {
                "any_prefix_wrong_branch_advantage_rate": wrong_advantage,
                "mean_true_minus_sibling_margin": 0.1,
            },
        },
        "provenance": {"target_data_read": False},
    }
    (output / "development_result.json").write_text(json.dumps(result), encoding="utf-8")


def test_research_go_requires_winning_matched_information_control(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        model="context_transformer",
        context="none",
        aucst=0.50,
        wrong=0.07,
        accuracy=0.80,
        wrong_advantage=0.40,
    )
    _write_result(
        tmp_path,
        model="context_transformer",
        context="static",
        aucst=0.70,
        wrong=0.06,
        accuracy=0.82,
        wrong_advantage=0.30,
    )
    _write_result(
        tmp_path,
        model="phase_tree",
        context="static",
        aucst=0.72,
        wrong=0.05,
        accuracy=0.82,
        wrong_advantage=0.28,
    )
    result = summarize(tmp_path, "test", 6)
    rows = {(row["model"], row["context"]): row for row in result["rows"]}
    assert rows[("context_transformer", "static")]["screen_go_vs_plain_control"]
    assert not rows[("context_transformer", "static")]["research_go"]
    assert rows[("phase_tree", "static")]["research_go"]
    assert result["go_candidates"] == [["phase_tree", "current_year", "static", "s2"]]
    assert result["all_target_data_unread"]
