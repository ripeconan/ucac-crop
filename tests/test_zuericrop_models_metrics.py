import numpy as np
import torch

from ptcr.zuericrop_metrics import (
    InstanceVoteAccumulator,
    add_confusion,
    metrics_from_confusion,
    rare_class_metrics,
)
from ptcr.zuericrop_models import build_zuericrop_model


def test_all_screen_models_have_causal_prefix_outputs_and_gradients() -> None:
    torch.manual_seed(4)
    inputs = torch.randn(2, 4, 3, 8, 8)
    class_counts = {"coarse": 2, "middle": 3, "fine": 4}
    fine_to_middle = torch.tensor([0, 1, 1, 2])
    fine_to_coarse = torch.tensor([0, 0, 1, 1])
    for architecture in (
        "temporal_pool_2d",
        "causal_convgru",
        "hierarchical_multistage_convgru",
    ):
        model = build_zuericrop_model(
            architecture,
            3,
            class_counts,
            fine_to_middle=fine_to_middle,
            fine_to_coarse=fine_to_coarse,
            hidden_dim=8,
        )
        outputs = model(inputs, return_prefixes=True)
        assert outputs["coarse"].shape == (2, 4, 2, 8, 8)
        assert outputs["middle"].shape == (2, 4, 3, 8, 8)
        assert outputs["fine"].shape == (2, 4, 4, 8, 8)
        changed = inputs.clone()
        changed[:, 3] += 100
        changed_outputs = model(changed, return_prefixes=True)
        assert torch.allclose(outputs["fine"][:, :3], changed_outputs["fine"][:, :3], atol=1e-6)
        outputs["fine"].sum().backward()
        assert any(parameter.grad is not None for parameter in model.parameters())


def test_metrics_report_pixel_instance_and_rare_class_views() -> None:
    target = np.array([[0, 0, 1, 1]])
    prediction = np.array([[0, 1, 1, 1]])
    confusion = np.zeros((2, 2), dtype=np.int64)
    add_confusion(confusion, target, prediction)
    metrics = metrics_from_confusion(confusion)
    assert metrics["overall_accuracy"] == 0.75
    assert metrics["support"] == [2, 2]

    accumulator = InstanceVoteAccumulator(2)
    accumulator.update(target, prediction, np.array([[10, 10, 20, 20]]))
    accumulator.update(
        np.array([[0, 1]]), np.array([[0, 1]]), np.array([[30, 30]])
    )
    instance_confusion, instance_audit = accumulator.result()
    assert instance_confusion.sum() == 2
    assert instance_confusion[0, 0] == 1  # deterministic argmax tie-break
    assert instance_confusion[1, 1] == 1
    assert instance_audit["mixed_target_instances"] == 1
    assert instance_audit["local_target_majority_ties"] == 1
    assert instance_audit["excluded_target_instances"] == 1
    rare = rare_class_metrics(metrics, np.array([100, 4]), ["common", "rare"])
    assert rare["classes"] == ["rare"]
