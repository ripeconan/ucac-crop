import numpy as np
import torch

from ptcr.evaluate_firmbound_cfl import (
    _fit_recursion,
    _predict_continuation,
    _validate_cfl_sign_contract,
)


class FakeConvexModel:
    def fit(self, X, y, lambda_):
        self.value = y.mean()

    def predict(self, X):
        return torch.full((len(X),), self.value, device=X.device)


def test_cfl_recursion_builds_one_model_per_nonterminal_cutoff() -> None:
    posterior = np.array(
        [
            [[0.6, 0.4], [0.7, 0.3], [0.8, 0.2]],
            [[0.55, 0.45], [0.65, 0.35], [0.75, 0.25]],
        ],
        dtype=np.float32,
    )
    models = _fit_recursion(
        posterior,
        0.01,
        torch.device("cpu"),
        lambda config: FakeConvexModel(),
        lambda model, X: -model.predict(X),
        fit_samples=2,
        lambda_value=0.1,
        t_mult=1,
        seed=42,
    )
    assert len(models) == 2
    continuation = _predict_continuation(
        posterior,
        models,
        0.01,
        torch.device("cpu"),
        lambda X, model, cost: (-model.predict(X) + cost).numpy(),
        batch_size=1,
    )
    assert continuation.shape == (2, 2)
    assert np.isfinite(continuation).all()
    np.testing.assert_allclose(continuation, [[0.245, 0.235], [0.245, 0.235]])


def test_cfl_sign_contract_accepts_official_negation_convention() -> None:
    _validate_cfl_sign_contract(
        lambda model, values: -model.predict(values),
        lambda values, model, cost: (-model.predict(values) + cost).numpy(),
        torch.device("cpu"),
    )


def test_cfl_sign_contract_rejects_changed_upstream_semantics() -> None:
    try:
        _validate_cfl_sign_contract(
            lambda model, values: model.predict(values),
            lambda values, model, cost: (model.predict(values) + cost).numpy(),
            torch.device("cpu"),
        )
    except RuntimeError as error:
        assert "sign convention" in str(error)
    else:
        raise AssertionError("changed CFL sign semantics should fail closed")
