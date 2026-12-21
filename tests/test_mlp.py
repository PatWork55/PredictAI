"""Vérifie l'architecture fixe et la propagation avant du MLP."""

import pytest

torch = pytest.importorskip("torch")

from src.models.mlp import RULMLP


def test_trainable_parameters_and_layer_dimensions():
    model = RULMLP()
    assert model.hidden1.weight.shape == (128, 450)
    assert model.hidden2.weight.shape == (64, 128)
    assert model.output.weight.shape == (1, 64)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 66_049


@pytest.mark.parametrize("batch_size", [1, 8])
def test_forward_keeps_batch_and_uses_relu(batch_size):
    model = RULMLP()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.hidden1.weight[0, 0] = 2
        model.hidden2.weight[0, 0] = 3
        model.output.weight[0, 0] = 4
        model.output.bias.fill_(-1)
    X = torch.zeros(batch_size, 30, 15, dtype=torch.float32)
    X[:, 0, 0] = 1
    X[0, 0, 0] = -1
    expected = torch.full((batch_size,), 23.0)
    expected[0] = -1.0
    actual = model(X)
    assert actual.shape == (batch_size,)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert model.hidden1.weight.grad is not None


def test_forward_rejects_wrong_shape():
    with pytest.raises(ValueError, match="Format attendu"):
        RULMLP()(torch.zeros(2, 15, 30))
