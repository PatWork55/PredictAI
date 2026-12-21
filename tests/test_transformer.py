"""Contrôle la structure, les positions et le rechargement du Transformer FD001."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from src.models.transformer import RULTransformer


def test_architecture_and_sinusoidal_encoding():
    model = RULTransformer()
    assert model.projection.weight.shape == (32, 15)
    assert model.output.weight.shape == (1, 32)
    assert len(model.encoder.layers) == 2
    for layer in model.encoder.layers:
        assert layer.self_attn.num_heads == 4
        assert layer.self_attn.batch_first
        assert layer.linear1.weight.shape == (64, 32)
        assert layer.dropout.p == 0.1
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 17_633
    encoding = model.position_encoding
    assert not encoding.requires_grad
    assert encoding.shape == (1, 30, 32)
    torch.testing.assert_close(encoding[0, 0, 0::2], torch.zeros(16))
    torch.testing.assert_close(encoding[0, 0, 1::2], torch.ones(16))
    angle = torch.tensor(1.0)
    torch.testing.assert_close(encoding[0, 1, :2], torch.stack((angle.sin(), angle.cos())))


@pytest.mark.parametrize("batch_size", [1, 7])
def test_forward_and_gradients(batch_size):
    model = RULTransformer()
    X = torch.randn(batch_size, 30, 15, generator=torch.Generator().manual_seed(42))
    y = model(X)
    assert y.shape == (batch_size,)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    grad = model.encoder.layers[0].self_attn.in_proj_weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_forward_reads_last_representation_and_rejects_extra_cycle():
    model = RULTransformer()
    model.encoder = nn.Identity()
    windows = torch.zeros(2, 30, 15)
    expected = model.output(model.projection(windows[:, -1]) + model.position_encoding[:, -1])
    torch.testing.assert_close(model(windows), expected.squeeze(-1))
    with pytest.raises(ValueError, match="Format attendu"):
        model(torch.zeros(2, 31, 15))


def test_state_dict_reload(tmp_path):
    source = RULTransformer().eval()
    checkpoint = tmp_path / "model_state.pt"
    torch.save(source.state_dict(), checkpoint)
    restored = RULTransformer().eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    windows = torch.ones(2, 30, 15)
    with torch.inference_mode():
        torch.testing.assert_close(restored(windows), source(windows), rtol=0, atol=0)
