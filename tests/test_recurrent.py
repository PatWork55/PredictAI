"""Contrôle les dimensions, l'état final et le rechargement des réseaux récurrents."""

import pytest

torch = pytest.importorskip("torch")

from src.models.gru import RULGRU
from src.models.lstm import RULLSTM


@pytest.fixture(params=[(RULLSTM, 20_801), (RULGRU, 15_617)], ids=["lstm", "gru"])
def architecture(request):
    return request.param


def test_recurrent_architecture(architecture):
    factory, expected_parameters = architecture
    model = factory()
    layer = model.recurrent
    assert (layer.input_size, layer.hidden_size, layer.num_layers) == (15, 64, 1)
    assert layer.batch_first and not layer.bidirectional
    assert model.output.weight.shape == (1, 64)
    assert (
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        == expected_parameters
    )
    with pytest.raises(ValueError, match="Format attendu"):
        model(torch.zeros(2, 15, 30))


@pytest.mark.parametrize("batch_size", [1, 4, 17])
def test_forward_reads_last_hidden_state(architecture, batch_size):
    factory, _ = architecture
    model = factory()
    windows = torch.randn(batch_size, 30, 15, generator=torch.Generator().manual_seed(42))
    sequence, state = model.recurrent(windows)
    assert sequence.shape == (batch_size, 30, 64)
    if isinstance(state, tuple):
        state, memory = state
        assert memory.shape == (1, batch_size, 64)
    assert state.shape == (1, batch_size, 64)
    torch.testing.assert_close(state[-1], sequence[:, -1])
    predictions = model(windows)
    assert predictions.shape == (batch_size,)
    torch.testing.assert_close(predictions, model.output(sequence[:, -1]).squeeze(-1))
    predictions.square().mean().backward()
    assert model.recurrent.weight_ih_l0.grad is not None
    assert torch.isfinite(model.recurrent.weight_ih_l0.grad).all()


def test_reload_saved_state_dict(architecture, tmp_path):
    factory, _ = architecture
    original = factory().eval()
    path = tmp_path / "model_state.pt"
    torch.save(original.state_dict(), path)
    reloaded = factory().eval()
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    windows = torch.ones(3, 30, 15)
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(windows), original(windows), rtol=0, atol=0)
