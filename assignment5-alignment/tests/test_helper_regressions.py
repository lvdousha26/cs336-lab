from types import SimpleNamespace

import pytest
import torch

from cs336_alignment.helper import get_response_log_probs, gradient_clip


def test_gradient_clip_scales_all_parameters_by_the_global_norm():
    model = torch.nn.Linear(1, 1)
    model.weight.grad = torch.tensor([[3.0]])
    model.bias.grad = torch.tensor([4.0])
    gradient_clip(model)
    torch.testing.assert_close(model.weight.grad, torch.tensor([[0.6]]))
    torch.testing.assert_close(model.bias.grad, torch.tensor([0.8]))


def test_gradient_clip_ignores_absent_and_preserves_small_gradients():
    model = torch.nn.Linear(1, 1)
    gradient_clip(model)
    model.bias.grad = torch.tensor([0.25])
    gradient_clip(model)
    assert model.weight.grad is None
    assert model.bias.grad.item() == 0.25


@pytest.mark.parametrize("shape", [(1, 3), (2, 1), (1, 1)])
def test_response_log_probs_keep_batch_and_sequence_dimensions(shape):
    def model(ids):
        return SimpleNamespace(logits=torch.zeros(*ids.shape, 2))

    ids = torch.zeros(shape, dtype=torch.long)
    result = get_response_log_probs(model, ids, ids, return_token_entropy=True)
    assert result["log_probs"].shape == result["token_entropy"].shape == shape
