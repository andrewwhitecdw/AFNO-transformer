import torch
import torch.nn as nn

from classification.main_afnonet import count_parameters


def test_count_parameters_counts_trainable_params():
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.trainable = nn.Parameter(torch.randn(2, 3))
            self.frozen = nn.Parameter(torch.randn(4), requires_grad=False)
            self.bias = nn.Parameter(torch.randn(5, 6))

    model = ToyModel()
    assert count_parameters(model) == 2 * 3 + 5 * 6


def test_count_parameters_ignores_buffers_and_frozen():
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.randn(10))
            self.frozen = nn.Parameter(torch.randn(7), requires_grad=False)
            self.trainable = nn.Parameter(torch.randn(2))

    model = ToyModel()
    assert count_parameters(model) == 2

