"""Архитектуры нейросетей."""

from __future__ import annotations

from torch import nn


class MLP(nn.Module):
    """Полносвязная сеть с ReLU между скрытыми слоями."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int] | tuple[int, ...],
        output_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_size
        for hidden in hidden_sizes:
            layers.append(nn.Linear(previous, hidden))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = hidden
        layers.append(nn.Linear(previous, output_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        output = self.layers(x)
        if output.shape[-1] == 1:
            return output.squeeze(-1)
        return output


def build_mlp(
    input_size: int,
    hidden_sizes: list[int] | tuple[int, ...],
    output_size: int,
    dropout: float = 0.0,
) -> MLP:
    return MLP(input_size, hidden_sizes, output_size, dropout)
