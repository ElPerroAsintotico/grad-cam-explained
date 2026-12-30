"""Compute Grad-CAM from synthetic activations and a two-class linear head."""

import torch
from torch import Tensor


def features() -> Tensor:
    """Two 6 × 12 activation maps with peaks at different positions."""
    y, x = torch.meshgrid(torch.arange(6), torch.arange(12), indexing="ij")
    return torch.stack(
        [torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4) for cx, cy in [(3, 2), (8, 3)]]
    )


def explain(maps: Tensor, label: int) -> Tensor:
    """Differentiate the selected logit and pool its spatial gradients."""
    activations = maps.detach().requires_grad_()
    head = activations.new_tensor([[0.7, 0.3], [0.3, 0.7]])
    scores = head @ activations.mean(dim=(1, 2))
    (gradients,) = torch.autograd.grad(scores[label], activations)
    weights = gradients.mean(dim=(1, 2), keepdim=True)
    heatmap: Tensor = torch.relu((weights * activations).sum(dim=0))
    return heatmap.detach()


if __name__ == "__main__":
    for label in (0, 1):
        heat = explain(features(), label)
        levels = " .:-=+*#%@"
        print(f"Class {label}")
        for row in (heat / heat.max()).tolist():
            print("".join(levels[round(value * (len(levels) - 1))] for value in row))
