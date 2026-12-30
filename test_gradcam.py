import torch
from gradcam import explain, features


def test_switching_class_moves_the_peak() -> None:
    maps = features()
    left = explain(maps, 0)
    right = explain(maps, 1)
    assert left.argmax().item() == 2 * 12 + 3
    assert right.argmax().item() == 3 * 12 + 8
    assert torch.allclose(left, (0.7 * maps[0] + 0.3 * maps[1]) / 72)
    assert explain(-maps, 0).count_nonzero().item() == 0
