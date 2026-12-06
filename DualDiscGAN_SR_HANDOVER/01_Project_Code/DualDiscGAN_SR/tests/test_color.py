import torch

from utils.color import rgb_to_y_full, rgb_to_y_studio, to_lpips, to_vgg

WHITE = torch.ones(1, 3, 2, 2)
BLACK = torch.zeros(1, 3, 2, 2)


def test_studio_y_endpoints():
    assert torch.allclose(rgb_to_y_studio(WHITE), torch.full((1, 1, 2, 2), 235 / 255), atol=1e-6)
    assert torch.allclose(rgb_to_y_studio(BLACK), torch.full((1, 1, 2, 2), 16 / 255), atol=1e-6)


def test_full_y_endpoints_and_weights():
    assert torch.allclose(rgb_to_y_full(WHITE), torch.ones(1, 1, 2, 2), atol=1e-6)
    assert torch.allclose(rgb_to_y_full(BLACK), torch.zeros(1, 1, 2, 2))
    red = torch.zeros(1, 3, 1, 1); red[:, 0] = 1
    green = torch.zeros(1, 3, 1, 1); green[:, 1] = 1
    blue = torch.zeros(1, 3, 1, 1); blue[:, 2] = 1
    assert abs(rgb_to_y_full(red).item() - 0.299) < 1e-6
    assert abs(rgb_to_y_full(green).item() - 0.587) < 1e-6
    assert abs(rgb_to_y_full(blue).item() - 0.114) < 1e-6


def test_lpips_range():
    assert torch.equal(to_lpips(WHITE), torch.ones_like(WHITE))
    assert torch.equal(to_lpips(BLACK), -torch.ones_like(BLACK))


def test_vgg_normalisation():
    x = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    assert torch.allclose(to_vgg(x), torch.zeros_like(x), atol=1e-7)
    y = to_vgg(WHITE)
    assert torch.allclose(y[0, :, 0, 0], torch.tensor([(1 - .485) / .229, (1 - .456) / .224, (1 - .406) / .225]))


def test_unbatched_input():
    assert rgb_to_y_full(torch.ones(3, 4, 5)).shape == (1, 4, 5)
