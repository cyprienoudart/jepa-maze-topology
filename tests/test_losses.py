import pytest
import torch

from jepa_maze_topology.losses import get_regularizer, jepa_loss, svreg, svreg_axis
from jepa_maze_topology.model import JEPA


def test_svreg_is_zero_above_the_floor_and_positive_below():
    torch.manual_seed(0)
    wide = 3.0 * torch.randn(512, 8)
    assert svreg(wide, weight=1.0)[0].item() == pytest.approx(0.0, abs=1e-6)
    collapsed = torch.zeros(512, 8)
    loss, logs = svreg(collapsed, weight=2.0)
    # std = sqrt(eps) = 0.01 along every direction: floor (1 - 0.01)^2, times the weight
    assert loss.item() == pytest.approx(2.0 * 0.99**2, rel=1e-4)
    assert logs["floor"].item() == pytest.approx(0.99**2, rel=1e-4)


def test_svreg_sees_a_degenerate_direction_the_axis_floor_misses():
    # Two coordinates that copy each other (x, -x): every axis has std 2, so the element-wise
    # floor is satisfied, but along (1, 1)/sqrt(2) the cloud has no spread at all.
    torch.manual_seed(0)
    x = 2.0 * torch.randn(4096, 1)
    z = torch.cat([x, -x], dim=1)
    assert svreg_axis(z, weight=1.0)[0].item() == pytest.approx(0.0, abs=1e-6)
    assert svreg(z, weight=1.0, n_directions=256)[0].item() > 0.02


def test_svreg_matches_the_sphere_average_in_one_dimension():
    # In 1-D the only directions are +-1: SVReg is the floor (1 - std)^2 (Ren et al. A.5).
    z = torch.tensor([[-0.25], [0.25]])
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    expected = (1 - std).pow(2).item()
    assert svreg(z, weight=1.0)[0].item() == pytest.approx(expected, rel=1e-5)
    assert svreg_axis(z, weight=1.0)[0].item() == pytest.approx(expected, rel=1e-5)


def test_svreg_directions_follow_the_torch_seed():
    z = torch.randn(64, 6)
    torch.manual_seed(3)
    a = svreg(z * 0.1)[0]
    torch.manual_seed(3)
    b = svreg(z * 0.1)[0]
    assert a.item() == b.item()


def test_svreg_gradient_widens_a_collapsed_latent():
    torch.manual_seed(0)
    z = (1e-3 * torch.randn(256, 4)).requires_grad_(True)
    loss, _ = svreg(z)
    loss.backward()
    with torch.no_grad():
        moved = z - 1.0 * z.grad
    assert moved.std(dim=0).mean() > z.std(dim=0).mean()


@pytest.mark.parametrize("name", ["svreg", "svreg_axis"])
def test_svreg_trains_without_stop_gradient(name):
    assert get_regularizer(name) in (svreg, svreg_axis)
    torch.manual_seed(0)
    model = JEPA(latent_dim=4, encoder_width=4, predictor_hidden=8)
    frames = torch.randint(0, 255, (3, 3, 64, 64), dtype=torch.uint8)
    actions = torch.randn(3, 2, 2)
    loss, logs = jepa_loss(model, frames, actions, name, {"weight": 5.0}, stop_grad=False)
    loss.backward()
    assert "reg_floor" in logs and logs["reg"] > 0
    assert model.encoder.head.weight.grad.abs().sum() > 0
