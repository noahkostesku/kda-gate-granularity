"""
Gate initialization and the G dial, every G starts from the same gate distribution and each gate covers d_k / G channels
"""

import numpy as np
import pytest
import torch
from scipy.stats import ks_2samp
from model import GranularKDA, TinyLM


def step0_log_decays(G, seed, x, d_k=32):

    """Log-decays of a fresh layer on input x, one value per gate group, before they are shared across channels"""
    torch.manual_seed(seed)
    layer = GranularKDA(128, 1, d_k, d_k, G, "reference")
    with torch.no_grad():
        return layer.compute_log_decay(x)[1].flatten().numpy()


def test_gate_init_same_distribution_at_every_G():
    """At d_k = 32 the step-0 log-decays of G = 1 and G = 32 come from the same distribution (KS p > 0.05)"""

    x = torch.randn(8, 64, 128, generator=torch.Generator().manual_seed(123))
    rng = np.random.default_rng(0)
    g1 = np.concatenate([step0_log_decays(1, seed, x) for seed in range(64)])  # one gate per seed, so pool 64 seeds
    g32 = np.concatenate([step0_log_decays(32, seed, x) for seed in range(2)])  # 32 gates per seed, so 2 seeds give the same count
    result = ks_2samp(rng.choice(g1, 5000, replace=False), rng.choice(g32, 5000, replace=False))
    assert result.pvalue > 0.05


@pytest.mark.parametrize("H,d_k,G", [(1, 32, 1), (1, 32, 4), (1, 32, 32), (4, 16, 1), (4, 16, 2), (4, 16, 4)])
def test_gate_init_constant(H, d_k, G):
    """The gate bias starts at -4.60 in every group and A at 0 in every head, for the one-head and E3 models"""

    torch.manual_seed(0)
    layer = GranularKDA(128, H, d_k, d_k, G, "reference")
    assert layer.gate_bias.shape == (H * G,) and layer.gate_A.shape == (H,)
    assert torch.all(layer.gate_bias == torch.tensor(-4.60))
    assert torch.all(layer.gate_A == 0)


@pytest.mark.parametrize("G", [1, 4, 32])
def test_each_gate_covers_d_k_over_G_channels(G):
    """The G gate values are each repeated over d_k / G neighbouring key channels"""

    torch.manual_seed(0)
    layer = GranularKDA(128, 1, 32, 32, G, "reference")
    with torch.no_grad():
        g, g_small = layer.compute_log_decay(torch.randn(2, 8, 128))
    r = 32 // G
    assert torch.equal(g.view(2, 8, 1, G, r), g_small[..., None].expand(-1, -1, -1, -1, r))


@pytest.mark.parametrize("G", [1, 2, 4, 8, 16, 32])
def test_every_G_trains(G):
    """Every G in the grid gives a finite loss and finite gradients"""
    
    torch.manual_seed(0)
    model = TinyLM(d_model=64, d_k=32, d_v=32, G=G)
    tokens = torch.randint(1, 1313, (2, 32))
    targets = torch.full((2, 32), -100, dtype=torch.long)  # -100 means unscored
    targets[:, 10] = 1100
    logits, loss = model(tokens, targets)
    assert logits.shape == (2, 32, 1313) and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
