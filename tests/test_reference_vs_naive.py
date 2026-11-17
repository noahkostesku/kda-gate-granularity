"""The reference recurrence in src/reference.py matches fla's own naive KDA, on CPU"""
import pytest
import torch
import torch.nn.functional as F
from _naive_kda import naive_recurrent_kda
from reference import kda_recurrence_ref

E3_DK = 16  # per-head key width of the four-head E3 models


@pytest.mark.parametrize("H,K,G", [(1, 32, 1), (1, 32, 4), (1, 32, 32),  # the one-head study models
                                   (4, E3_DK, 1), (4, E3_DK, 4)])         # the four-head E3 models
@pytest.mark.parametrize("T", [64, 256])
@pytest.mark.parametrize("gate_center", [0.0, -5.0])  # slow and fast decay
def test_reference_matches_naive(H, K, G, T, gate_center):
    """Our recurrence and fla's agree to within 1e-5 for every study shape"""
    
    torch.manual_seed(0)
    B, V = 2, K
    q = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)  # q and k enter KDA L2-normalized
    k = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    v = torch.randn(B, T, H, V)
    g = torch.clamp(gate_center + 0.01 * torch.randn(B, T, H, G), max=0.0)  # G log-decays per head, each at most 0
    g = g.repeat_interleave(K // G, dim=-1)  # each gate shared by K / G key channels
    beta = torch.sigmoid(torch.randn(B, T, H))

    ours = kda_recurrence_ref(q, k, v, g, beta)
    expected, _ = naive_recurrent_kda(q, k, v, g, beta)
    assert ours.shape == expected.shape
    assert (ours - expected).abs().max().item() < 1e-5
