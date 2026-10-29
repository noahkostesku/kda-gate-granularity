import torch
import torch.nn.functional as F
import pytest

from reference import kda_recurrence_ref
from _naive_kda import naive_recurrent_kda

@pytest.mark.parametrize("G", [1,4,64])
@pytest.mark.parametrize("T", [64,256])
@pytest.mark.parametrize("gate_center", [0.0,-5.0])
def test_reference_matches_naive(G, T, gate_center):
    torch.manual_seed(0)

    B = 2
    H = 1
    K = 64
    V = 64

    #random q, k, v
    q = torch.randn(B,T,H,K)
    k = torch.randn(B,T,H,K)
    v = torch.randn(B,T,H,V)

    # q and k need to be L2 normalized before they go into the KDA
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)

    # create G independent gates per head
    g_small = gate_center + 0.01 * torch.randn(B,T,H,G)

    g_small = torch.clamp(g_small, max=0.0) # must be <= 0

    # expand G gates to K=64 channels
    g = g_small.repeat_interleave(K // G, dim=-1)

    assert g.shape == (B,T,H,K)

    # beta must be in (0,1)
    beta = torch.sigmoid(torch.randn(B,T,H))

    ours = kda_recurrence_ref(q, k, v, g, beta)

    expected, _ = naive_recurrent_kda(q, k, v, g, beta)

    # compare 
    assert ours.shape == expected.shape

    max_abs_error = (ours - expected).abs().max().item()

    assert max_abs_error < 1e-5, (f"G={G}, T={T}, gate_center={gate_center}: "
                                  f"max error = {max_abs_error}")
    