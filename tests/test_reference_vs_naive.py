"""CPU: the reference recurrence (src/reference.py) matches fla's naive_recurrent_kda (vendored in
tests/_naive_kda.py) to < 1e-5."""
import pytest
import torch
import torch.nn.functional as F

from _naive_kda import naive_recurrent_kda
from reference import kda_recurrence_ref


@pytest.mark.parametrize("H,K,G", [(1, 64, 1), (1, 64, 4), (1, 64, 64), (4, 32, 1), (4, 32, 4),
                                   (1, 32, 1), (1, 32, 32), (1, 16, 1), (1, 16, 16)])
@pytest.mark.parametrize("T", [64, 256])
@pytest.mark.parametrize("gate_center", [0.0, -5.0])
def test_reference_matches_naive(H, K, G, T, gate_center):
    """Headline shape (H=1, d_k=64), the E3 shape (H=4, d_k=32) and the stage-1b capacity probe
    (H=1, d_k=32 and 16, G in {1, d_k})."""
    torch.manual_seed(0)
    B, V = 2, K
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    q = F.normalize(q, p=2, dim=-1)  # q and k enter KDA L2-normalized
    k = F.normalize(k, p=2, dim=-1)
    g_small = gate_center + 0.01 * torch.randn(B, T, H, G)  # G independent gates per head
    g_small = torch.clamp(g_small, max=0.0)  # log-decay <= 0
    g = g_small.repeat_interleave(K // G, dim=-1)
    assert g.shape == (B,T,H,K)
    beta = torch.sigmoid(torch.randn(B, T, H))

    ours = kda_recurrence_ref(q, k, v, g, beta)
    expected, _ = naive_recurrent_kda(q, k, v, g, beta)
    assert ours.shape == expected.shape
    max_abs_error = (ours - expected).abs().max().item()
    assert max_abs_error < 1e-5, (f"H={H}, G={G}, T={T}, gate_center={gate_center}: "
                                  f"max error = {max_abs_error}")
