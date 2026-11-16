"""The KDA recurrence written out step by step in plain PyTorch.

This is the CPU backend, and the ground truth that the fast GPU kernels are tested against
(tests/test_reference_vs_naive.py, tests/test_reference_vs_fla.py). It loops over the sequence
one token at a time, so it is slow but easy to check by reading.
"""
import torch


def kda_recurrence_ref(q, k, v, g, beta, scale=None):
    """Reference KDA recurrence in fp32, starting from an empty memory (S_0 = 0).

    The memory S of a head is a [K, V] matrix: one row per key channel, one column per value
    channel. At each token t:
      decay   S <- S * exp(g_t)                    every key channel (row) fades at its own rate
      write   S <- S + beta_t * k_t (v_t - k_t^T S)^T   delta rule: store what the memory gets
                                                        wrong for this key
      read    o_t = scale * q_t^T S

    q, k:  [B, T, H, K] already L2-normalized
    v:     [B, T, H, V]
    g:     [B, T, H, K] log-decay, <= 0
    beta:  [B, T, H] in (0, 1), the write strength
    Returns o: [B, T, H, V], with scale = K^-0.5 by default.
    """
    q, k, v, g, beta = q.float(), k.float(), v.float(), g.float(), beta.float()
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** -0.5

    S = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device)
    outputs = []
    for t in range(T):
        q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]  # [B, H, K], [B, H, K], [B, H, V]
        # decay: exp(g) is in (0, 1], one factor per key channel
        S = S * torch.exp(g[:, t])[..., None]
        # write: error = the value minus what the memory currently returns for this key
        error = v_t - torch.einsum("bhk,bhkv->bhv", k_t, S)
        S = S + beta[:, t][..., None, None] * torch.einsum("bhk,bhv->bhkv", k_t, error)
        # read, after this token's write
        outputs.append(scale * torch.einsum("bhk,bhkv->bhv", q_t, S))

    return torch.stack(outputs, dim=1)  # [B, T, H, V]
