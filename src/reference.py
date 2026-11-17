"""
The KDA recurrence written out one token at a time in pure PyTorch.

It is the CPU backend and the ground truth the GPU kernels are tested against. Slow, but easy to
check by reading.
"""
import torch


def kda_recurrence_ref(q, k, v, g, beta, scale=None):
    """KDA read-outs o [B, T, H, V] in fp32 from an empty memory, with scale = K^-0.5 by default"""

    # q, k [B, T, H, K] are L2-normalized, v [B, T, H, V], g [B, T, H, K] <= 0, beta [B, T, H]
    q, k, v, g, beta = q.float(), k.float(), v.float(), g.float(), beta.float()
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** -0.5

    S = torch.zeros(B, H, K, V, dtype=torch.float32, device=q.device)  # memory, one row per key channel
    outputs = []
    for t in range(T):
        q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]  # [B, H, K], [B, H, K], [B, H, V]
        # decay, S <- S * exp(g_t), each key channel fades at its own rate
        S = S * torch.exp(g[:, t])[..., None]
        # write (delta rule), S <- S + beta_t * k_t (v_t - k_t^T S)^T, store what the memory gets wrong
        error = v_t - torch.einsum("bhk,bhkv->bhv", k_t, S)
        S = S + beta[:, t][..., None, None] * torch.einsum("bhk,bhv->bhkv", k_t, error)
        # read, o_t = scale * q_t^T S, after this token's write
        outputs.append(scale * torch.einsum("bhk,bhkv->bhv", q_t, S))

    return torch.stack(outputs, dim=1)  # [B, T, H, V]
