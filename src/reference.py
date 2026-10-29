import torch

def kda_recurrence_ref(q, k, v, g, beta, scale=None):
    """
    q, k:  [B, T, H, K] already L2-normalized
    v:     [B, T, H, V]
    g:     [B, T, H, K] log-decay, <= 0
    beta:  [B, T, H] in (0, 1)

    Returns:
        o: [B, T, H, V]
    """

    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    beta = beta.float()

    B, T, H, K = q.shape
    V = v.shape[-1]

    if scale is None:
        scale = K ** -0.5
    
    # S_0 = 0
    S = torch.zeros(B, H, K, V, dtype=torch.float32, device = q.device)
    outputs = []
    for t in range(T):
        q_t = q[:,t] # [B, H, K]
        k_t = k[:,t] # [B, H, K]
        v_t = v[:,t] # [B, H, V]
        g_t = g[:,t] # [B, H, K]
        beta_t = beta[:, t] # [B, H]

        decay = torch.exp(g_t) # [B, H, K]
        S = S * decay[..., None]

        current_value = torch.einsum("bhk,bhkv->bhv", k_t, S)

        error = v_t - current_value

        correction = torch.einsum("bhk,bhv->bhkv", k_t, error)

        S =(S + beta_t[..., None, None] * correction)

        o_t = scale * torch.einsum("bhk,bhkv->bhv", q_t, S)

        outputs.append(o_t)

    # [T, B, H, V] -> [B, T, H, V]
    return torch.stack(outputs, dim=1)

