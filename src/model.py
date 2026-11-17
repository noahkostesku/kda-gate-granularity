"""
The model is an SLM whose attention layer is Kimi Delta Attention (KDA) with G
decay gates per head.

Each head keeps a memory matrix S. At every token each key channel (a row of S) is multiplied by
exp(g) for a learned log-decay g <= 0, then the delta rule writes the current value under the
current key (reference.py has the exact steps). The d_k channels of a head are split into G
groups that share one gate. G = 1 is one decay per head (Gated DeltaNet) and G = d_k is one per
channel (KDA). Nothing else in the model depends on G.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from reference import kda_recurrence_ref
from tasks import IGNORE_INDEX, VOCAB_SIZE

# softplus(-4.60) ~ 0.010, so every channel starts at a half-life of ~69 tokens
# the same at every G, unlike fla's random init, which would give G = d_k a spread of timescales
GATE_BIAS_INIT = -4.60
ABLATED_LOG_DECAY = -20.0 # H5, keeps exp(-20) ~ 2e-9 per token, so the group forgets at once
CONV_KERNEL = 4 # tokens seen by the causal convolution on q, k and v
MLP_HIDDEN = 344 # SwiGLU width, 8/3 * d_model rounded up to a multiple of 8
BACKENDS = ("reference", "fla_chunk", "fla_recurrent") # CPU ground truth, GPU training, GPU eval


class CausalDepthwiseConv1d(nn.Module):
    """Per-channel convolution over time that only looks back, [B, T, C] -> [B, T, C]"""

    def __init__(self, channels: int, kernel_size: int = CONV_KERNEL):
        super().__init__()
        self.kernel_size = kernel_size
        # no bias, as in fla's ShortConvolution
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def forward(self, x):
        """x [B, T, C] -> [B, T, C]"""
        x = x.transpose(1, 2)
        # pad on the left only, so token t never sees later tokens
        x = F.pad(x, (self.kernel_size - 1, 0))
        return self.conv(x).transpose(1, 2)


class SwiGLU(nn.Module):
    """The MLP of each block, out_proj(silu(gate) * value), no biases"""

    def __init__(self, d_model: int, hidden_dim: int = MLP_HIDDEN):
        super().__init__()
        self.in_proj = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.out_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]"""
        
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * value)


def recurrence(q, k, v, g, beta, backend: str):
    """Run the KDA recurrence on the chosen backend, returns o [B, T, H, d_v]"""

    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "reference":
        return kda_recurrence_ref(q, k, v, g, beta)

    # fla needs a GPU (Triton), so it is imported only here and never on the CPU path
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    # under autocast q, k, v go to bf16 while g and beta stay fp32
    if torch.is_autocast_enabled(q.device.type):
        dtype = torch.get_autocast_dtype(q.device.type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    g, beta = g.float().contiguous(), beta.float().contiguous()
    # inputs arrive normalized and activated, so fla's own preprocessing is off
    kwargs = dict(scale=q.shape[-1] ** -0.5, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False)
    if backend == "fla_chunk":
        # tested down to log-decay -10 per token and can overflow near -20 (safe_gate off)
        # 11 runs went below -10 and match the fp32 reference within 1 point (DEVIATIONS.md (e))
        # the H5 ablation at -20 runs on fla_recurrent instead (DEV-9)
        o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, safe_gate=False, **kwargs)
    else:
        if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta)):
            raise RuntimeError("fla_recurrent has no backward in fla 0.6.0; use fla_chunk to train instead")
        o, _ = fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, **kwargs)
    return o


class GranularKDA(nn.Module):
    """KDA layer with G decay gates per head, each shared by d_k // G key channels"""

    def __init__(self, d_model: int = 128, n_heads: int = 1, d_k: int = 64, d_v: int = 64, G: int = 8, backend: str = "reference"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.G = G
        self.backend = backend

        # every group has d_k // G channels, so G must divide d_k
        if d_k % G != 0:
            raise ValueError(f"G={G} must divide d_k={d_k}")

        # q, k, v projections, each followed by a short causal convolution
        self.q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v = nn.Linear(d_model, n_heads * d_v, bias=False)

        self.q_conv = CausalDepthwiseConv1d(n_heads * d_k)
        self.k_conv = CausalDepthwiseConv1d(n_heads * d_k)
        self.v_conv = CausalDepthwiseConv1d(n_heads * d_v)

        # the decay gate, the only part G changes
        # raw = low-rank map d_model -> d_k -> H*G, one value per group
        # g = -exp(A) * softplus(raw + b) <= 0, so memory can only fade
        self.gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        self.gate_proj2 = nn.Linear(d_k, n_heads * G, bias=False)
        self.gate_bias = nn.Parameter(torch.full((n_heads * G,), GATE_BIAS_INIT))  # b [H*G]
        self.gate_A = nn.Parameter(torch.zeros(n_heads))  # A [H]

        # H5 only (gates.ablate), a bool mask [H*G] of groups forced to ABLATED_LOG_DECAY
        self.ablate_groups = None

        # write strength of the delta rule, one value per head and token
        self.beta = nn.Linear(d_model, n_heads, bias=False)

        # output gate, scales the read-out before the final projection
        self.output_gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        # the only projection with a bias, as in fla's KimiDeltaAttention
        self.output_gate_proj2 = nn.Linear(d_k, n_heads * d_v, bias=True)

        # per-head RMSNorm over d_v, as in fla
        self.output_norm = nn.RMSNorm(d_v)
        self.out = nn.Linear(n_heads * d_v, d_model, bias=False)

    def compute_log_decay(self, x):
        """Log-decays per channel g [B, T, H, d_k] and per group g_small [B, T, H, G]"""

        B, T, _ = x.shape
        raw = self.gate_proj2(self.gate_proj1(x)) + self.gate_bias
        raw = raw.view(B, T, self.n_heads, self.G)
        A = self.gate_A.view(1, 1, self.n_heads, 1)
        g_small = -torch.exp(A) * F.softplus(raw)

        # H5, overwrite the masked groups so they forget at once
        if self.ablate_groups is not None:
            mask = self.ablate_groups.view(self.n_heads, self.G)
            g_small = g_small.masked_fill(mask, ABLATED_LOG_DECAY)

        # copy each group's log-decay to its d_k // G channels
        g = g_small.repeat_interleave(self.d_k // self.G, dim=-1)
        return g, g_small

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]"""

        B, T, _ = x.shape

        # project, convolve and SiLU, then split into heads
        q = F.silu(self.q_conv(self.q(x))).view(B, T, self.n_heads, self.d_k)
        k = F.silu(self.k_conv(self.k(x))).view(B, T, self.n_heads, self.d_k)
        v = F.silu(self.v_conv(self.v(x))).view(B, T, self.n_heads, self.d_v)
        # unit-length queries and keys, as in KDA
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        g, _ = self.compute_log_decay(x)
        beta = torch.sigmoid(self.beta(x))  # [B, T, H]

        o = recurrence(q, k, v, g, beta, self.backend)  # [B, T, H, d_v]
        o = self.output_norm(o).reshape(B, T, self.n_heads * self.d_v)

        output_gate = torch.sigmoid(self.output_gate_proj2(self.output_gate_proj1(x)))
        return self.out(o * output_gate)


class TinyBlock(nn.Module):
    """Pre-norm block, KDA layer then SwiGLU MLP, each with a residual connection"""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, G: int, backend: str, mlp_hidden: int = MLP_HIDDEN):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = GranularKDA(d_model, n_heads, d_k, d_v, G, backend)
        self.mlp_norm = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]"""

        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class TinyLM(nn.Module):
    """Embedding, n_layers blocks, final RMSNorm and an output layer scoring every token"""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128, n_heads: int = 1, d_k: int = 64, d_v: int = 64, G: int = 8, 
                 backend: str = "reference", n_layers: int = 2, mlp_hidden: int = MLP_HIDDEN):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TinyBlock(d_model, n_heads, d_k, d_v, G, backend, mlp_hidden) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens, targets=None):
        """Logits [B, T, vocab], plus the cross-entropy over scored positions if targets are given"""

        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        if targets is None:
            return logits

        # the loss is computed in fp32 even under bf16 autocast
        loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=IGNORE_INDEX)
        return logits, loss


def param_groups(model: nn.Module, weight_decay: float):
    """AdamW groups, weight decay on matrices only (not biases, norm weights, A or the gate bias)"""

    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
