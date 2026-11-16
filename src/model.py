"""The model: a tiny language model whose attention layer is Kimi Delta Attention (KDA) with an
adjustable number of forgetting gates.

A KDA layer keeps a memory matrix S for each head. At every token the memory decays, the current
value is written under the current key, and the query reads a value back (reference.py spells out
the three steps). How fast a key channel (a row of S) fades is set by its log-decay g <= 0: the
channel is multiplied by exp(g) at every token, so its half-life is ln 2 / -g tokens. A small
"gate" network computes g from the input, so the model learns what to forget and how fast.

The study's dial is G, the number of independent decay gates per head. The d_k key channels of a
head are split into G equal groups, and all channels in a group share one gate. G = 1 is one
forgetting rate per head (as in Gated DeltaNet); G = d_k is one per channel (as in KDA). Nothing
else in the layer depends on G.

Classes: GranularKDA (the layer), TinyBlock (layer + MLP) and TinyLM (embedding, 2 blocks, output
head). train.py builds TinyLM. The recurrence itself runs on the pure-PyTorch reference
(reference.py, CPU) or on the Triton GPU kernels of the flash-linear-attention library ("fla"),
chosen by `backend`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from reference import kda_recurrence_ref
from tasks import IGNORE_INDEX, VOCAB_SIZE

# Starting value of the gate bias b: softplus(-4.60) ~= 0.010, so every channel starts at a
# log-decay of about -0.010 (it keeps ~99.0 % per token, a half-life of ~69 tokens). Every group
# gets the same value and A starts at 0. fla's default (random A and bias) would give a G = d_k
# model a spread of timescales at step 0 for free, an advantage over G = 1
# (tests/test_gate_init.py).
GATE_BIAS_INIT = -4.60
# H5 ablation: an ablated group gets log-decay -20, so it keeps exp(-20) ~ 2e-9 of its content per
# token. In effect the channel forgets everything at every step.
ABLATED_LOG_DECAY = -20.0
# Width, in tokens, of the small causal convolution applied to queries, keys and values.
CONV_KERNEL = 4
# Hidden width of the SwiGLU MLP: about 8/3 * d_model (128 -> 341.3), rounded up to a multiple of
# 8. Fixed by the original design; it does not depend on d_k.
MLP_HIDDEN = 344
# Where the recurrence runs. "reference": reference.py (CPU, slow, the ground truth).
# "fla_chunk": fla's chunked GPU kernel, the one used for training. "fla_recurrent": fla's
# step-by-step GPU kernel, forward pass only, used for the H5 ablation.
BACKENDS = ("reference", "fla_chunk", "fla_recurrent")


class CausalDepthwiseConv1d(nn.Module):
    """A short convolution over time that only looks backwards, [B, T, C] -> [B, T, C].

    Depthwise: each channel is filtered on its own. Causal: the output at token t uses tokens
    t - 3 .. t (kernel 4) and never a later token.
    """

    def __init__(self, channels: int, kernel_size: int = CONV_KERNEL):
        super().__init__()
        self.kernel_size = kernel_size
        # no bias term, to match fla's ShortConvolution layer
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def forward(self, x):
        """x [B, T, C] -> [B, T, C]."""
        x = x.transpose(1, 2)
        # pad on the left only, so token t never sees tokens t + 1, t + 2, ...
        x = F.pad(x, (self.kernel_size - 1, 0))
        return self.conv(x).transpose(1, 2)


class SwiGLU(nn.Module):
    """The MLP of each block (SwiGLU, no bias terms).

    The input is projected to two halves, "gate" and "value"; the output is
    out_proj(silu(gate) * value).
    """

    def __init__(self, d_model: int, hidden_dim: int = MLP_HIDDEN):
        super().__init__()
        self.in_proj = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.out_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]."""
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * value)


def recurrence(q, k, v, g, beta, backend: str):
    """Run the KDA recurrence on the chosen backend and return the read-outs o [B, T, H, d_v].

    Every backend gets the same prepared inputs, laid out [B, T, H, K] (batch, time, heads,
    channels): q and k L2-normalized, the log-decay g <= 0, and the write strength beta after its
    sigmoid. The fla kernels (fla-core 0.6.0) therefore run with their own preprocessing off, at
    scale d_k^-0.5. fla_chunk has gradients, so it trains; fla_recurrent has no backward pass in
    0.6.0 and is for evaluation only. Under autocast q, k and v go to bf16 while g and beta stay
    in fp32; both kernels keep the memory state in fp32 (the chunk kernel stores its per-chunk
    snapshots in the input dtype).
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "reference":
        return kda_recurrence_ref(q, k, v, g, beta)

    # The only place fla is imported. Importing it pulls in Triton, which needs a GPU, so the CPU
    # path must never reach this line.
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    if torch.is_autocast_enabled(q.device.type):
        dtype = torch.get_autocast_dtype(q.device.type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    g, beta = g.float().contiguous(), beta.float().contiguous()
    kwargs = dict(scale=q.shape[-1] ** -0.5, use_qk_l2norm_in_kernel=False,
                  use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False)
    if backend == "fla_chunk":
        # safe_gate is off. The chunk kernel is tested against the reference down to a log-decay
        # of -10 per token (tests/test_reference_vs_fla.py) and can overflow near -20. Training
        # went beyond that: 11 main-study runs learned gate groups with a mean below -10.
        # Re-scored on the fp32 reference they match their recorded accuracies within 1 point
        # (analysis/exploratory/kernel_range_check.py; DEVIATIONS.md, Observations (g)).
        # The H5 ablation (log-decay -20) runs on fla_recurrent instead (gates.ablate, DEV-9).
        o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, safe_gate=False, **kwargs)
    else:
        if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta)):
            raise RuntimeError("fla_recurrent has no backward in fla 0.6.0; use fla_chunk to train")
        o, _ = fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, **kwargs)
    return o


class GranularKDA(nn.Module):
    """KDA layer with G independent decay gates per head, each shared by d_k // G key channels.

    G = 1 is one decay per head (Gated DeltaNet-style); G = d_k is one per channel (KDA). Every
    other part of the layer is identical across G. The d_k = d_v = 64 defaults are the original
    design's; train.py always passes model.head_dim (32 at the headline, DEV-11).

    Shapes: B = batch, T = sequence length, H = n_heads, d_k = key/query width per head,
    d_v = value width per head.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 1, d_k: int = 64, d_v: int = 64,
                 G: int = 8, backend: str = "reference"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.G = G
        self.backend = backend

        # each of the G groups covers d_k // G channels, so G has to divide d_k
        if d_k % G != 0:
            raise ValueError(f"G={G} must divide d_k={d_k}")

        # query, key and value projections, each followed by a short causal convolution
        self.q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v = nn.Linear(d_model, n_heads * d_v, bias=False)

        self.q_conv = CausalDepthwiseConv1d(n_heads * d_k)
        self.k_conv = CausalDepthwiseConv1d(n_heads * d_k)
        self.v_conv = CausalDepthwiseConv1d(n_heads * d_v)

        # The decay gate, the part G controls. A low-rank map d_model -> d_k -> H*G gives one raw
        # number per group, and the log-decay is g = -exp(A) * softplus(raw + b). softplus keeps
        # g <= 0 (memory can fade, never grow); A is a learned per-head scale.
        self.gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        self.gate_proj2 = nn.Linear(d_k, n_heads * G, bias=False)
        self.gate_bias = nn.Parameter(torch.full((n_heads * G,), GATE_BIAS_INIT))  # b [H*G]
        self.gate_A = nn.Parameter(torch.zeros(n_heads))  # A [H]

        # Evaluation only (gates.ablate): a bool mask [H*G]; the marked groups are forced to
        # ABLATED_LOG_DECAY. None during training and ordinary evaluation.
        self.ablate_groups = None

        # write strength: how strongly the delta rule writes at each token, one number per head
        self.beta = nn.Linear(d_model, n_heads, bias=False)

        # output gate: scales the read-out before the final projection
        self.output_gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        # the one projection with a bias, as in fla's KimiDeltaAttention
        # (DEVIATIONS.md: layer details)
        self.output_gate_proj2 = nn.Linear(d_k, n_heads * d_v, bias=True)

        # normalize each head's read-out over its d_v values, as fla does
        self.output_norm = nn.RMSNorm(d_v)
        self.out = nn.Linear(n_heads * d_v, d_model, bias=False)

    def compute_log_decay(self, x):
        """Log-decays for the input x [B, T, d_model].

        Returns (g, g_small): g is per channel, [B, T, H, d_k], the form the recurrence needs;
        g_small is per group, [B, T, H, G], the form the gate analysis uses. g is g_small with
        each group's value copied to its d_k // G channels.
        """
        B, T, _ = x.shape
        raw = self.gate_proj2(self.gate_proj1(x)) + self.gate_bias
        raw = raw.view(B, T, self.n_heads, self.G)
        A = self.gate_A.view(1, 1, self.n_heads, 1)
        g_small = -torch.exp(A) * F.softplus(raw)

        # H5 ablation: overwrite the masked groups with a decay that forgets at once
        if self.ablate_groups is not None:
            mask = self.ablate_groups.view(self.n_heads, self.G)
            g_small = g_small.masked_fill(mask, ABLATED_LOG_DECAY)

        # copy each group's log-decay to all of its channels
        g = g_small.repeat_interleave(self.d_k // self.G, dim=-1)
        return g, g_small

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]."""
        B, T, _ = x.shape

        # queries, keys, values: project, convolve, SiLU, then split into heads
        q = F.silu(self.q_conv(self.q(x))).view(B, T, self.n_heads, self.d_k)
        k = F.silu(self.k_conv(self.k(x))).view(B, T, self.n_heads, self.d_k)
        v = F.silu(self.v_conv(self.v(x))).view(B, T, self.n_heads, self.d_v)
        # scale queries and keys to unit length (L2 norm), as in KDA
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        g, _ = self.compute_log_decay(x)
        beta = torch.sigmoid(self.beta(x))  # [B, T, H]

        o = recurrence(q, k, v, g, beta, self.backend)  # [B, T, H, d_v]
        o = self.output_norm(o).reshape(B, T, self.n_heads * self.d_v)

        output_gate = torch.sigmoid(self.output_gate_proj2(self.output_gate_proj1(x)))
        return self.out(o * output_gate)


class TinyBlock(nn.Module):
    """One transformer-style block: KDA layer, then MLP.

    Each sub-layer normalizes its input first (pre-norm) and adds its output back to the input
    (a residual connection).
    """

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, G: int, backend: str,
                 mlp_hidden: int = MLP_HIDDEN):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = GranularKDA(d_model, n_heads, d_k, d_v, G, backend)
        self.mlp_norm = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]."""
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class TinyLM(nn.Module):
    """The whole model: embedding -> n_layers TinyBlocks -> RMSNorm -> lm_head.

    lm_head turns each position's vector into one score (logit) per token of the task vocabulary.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128, n_heads: int = 1,
                 d_k: int = 64, d_v: int = 64, G: int = 8, backend: str = "reference",
                 n_layers: int = 2, mlp_hidden: int = MLP_HIDDEN):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TinyBlock(d_model, n_heads, d_k, d_v, G, backend, mlp_hidden) for _ in range(n_layers)
        ])
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens, targets=None):
        """tokens [B, T] -> logits [B, T, vocab].

        With targets [B, T], returns (logits, loss): the cross-entropy over the scored positions
        only (positions whose target is IGNORE_INDEX are skipped).
        """
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        if targets is None:
            return logits

        # the loss is computed in fp32 even when the model runs in bf16 (autocast)
        loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size), targets.reshape(-1),
                               ignore_index=IGNORE_INDEX)
        return logits, loss


def param_groups(model: nn.Module, weight_decay: float):
    """Split the parameters into the two groups AdamW needs.

    Weight decay applies to every parameter with 2 or more dimensions (linear layers, embedding,
    output head, conv kernels). It does not apply to 1-D parameters: biases, norm weights, and
    the gate's A and bias.
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
