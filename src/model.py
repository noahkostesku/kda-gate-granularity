import torch.nn.functional as F
import torch.nn as nn
import torch

from reference import kda_recurrence_ref

class CasualDepthwiseConv1d(nn.Module):
    """
    Depthwise causal Conv1d over the sequence dimension.

    Input:
        x [B, T, C]

    Output:
        [B, T, C]

    Causal means token t never sees tokens > t.
    """
    def __init__(self, channels: int, kernel_size: int =4):
        super().__init__()
        self.kernel_size = kernel_size

        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=kernel_size, groups=channels)

    def forward(self, x):
        # [B,T, C] -> [B,C, T]
        x = x.transpose(1,2)

        # pad only on the left so future tokens are never invisible
        x = F.pad(x, (self.kernel_size-1, 0))
        x = self.conv(x)

        # [B,C,T] -> [B,T,C]
        return x.transpose(1, 2)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int =344):
        super().__init__()

        self.in_proj = nn.Linear(d_model, hidden_dim *2, bias=False)
        self.out_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        x = F.silu(gate) * value
        return self.out_proj(x)
class GranularKDA(nn.Module):
    def __init__(self, d_model: int =120, n_heads: int = 1, d_k: int= 64, d_v: int =64, G: int = 8, backend:str = "reference"):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.G = G
        self.backend = backend

        # G must divide d_k bc we later repeat each group
        if d_k % G != 0:
            raise ValueError(f"G={G} must divide d_k={d_k}")

        self.q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v = nn.Linear(d_model, n_heads * d_v, bias=False)

        self.q_conv = CasualDepthwiseConv1d(n_heads * d_k, kernel_size=4)
        self.k_conv = CasualDepthwiseConv1d(n_heads * d_k, kernel_size=4)
        self.v_conv = CasualDepthwiseConv1d(n_heads * d_v, kernel_size=4)

        self.gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        self.gate_proj2 = nn.Linear(d_k, n_heads*G, bias=False)

        # b shape [H * G], initialized to -4.60
        self.gate_bias = nn.Parameter(torch.full((n_heads*G,), -4.60))

        # A shape [H], initialized to zero
        self.gate_A = nn.Parameter(torch.zeros(n_heads))

        self.beta = nn.Linear(d_model, n_heads)

        self.output_gate_proj1 = nn.Linear(d_model, d_k, bias=False)
        self.output_gate_proj2 = nn.Linear(d_k, n_heads * d_v, bias=True)

        self.output_norm = nn.RMSNorm(n_heads * d_v)
        self.out = nn.Linear(n_heads * d_v, d_model)


    def compute_log_decay(self, x):
        """
        Compute log-decay g.

        Before expansion:
            [B,T,H,G]

        After repeat_interleave:
            [B,T,H,d_k]
        """
        B, T, _ = x.shape

        # d_model -> d_k
        raw = self.gate_proj1(x)

        #d_k -> H*G
        raw = self.gate_proj2(raw)

        # added learned bias b
        raw = raw + self.gate_bias

        # [B,T,H*G] -> [B,T,H,G]
        raw = raw.view(B,T, self.n_heads, self.G)

        # A: [H], reshape so broadcasting works over B,T,G
        A = self.gate_A.view(1,1,self.n_heads,1)

        # g = -exp(A) * softplus(raw*b)
        g_small = (-torch.exp(A) * F.softplus(raw))

        #expand G group to d_k channels
        repeats = self.d_k // self.G

        g= g_small.repeat_interleave(repeats, dim=-1)

        return g, g_small

    def forward(self, x):
        B, T, _ = x.shape

        q = self.q(x)
        k= self.k(x)
        v = self.v(x)

        q = F.silu(self.q_conv(q))
        k = F.silu(self.k_conv(k))
        v = F.silu(self.v_conv(v))

        q = q.view(B, T, self.n_heads, self.d_k)
        k = k.view(B, T, self.n_heads, self.d_k)
        v = v.view(B, T, self.n_heads, self.d_v)

        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        g,_ = self.compute_log_decay(x)

        beta = torch.sigmoid(self.beta(x))

        # Shape: [B,T,H]

        if self.backend =="reference":
            o= kda_recurrence_ref(q, k, v, g, beta)
        elif self.backend.startswith("fla_"):
            # IMPORTANT:
            # Do not import FLA globally.
            #
            # Noah adds the GPU implementation here later.
            raise NotImplementedError(
                "FLA backend is handled by Noah's GPU implementation."
            )
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        # o : [B,T, H, d_v]
        o = o.reshape(B, T, self.n_heads*self.d_v)
        o = self.output_norm(o)

        output_gate = self.output_gate_proj1(x)
        output_gate = self.output_gate_proj2(output_gate)
        output_gate = torch.sigmoid(output_gate)

        o = o * output_gate

        return self.out(o)

# one TinyLM block
class TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v:int , G: int, backend: str, mlp_hidden: int = 344):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = GranularKDA(d_model, n_heads, d_k, d_v, G, backend)

        self.mlp_norm = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)

    def forward(self, x):

        # attention residual
        x = x + self.attn(self.attn_norm(x))

        #MLP resid
        x = x + self.mlp(self.mlp_norm(x))

        return x

# Tiny language model
class TinyLM(nn.Module):

    def __init__(self,
                 vocab_size: int = 1313,
                 d_model: int= 128,
                 n_heads: int =1,
                 d_k: int = 64,
                 d_v: int = 64,
                 G: int =8,
                 backend:str = "reference",
                 n_layers: int = 2,
                 mlp_hidden:int = 344):
        super().__init__()

        self.vocab_size = vocab_size

        # token embedding
        self.embedding = nn.Embedding(vocab_size, d_model)

        self.layers = nn.ModuleList([
            TinyBlock(d_model, n_heads, d_k, d_v, G, backend, mlp_hidden) for _ in range(n_layers)
        ])

        self.final_norm = nn.RMSNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens, targets=None):
        #tokens: [B,T]

        x = self.embedding(tokens)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        logits = self.lm_head(x) # [B,T,vocab_size]

        # if no targets supplied, just return logits
        if targets is None: return logits

        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100)
        
        return logits, loss


