"""Gate initialization and layer layout: the step-0 log-decay distribution is the same at every G
and d_k (KS tests), G must divide d_k, no weight decay on A and the gate bias, fla parity of
biases and the per-head output norm."""
import numpy as np
import pytest
import torch
from scipy.stats import ks_2samp

from model import GranularKDA, TinyLM, param_groups


def _step0_log_decays(G, seed, x):
    torch.manual_seed(seed)
    layer = GranularKDA(128, 1, 64, 64, G, "reference")
    with torch.no_grad():
        _, g_small = layer.compute_log_decay(x)  # before repeat_interleave
    return g_small.flatten().numpy()


def test_gate_initialization_distribution_G1_vs_G64():
    """Step-0 log-decays match across G (KS p > 0.05). G=1 is pooled over 64 init seeds, since the
    tokens of one init share one gate weight vector and are not independent draws; G=64 at seed 0
    already has 64 independent gate rows. Both are subsampled to n=5000. (Over 20 independent
    seed choices: p = 0.11-0.98.)"""
    x = torch.randn(8, 64, 128, generator=torch.Generator().manual_seed(123))
    rng = np.random.default_rng(0)
    g1 = np.concatenate([_step0_log_decays(1, seed, x) for seed in range(64)])
    g64 = _step0_log_decays(64, 0, x)
    assert len(g1) == len(g64) == 8 * 64 * 64
    result = ks_2samp(rng.choice(g1, 5000, replace=False), rng.choice(g64, 5000, replace=False))
    assert result.pvalue > 0.05, f"Initial log-decay distributions differ: KS p = {result.pvalue}"


def test_gate_initialization_distribution_G1_vs_G32_at_headline_d_k():
    """DEV-11 headline d_k=32: G=1 pooled over 64 seeds vs G=32 pooled over 2 seeds (64 rows)."""
    x = torch.randn(8, 64, 128, generator=torch.Generator().manual_seed(123))
    rng = np.random.default_rng(0)

    def log_decays(G, seed):
        torch.manual_seed(seed)
        layer = GranularKDA(128, 1, 32, 32, G, "reference")
        with torch.no_grad():
            return layer.compute_log_decay(x)[1].flatten().numpy()

    g1 = np.concatenate([log_decays(1, seed) for seed in range(64)])
    g32 = np.concatenate([log_decays(32, seed) for seed in range(2)])
    assert len(g1) == len(g32)
    result = ks_2samp(rng.choice(g1, 5000, replace=False), rng.choice(g32, 5000, replace=False))
    assert result.pvalue > 0.05, f"Initial log-decay distributions differ: KS p = {result.pvalue}"


def test_tinylm_forward_backward_cpu():
    """Forward pass, finite loss, backward, finite gradients."""
    torch.manual_seed(0)
    model = TinyLM(d_model=64, G=8)
    B, T = 2, 32
    tokens = torch.randint(low=1, high=1313, size=(B, T), dtype=torch.long)
    targets = torch.full((B, T), -100, dtype=torch.long)  # unscored by default
    targets[:, 5] = 1100
    targets[:, 15] = 1200
    targets[:, 25] = 1250

    logits, loss = model(tokens, targets)
    assert logits.shape == (B,T,1313)
    assert torch.isfinite(loss)

    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(gradients) > 0
    for grad in gradients:
        assert torch.isfinite(grad).all()


def test_all_G_values_forward_backward():
    """Every G in the grid runs forward and backward (d_k=64 and the DEV-11 headline d_k=32)."""
    for d_k, G in [(64, G) for G in [1, 2, 4, 8, 16, 64]] + [(32, G) for G in [1, 2, 4, 8, 16, 32]]:
        torch.manual_seed(0)
        model = TinyLM(d_model=64, d_k=d_k, d_v=d_k, G=G)
        tokens = torch.randint(1, 1313, (1, 16))
        targets = torch.full((1, 16), -100, dtype=torch.long)
        targets[0, 10] = 1100
        logits, loss = model(tokens, targets)
        assert logits.shape == (1, 16, 1313)
        assert torch.isfinite(loss)
        loss.backward()


@pytest.mark.parametrize("H,d_k,G", [(1, 64, 1), (1, 64, 2), (1, 64, 4), (1, 64, 8), (1, 64, 16),
                                     (1, 64, 64), (4, 32, 1), (4, 32, 2), (4, 32, 4), (4, 32, 32),
                                     (1, 32, 1), (1, 32, 32), (1, 16, 1), (1, 16, 16)])
def test_gate_init_constant_for_every_G_and_H(H, d_k, G):
    """No fla-style random init: b is -4.60 in every group and A is 0 in every head."""
    torch.manual_seed(0)
    layer = GranularKDA(128, H, d_k, d_k, G, "reference")
    assert layer.gate_bias.shape == (H * G,)
    assert layer.gate_A.shape == (H,)
    assert torch.all(layer.gate_bias == torch.tensor(-4.60))
    assert torch.all(layer.gate_A == 0)


def test_G_must_divide_d_k():
    with pytest.raises(ValueError):
        GranularKDA(128, 4, 32, 32, 64, "reference")
    with pytest.raises(ValueError):
        GranularKDA(128, 1, 16, 16, 32, "reference")


@pytest.mark.parametrize("d_k,G", [(32, 1), (32, 32), (16, 1), (16, 16), (16, 4)])
def test_repeat_factor_follows_d_k(d_k, G):
    """Stage-1b shapes: each of the G groups covers d_k // G channels."""
    torch.manual_seed(0)
    layer = GranularKDA(128, 1, d_k, d_k, G, "reference")
    with torch.no_grad():
        g, g_small = layer.compute_log_decay(torch.randn(2, 8, 128))
    assert g.shape == (2, 8, 1, d_k) and g_small.shape == (2, 8, 1, G)
    r = d_k // G
    assert torch.equal(g.view(2, 8, 1, G, r), g_small[..., None].expand(-1, -1, -1, -1, r))


def test_gate_initialization_distribution_independent_of_d_k():
    """The low-rank gate (d_model -> d_k -> G) has rank d_k; with fan-in-scaled init the step-0
    log-decays have the same distribution at d_k = 16 and 64 (G = 1, pooled over 64 seeds)."""
    x = torch.randn(8, 64, 128, generator=torch.Generator().manual_seed(123))
    rng = np.random.default_rng(0)

    def pooled(d_k):
        out = []
        for seed in range(64):
            torch.manual_seed(seed)
            layer = GranularKDA(128, 1, d_k, d_k, 1, "reference")
            with torch.no_grad():
                out.append(layer.compute_log_decay(x)[1].flatten().numpy())
        return rng.choice(np.concatenate(out), 5000, replace=False)

    result = ks_2samp(pooled(16), pooled(64))
    assert result.pvalue > 0.05, f"log-decay init depends on d_k: KS p = {result.pvalue}"


def test_gate_A_and_bias_excluded_from_weight_decay():
    """ndim >= 2 params get weight decay; biases, norm weights, A and gate bias do not."""
    model = TinyLM(G=8)
    decay, no_decay = param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in no_decay["params"]}
    decay_ids = {id(p) for p in decay["params"]}
    for layer in model.layers:
        assert id(layer.attn.gate_A) in no_decay_ids
        assert id(layer.attn.gate_bias) in no_decay_ids
        assert id(layer.attn.q_conv.conv.weight) in decay_ids
    assert id(model.embedding.weight) in decay_ids
    assert id(model.lm_head.weight) in decay_ids
    for name, p in model.named_parameters():
        assert (id(p) in decay_ids) == (p.ndim >= 2), name
    assert len(decay_ids) + len(no_decay_ids) == len(list(model.parameters()))


def test_bias_layout_matches_fla():
    """Only the output gate's second Linear has a bias (besides the gate bias b)."""
    layer = GranularKDA(128, 1, 64, 64, 8, "reference")
    for conv in [layer.q_conv, layer.k_conv, layer.v_conv]:
        assert conv.conv.bias is None
    assert layer.beta.bias is None
    assert layer.out.bias is None
    assert layer.output_gate_proj2.bias is not None


def test_output_norm_is_per_head():
    """RMSNorm over d_v per head: scaling one head's output does not change another head's."""
    torch.manual_seed(0)
    layer = GranularKDA(128, 4, 32, 32, 4, "reference")
    assert tuple(layer.output_norm.normalized_shape) == (32,)
    o = torch.randn(2, 8, 4, 32)
    scaled = o.clone()
    scaled[:, :, 0] *= 100.0
    out, out_scaled = layer.output_norm(o), layer.output_norm(scaled)
    assert torch.allclose(out[:, :, 1:], out_scaled[:, :, 1:])
