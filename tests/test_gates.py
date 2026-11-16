"""src/gates.py: half-lives and the H5 ablation (group masks, backend swap, baseline on the
ablation backend)."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gates import (
    ablate,
    ablation_masks,
    gate_stats,
    half_life,
    log_decays,
    run_ablation,
)
from model import ABLATED_LOG_DECAY, TinyLM


def constant_gate_model(G, bias, A, n_heads=1, d_k=64):
    """Gate projection zeroed, so g = -exp(A) * softplus(bias) at every token."""
    torch.manual_seed(0)
    model = TinyLM(d_model=32, n_heads=n_heads, d_k=d_k, d_v=d_k, G=G)
    with torch.no_grad():
        for layer in model.layers:
            layer.attn.gate_proj2.weight.zero_()
            layer.attn.gate_bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
            layer.attn.gate_A.fill_(A)
    return model


def tokens(n=4, T=32):
    """Random token ids over the whole vocabulary, fixed seed."""
    return np.random.default_rng(0).integers(1, 1313, size=(n, T))


def test_half_life_formula():
    assert half_life(math.log(0.5)) == pytest.approx(1.0)
    assert half_life(-math.log(2) / 69.0) == pytest.approx(69.0)


def test_init_half_life_is_69_tokens():
    model = TinyLM(d_model=32, G=8)
    with torch.no_grad():
        for layer in model.layers:
            layer.attn.gate_proj2.weight.zero_()
    stats = gate_stats(log_decays(model, tokens(), 2, "cpu"), d_k=64)

    assert stats["half_life"] == pytest.approx(
        math.log(2) / F.softplus(torch.tensor(-4.60)).item(), rel=1e-5)
    assert stats["half_life"] == pytest.approx(69.3, abs=0.1)


@pytest.mark.parametrize("G", [1, 4, 64])
def test_half_life_of_known_constant_gate(G):
    bias = np.linspace(-6.0, 1.0, G)
    model = constant_gate_model(G, bias, A=0.5)
    g = log_decays(model, tokens(), 2, "cpu")
    stats = gate_stats(g, d_k=64, n_sample=2)

    expected_group = math.log(2) / (math.exp(0.5) * np.log1p(np.exp(bias)))
    expected = np.repeat(expected_group, 64 // G)

    assert g.shape == (2, 4, 32, 1, G)
    np.testing.assert_allclose(stats["group_half_life"][:, 0], [expected_group] * 2, rtol=1e-5)
    np.testing.assert_allclose(stats["half_life"][:, 0], [expected] * 2, rtol=1e-5)
    assert stats["log_decay_sd"].max() < 1e-6
    np.testing.assert_allclose(stats["log_decay_quantiles"],
                               np.broadcast_to(stats["log_decay_mean"],
                                               stats["log_decay_quantiles"].shape),
                               rtol=1e-5)
    assert stats["median_alpha"] == pytest.approx(np.median(np.exp(-math.log(2) / expected)),
                                                  rel=1e-5)
    assert stats["sample"].dtype == np.float16 and stats["sample"].shape == (2, 2, 32, 1, G)


@pytest.mark.parametrize("n_groups,k", [(1, 1), (4, 1), (8, 1), (16, 3), (64, 12)])
def test_ablation_mask_sizes_and_ranking(n_groups, k):
    rng = np.random.default_rng(0)
    hl = np.stack([rng.permutation(n_groups) + 1.0, rng.permutation(n_groups) + 1.0])
    masks = ablation_masks(hl, np.random.default_rng(1))

    assert set(masks) == {"longest", "random", "shortest"}
    for layer in range(2):
        for mask in masks.values():
            assert mask[layer].sum() == k
        if n_groups == 1:
            continue
        assert hl[layer][masks["longest"][layer]].min() >= hl[layer][~masks["longest"][layer]].max()
        assert (hl[layer][masks["shortest"][layer]].max()
                <= hl[layer][~masks["shortest"][layer]].min())
        if n_groups >= 2 * k:
            assert not (masks["longest"][layer] & masks["shortest"][layer]).any()


def test_random_ablation_mask_is_seeded():
    hl = np.arange(128.0).reshape(2, 64)
    a = ablation_masks(hl, np.random.default_rng(5))["random"]
    b = ablation_masks(hl, np.random.default_rng(5))["random"]
    c = ablation_masks(hl, np.random.default_rng(6))["random"]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ablate_hits_whole_groups_and_restores():
    G = 16
    model = constant_gate_model(G, np.linspace(-6.0, 0.0, G), A=0.0)
    x = torch.randn(2, 8, 32)
    attn = model.layers[0].attn
    intact, intact_small = attn.compute_log_decay(x)

    mask = np.zeros((2, G), dtype=bool)
    mask[0, [1, 5, 9]] = True
    mask[1, [0]] = True
    with ablate(model, mask):
        g, g_small = attn.compute_log_decay(x)
        g1, _ = model.layers[1].attn.compute_log_decay(x)

    channels = np.repeat(mask[0], 64 // G)
    assert (g_small[..., 0, [1, 5, 9]] == ABLATED_LOG_DECAY).all()
    assert torch.equal(g[..., 0, torch.from_numpy(channels)],
                       torch.full_like(g[..., 0, torch.from_numpy(channels)], ABLATED_LOG_DECAY))
    assert torch.equal(g[..., 0, torch.from_numpy(~channels)],
                       intact[..., 0, torch.from_numpy(~channels)])
    assert ((g1[..., 0, :4] == ABLATED_LOG_DECAY).all()
            and (g1[..., 0, 4:] != ABLATED_LOG_DECAY).all())

    assert attn.ablate_groups is None and model.layers[1].attn.ablate_groups is None
    assert torch.equal(attn.compute_log_decay(x)[1], intact_small)


@pytest.mark.parametrize("G", [8])
def test_ablate_raises_below_G16(G):
    model = constant_gate_model(G, [-1.0] * G, A=0.0)
    with pytest.raises(ValueError, match="G >= 16"):
        with ablate(model, np.zeros((2, G), dtype=bool)):
            pass
    with pytest.raises(ValueError, match="G >= 16"):
        run_ablation(model, {}, [], np.zeros((2, G)), np.random.default_rng(0), 4, "cpu")
    assert model.layers[0].attn.ablate_groups is None


def test_ablate_swaps_chunk_for_recurrent_and_restores():
    model = constant_gate_model(64, [-1.0] * 64, A=0.0)
    for layer in model.layers:
        layer.attn.backend = "fla_chunk"
    with ablate(model, np.zeros((2, 64), dtype=bool)):
        assert all(layer.attn.backend == "fla_recurrent" for layer in model.layers)
    assert all(layer.attn.backend == "fla_chunk" for layer in model.layers)


def test_empty_ablation_reproduces_baseline_exactly():
    from evaluate import evaluate
    from tasks import TaskConfig, make_batch
    torch.manual_seed(0)
    model = TinyLM(d_model=32, n_heads=1, d_k=64, d_v=64, G=16)
    cfg = TaskConfig(seq_len=64, bands=[(4, 6), (10, 14)], band_ids=[0, 1], n_pairs=4)
    batch = make_batch(cfg, 8, np.random.default_rng([0, 0]))
    x = torch.from_numpy(batch["tokens"])

    model.eval()
    with torch.no_grad():
        logits = model(x)
        with ablate(model, np.zeros((2, 16), dtype=bool)):
            empty = model(x)
    assert torch.equal(logits, empty)

    hl = np.tile(np.arange(1.0, 17.0), (2, 1))
    res = run_ablation(model, batch, cfg.bands, hl, np.random.default_rng(0), 4, "cpu")
    assert res["intact"] == evaluate(model, batch, cfg.bands, 4, "cpu")


def test_ablation_baseline_uses_ablation_backend(monkeypatch):
    import gates
    model = constant_gate_model(16, [-1.0] * 16, A=0.0)
    for layer in model.layers:
        layer.attn.backend = "fla_chunk"
    seen = []

    def fake_evaluate(model, *args):
        seen.append({layer.attn.backend for layer in model.layers})
        return {"per_band": {0: {"acc": 0.5}}}

    monkeypatch.setattr(gates, "evaluate", fake_evaluate)
    run_ablation(model, {}, [0], np.ones((2, 16)), np.random.default_rng(0), 4, "cpu")
    assert seen == [{"fla_recurrent"}] * 4
    assert all(layer.attn.backend == "fla_chunk" for layer in model.layers)
