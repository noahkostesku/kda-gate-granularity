import torch
from scipy.stats import ks_2samp
from model import GranularKDA, TinyLM

def test_gate_parameters_initialized_correctly():
    """
    Check:
        b = -4.60
        A = 0
    """

    model = GranularKDA(128, 1, 64, 64, 8,"reference")

    # gate bias b
    expected_bias = torch.full_like(model.gate_bias, -4.60)
    assert torch.allclose(model.gate_bias, expected_bias)

    # A
    expected_A = torch.zeros_like(model.gate_A)
    assert torch.allclose(model.gate_A, expected_A)


def test_gate_initialization_distribution_G1_vs_G64():
    """
    At initialization, G=1 and G=64 log-decays should come
    from the same distribution.

    IMPORTANT:
    Compare g_small BEFORE repeat_interleave.
    """

    # G = 1 model
    torch.manual_seed(0)
    model_g1 = GranularKDA(128, 1, 64, 64, 1,"reference")

    # G = 64 model
    torch.manual_seed(0)
    model_g64 = GranularKDA(128, 1, 64, 64, 64,"reference")

    # Use the same input for both models.
    torch.manual_seed(123)

    x = torch.randn(32, 64, 128) # batch, seq len, d_model

    # compute_log_decay returns: g = [B,T,H,d_k], g_small = [B,T,H,G]

    _, g1_small = model_g1.compute_log_decay(x)
    _, g64_small = model_g64.compute_log_decay(x)

    # Convert to flat NumPy arrays for scipy.
    g1_values = g1_small.detach().cpu().flatten()
    g64_values = g64_small.detach().cpu().flatten()

    # G=64 has 64x more values than G=1.
    # Take an equally sized deterministic sample for a fair KS comparison.
    sample_gen = torch.Generator().manual_seed(0)

    indices = torch.randperm(g64_values.numel(),generator=sample_gen)[:g1_values.numel()]

    g64_sample = g64_values[indices]

    # Convert to NumPy for scipy
    g1_values = g1_values.numpy()
    g64_sample = g64_sample.numpy()

    result = ks_2samp(g1_values, g64_sample)

    assert result.pvalue > 0.05, (
        "Initial log-decay distributions differ: "
        f"KS p-value = {result.pvalue}"
    )


def test_granular_kda_forward_shape():
    """
    GranularKDA should map:    [B,T,d_model] -> [B,T,d_model]
    """

    torch.manual_seed(0)
    model = GranularKDA(64, 1, 64, 64, 8,"reference")

    x = torch.randn(2,32,64) # batch, seq len, d_model

    output = model(x)

    assert output.shape == (2,32,64)


def test_tinylm_forward_backward_cpu():
    """
    TinyLM should:
        1. run a forward pass
        2. produce finite loss
        3. successfully backpropagate
        4. produce gradients
    """

    torch.manual_seed(0)

    model = TinyLM(
        vocab_size=1313,
        d_model=64,
        n_heads=1,
        d_k=64,
        d_v=64,
        G=8,
        backend="reference",
        n_layers=2,
        mlp_hidden=344,
    )

    B = 2
    T = 32

    # Random valid token IDs.
    tokens = torch.randint(low=1, high=1313, size=(B, T), dtype=torch.long)

    # Ignore every position by default.
    targets = torch.full((B, T), -100, dtype=torch.long)

    # Give a few positions real targets.
    targets[:, 5] = 1100
    targets[:, 15] = 1200
    targets[:, 25] = 1250

    # Forward
    logits, loss = model(tokens,targets)

    assert logits.shape == (B,T,1313)

    assert torch.isfinite(loss)

    # Backward
    loss.backward()

    # At least one trainable parameter must have a gradient.
    gradients = [param.grad for param in model.parameters() if param.requires_grad and param.grad is not None]

    assert len(gradients) > 0

    # All gradients that exist should be finite.
    for grad in gradients:
        assert torch.isfinite(grad).all()


def test_all_G_values_forward_backward():
    """
    Make sure every experimental G value works.
    """

    for G in [1, 2, 4, 8, 16, 64]:
        torch.manual_seed(0)

        model = TinyLM(
            vocab_size=1313,
            d_model=64,
            n_heads=1,
            d_k=64,
            d_v=64,
            G=G,
            backend="reference",
            n_layers=2,
            mlp_hidden=344,
        )

        tokens = torch.randint(1,1313,(1, 16))

        targets = torch.full((1, 16), -100, dtype=torch.long)

        targets[0, 10] = 1100

        logits, loss = model(tokens, targets)

        assert logits.shape == (1, 16, 1313)
        assert torch.isfinite(loss)

        loss.backward()