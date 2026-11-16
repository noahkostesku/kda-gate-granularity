"""Reference vs fla kernels (GPU only). Skips without CUDA or fla.

fla is never imported here: the kernels are reached through model.recurrence, whose fla_*
branch imports fla lazily. Pass conditions: forward max-abs error < max(abs_tol, rel_tol *
max|o_ref|) with abs_tol 1e-3 / rel_tol 3e-3 (fp32) and 2e-2 / 6e-2 (bf16) (DEV-12: |o| grows as
d_k shrinks, scale d_k^-0.5); gradient relative error < 1e-2; G in {1, 4, 64}, T in {64, 256}, gates
including near-0 and near-1 decays. Also the E3 shape (H=4, d_k=32) and the stage-1b capacity
probe (H=1, d_k=d_v in {32, 16}, G in {1, d_k}): fla-core 0.6.0 has no head-dim check (blocks are
masked, tl.dot tiles padded to >= 16), but its own KDA tests never run chunk_kda below D=60.

fused_recurrent_kda has no backward in fla 0.6.0, so gradients are checked on fla_chunk only
(fla_recurrent is eval-only). The bf16 case uses the model's dtype mix: q/k/v in bf16,
g and beta in fp32; the reference gets the same bf16-rounded q/k/v upcast to fp32.
"""
import importlib.util

import pytest
import torch
import torch.nn.functional as F

from model import TinyLM, recurrence
from reference import kda_recurrence_ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("fla") is None,
    reason="needs CUDA and flash-linear-attention",
)

FWD_TOL = {torch.float32: 1e-3, torch.bfloat16: 2e-2}  # absolute floor
FWD_RTOL = {torch.float32: 3e-3, torch.bfloat16: 6e-2}  # DEV-12: relative to max|o_ref|
GRAD_RTOL = 1e-2


def make_inputs(G, T, log_decay, dtype, B=2, H=1, K=64, V=64):
    """Leaf tensors (q, k, v, g, beta): q/k/v in dtype, g and beta in fp32."""
    torch.manual_seed(0)
    q = F.normalize(torch.randn(B, T, H, K, device="cuda"), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device="cuda"), dim=-1)
    v = torch.randn(B, T, H, V, device="cuda")
    g_small = (log_decay + 0.01 * torch.randn(B, T, H, G, device="cuda")).clamp(max=0.0)
    g = g_small.repeat_interleave(K // G, dim=-1)
    beta = torch.sigmoid(torch.randn(B, T, H, device="cuda"))
    qkv = [x.to(dtype).requires_grad_() for x in (q, k, v)]
    return qkv + [g.requires_grad_(), beta.requires_grad_()]


def run_both(inputs, backend, dtype):
    """fla output (bf16 autocast if dtype is bf16) and the fp32 reference on the same inputs."""
    ref_inputs = [x.detach().float().requires_grad_() for x in inputs]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        o = recurrence(*inputs, backend=backend)
    o_ref = kda_recurrence_ref(*ref_inputs)
    return o, o_ref, ref_inputs


def check_forward(G, T, log_decay, dtype, backend, H=1, K=64):
    """Assert the forward max-abs error is under max(abs_tol, rel_tol * max|o_ref|) (DEV-12)."""
    inputs = make_inputs(G, T, log_decay, dtype, H=H, K=K, V=K)
    with torch.no_grad():
        o, o_ref, _ = run_both(inputs, backend, dtype)
    err = (o.float() - o_ref).abs().max().item()
    scale = o_ref.abs().max().item()
    tol = max(FWD_TOL[dtype], FWD_RTOL[dtype] * scale)
    assert err < tol, f"max-abs {err:.2e} >= {tol:.2e} (max|o_ref| {scale:.3f})"


def check_grads(G, T, log_decay, dtype, H=1, K=64):
    """Assert fla_chunk gradients of q, k, v, g, beta match the reference (relative error)."""
    inputs = make_inputs(G, T, log_decay, dtype, H=H, K=K, V=K)
    o, o_ref, ref_inputs = run_both(inputs, "fla_chunk", dtype)
    do = torch.randn_like(o_ref)
    o.backward(do.to(o.dtype))
    o_ref.backward(do)
    for name, x, x_ref in zip("qkvgb", inputs, ref_inputs):
        rel = (x.grad.float() - x_ref.grad).norm() / x_ref.grad.norm().clamp_min(1e-12)
        assert rel.item() < GRAD_RTOL, f"d{name}: relative error {rel.item():.2e}"


DTYPES = [torch.float32, torch.bfloat16]
DECAYS = [-1e-3, -5.0]  # alpha near 1 and near 0


@pytest.mark.parametrize("backend", ["fla_chunk", "fla_recurrent"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_decay", DECAYS)
@pytest.mark.parametrize("T", [64, 256])
@pytest.mark.parametrize("G", [1, 4, 64])
def test_forward_matches_reference(G, T, log_decay, dtype, backend):
    check_forward(G, T, log_decay, dtype, backend)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_decay", DECAYS)
@pytest.mark.parametrize("T", [64, 256])
@pytest.mark.parametrize("G", [1, 4, 64])
def test_chunk_gradients_match_reference(G, T, log_decay, dtype):
    check_grads(G, T, log_decay, dtype)


# E3 shape: H=4, d_k=32
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_decay", DECAYS)
@pytest.mark.parametrize("G", [1, 4])
def test_e3_shape_forward_and_gradients(G, log_decay, dtype):
    for backend in ["fla_chunk", "fla_recurrent"]:
        check_forward(G, 256, log_decay, dtype, backend, H=4, K=32)
    check_grads(G, 256, log_decay, dtype, H=4, K=32)


# Stage-1b capacity probe: H=1, d_k=d_v in {32, 16}, G in {1, d_k}
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("log_decay", DECAYS)
@pytest.mark.parametrize("K,G", [(32, 1), (32, 32), (16, 1), (16, 16)])
def test_probe_shape_forward_and_gradients(K, G, log_decay, dtype):
    for T in [64, 256]:
        for backend in ["fla_chunk", "fla_recurrent"]:
            check_forward(G, T, log_decay, dtype, backend, K=K)
        check_grads(G, T, log_decay, dtype, K=K)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("K", [32, 16])
def test_probe_shape_at_ablation_decay(K, dtype):
    """H5 ablation runs at G=d_k >= 16 in the probe, on fla_recurrent."""
    check_forward(K, 256, -20.0, dtype, "fla_recurrent", K=K)


# Beyond the pass conditions above, reported separately.
@pytest.mark.parametrize("dtype", DTYPES)
def test_recurrent_forward_at_ablation_decay(dtype):
    """H5 ablation (log-decay -20) runs on fla_recurrent (gates.ablate)."""
    check_forward(64, 256, -20.0, dtype, "fla_recurrent")


@pytest.mark.parametrize("dtype", DTYPES)
def test_chunk_at_strong_decay(dtype):
    """Learned gates can go below -5; the chunk kernel runs without safe_gate."""
    check_forward(64, 256, -10.0, dtype, "fla_chunk")
    check_grads(64, 256, -10.0, dtype)


@pytest.mark.parametrize("d_k,G", [(64, 1), (64, 64), (32, 1), (32, 32), (16, 1), (16, 16)])
def test_tinylm_fla_chunk_matches_reference(d_k, G):
    torch.manual_seed(0)
    ref = TinyLM(d_k=d_k, d_v=d_k, G=G, backend="reference").cuda()
    fla = TinyLM(d_k=d_k, d_v=d_k, G=G, backend="fla_chunk").cuda()
    fla.load_state_dict(ref.state_dict())
    tokens = torch.randint(0, ref.vocab_size, (2, 256), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        diff = (fla(tokens).float() - ref(tokens).float()).abs().max().item()
    assert diff < 5e-2, f"logits max-abs {diff:.2e}"
