"""
Looking inside the gates: the learned decay rates, their half-lives, and the H5 ablation.

A half-life is the number of tokens after which a memory channel keeps half its content,
ln 2 / -g for a log-decay g < 0. Log-decays are recorded per gate group, since the channels of a
group are exact copies.
"""

import contextlib
import math
from pathlib import Path
import numpy as np
import torch
from evaluate import evaluate

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)  # quantiles of the token-wise log-decays, per channel
ABLATION_FRAC = 0.2  # share of gate groups switched off in each layer for H5
ABLATION_CONDITIONS = ("longest", "random", "shortest")  # which groups, by half-life or at random
ABLATION_MIN_G = 16  # H5 runs at G >= 16 only, below that 20 % is one coarse group


def half_life(mean_log_decay):
    """Half-life in tokens, ln 2 / -g, for a mean log-decay g < 0"""

    return math.log(2) / -np.asarray(mean_log_decay, dtype=np.float64)


@torch.no_grad()
def log_decays(model, tokens: np.ndarray, batch_size: int, device) -> np.ndarray:
    """Token-wise group log-decays [L, n, T, H, G], captured by hooks on each KDA layer"""

    was_training = model.training
    model.eval()
    layers = [layer.attn for layer in model.layers]
    captured = [[] for _ in layers]

    def make_hook(i):
        """Hook that stores layer i's group log-decays for the current batch"""
        
        def hook(attn, args):
            _, g_small = attn.compute_log_decay(args[0])
            captured[i].append(g_small.float().cpu().numpy())
        return hook

    handles = [attn.register_forward_pre_hook(make_hook(i)) for i, attn in enumerate(layers)]
    try:
        for start in range(0, len(tokens), batch_size):
            model(torch.from_numpy(tokens[start:start + batch_size]).to(device))
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return np.stack([np.concatenate(c) for c in captured])


def gate_stats(g: np.ndarray, d_k: int, n_sample: int = 64) -> dict:
    """Per-group and per-channel statistics of g [L, n, T, H, G], plus a float16 sample"""

    L, _, _, H, G = g.shape
    flat = g.reshape(L, -1, H, G)

    def per_channel(x):
        """Repeat each group's value over its d_k // G channels"""

        return np.repeat(x, d_k // G, axis=-1)

    mean = flat.mean(axis=1, dtype=np.float64)
    hl = half_life(mean)

    return {
        "G": np.int64(G),
        "quantile_levels": np.array(QUANTILES),
        "group_mean": mean,
        "group_half_life": hl,
        "log_decay_mean": per_channel(mean),
        "log_decay_sd": per_channel(flat.std(axis=1, dtype=np.float64)),
        "log_decay_quantiles": per_channel(np.quantile(flat, QUANTILES, axis=1)),
        "half_life": per_channel(hl),
        "median_alpha": np.float64(np.median(np.exp(per_channel(mean)))),
        "sample": g[:, :n_sample].astype(np.float16),
    }


def export_gates(path: Path, stats: dict, **meta):
    """Save the gate statistics and run metadata to one .npz file"""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **stats, **{k: np.asarray(v) for k, v in meta.items()})


def ablation_masks(group_half_life: np.ndarray, rng: np.random.Generator, frac: float = ABLATION_FRAC) -> dict[str, np.ndarray]:
    """H5 masks per condition, bool [L, H*G], marking floor(frac * H*G) groups per layer"""

    hl = np.asarray(group_half_life).reshape(len(group_half_life), -1)
    L, n_groups = hl.shape
    k = max(1, math.floor(frac * n_groups))
    masks = {c: np.zeros((L, n_groups), dtype=bool) for c in ABLATION_CONDITIONS}
    for layer in range(L):
        order = np.argsort(hl[layer], kind="stable")
        masks["shortest"][layer, order[:k]] = True
        masks["longest"][layer, order[-k:]] = True
        masks["random"][layer, rng.choice(n_groups, size=k, replace=False)] = True
    return masks


# a context manager so the model is always restored, even if evaluation fails mid-block
@contextlib.contextmanager
def ablate(model, mask: np.ndarray):
    """Force the masked groups to log-decay -20 inside the block, on the recurrent kernel (DEV-9)"""

    small = sorted({layer.attn.G for layer in model.layers if layer.attn.G < ABLATION_MIN_G})
    if small:
        raise ValueError(f"H5 ablation needs G >= {ABLATION_MIN_G}, model has G={small}")
    layers = [layer.attn for layer in model.layers]
    if len(mask) != len(layers):
        raise ValueError(f"mask has {len(mask)} layers, model has {len(layers)}")
    backends = [attn.backend for attn in layers]
    try:
        for attn, m in zip(layers, mask):
            if m.shape != (attn.n_heads * attn.G,):
                raise ValueError(f"mask shape {m.shape} != ({attn.n_heads * attn.G},)")
            attn.ablate_groups = torch.as_tensor(m, device=attn.gate_bias.device)
            if attn.backend == "fla_chunk":
                attn.backend = "fla_recurrent"
        yield
    finally:
        for attn, backend in zip(layers, backends):
            attn.ablate_groups = None
            attn.backend = backend


def run_ablation(model, batch: dict, bands: list, group_half_life: np.ndarray, rng: np.random.Generator, batch_size: int, device) -> dict:
    """H5 per-band accuracy drop per condition, against an intact baseline on the same kernel"""

    masks = ablation_masks(group_half_life, rng)
    with ablate(model, np.zeros_like(masks["random"])):
        base = evaluate(model, batch, bands, batch_size, device)
    out = {"intact": base}
    for cond, mask in masks.items():
        with ablate(model, mask):
            res = evaluate(model, batch, bands, batch_size, device)
        for b, v in res["per_band"].items():
            v["drop"] = base["per_band"][b]["acc"] - v["acc"]
        out[cond] = {**res, "groups_per_layer": int(mask[0].sum())}
    return out
