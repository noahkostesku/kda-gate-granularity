"""Looking inside the gates: what decay rates a trained model uses, and what breaks without them.

Three jobs:
  - statistics of the learned log-decays and the half-lives they imply (gate_stats),
  - saving them to one .npz file per run (export_gates),
  - the H5 ablation: switch off some gate groups and measure the accuracy drop (run_ablation).

A half-life is the number of tokens after which a memory channel has lost half of its content:
ln 2 / -g for a log-decay g < 0. A long half-life means long memory.

Log-decays are recorded per group, before they are copied to the channels of the group. The
channels of a group are exact copies, so nothing is lost. The per-channel arrays in the output
repeat each group's value d_k // G times.
"""
import contextlib
import math
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)  # of the token-wise log-decays, saved per channel
ABLATION_FRAC = 0.2  # H5: the share of gate groups switched off in each layer
ABLATION_CONDITIONS = ("longest", "random", "shortest")  # which groups: by half-life, or random
ABLATION_MIN_G = 16  # H5 runs on G >= 16 only: below that a 20% ablation is one coarse group


def half_life(mean_log_decay):
    """t_half = ln 2 / (-E_t[g]) in tokens, for mean log-decay E_t[g] < 0."""
    return math.log(2) / -np.asarray(mean_log_decay, dtype=np.float64)


@torch.no_grad()
def log_decays(model, tokens: np.ndarray, batch_size: int, device) -> np.ndarray:
    """Token-wise group log-decays, float32 [L, n, T, H, G], for the sequences in tokens.

    L = layers, n = sequences, T = tokens per sequence, H = heads, G = gate groups per head.
    The values are read with a forward pre-hook on each KDA layer: the hook sees the layer's
    input and recomputes its log-decays, without changing the forward pass.
    """
    was_training = model.training
    model.eval()
    layers = [layer.attn for layer in model.layers]
    captured = [[] for _ in layers]

    def make_hook(i):
        """Hook for layer i: store that layer's group log-decays for the current batch."""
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
    """Statistics of group log-decays g [L, n, T, H, G] (from log_decays).

    Per-channel arrays are [L, H, d_k]; quantiles are [len(QUANTILES), L, H, d_k].
    Means and SDs (float64) are over every token of every sequence.
    group_half_life [L, H, G] is the half-life implied by each group's mean log-decay.
    median_alpha is the median per-token retention exp(mean log-decay) over all channels.
    sample is float16 [L, n_sample, T, H, G]: the raw token-wise values of the first n_sample
    sequences, kept for later inspection.
    """
    L, _, _, H, G = g.shape
    flat = g.reshape(L, -1, H, G)

    def per_channel(x):
        """Repeat each group's value over the d_k // G channels of the group."""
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
    """Write gates/<run_id>.npz: the gate_stats arrays plus scalar metadata (run_id, G, ...)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **stats, **{k: np.asarray(v) for k, v in meta.items()})


def ablation_masks(group_half_life: np.ndarray, rng: np.random.Generator,
                   frac: float = ABLATION_FRAC) -> dict[str, np.ndarray]:
    """H5 masks: condition -> bool [L, H*G], marking whole groups to ablate in each layer.

    group_half_life is [L, H, G] (or [L, H*G]). Each layer ablates k = max(1, floor(frac * H*G))
    groups: the k longest-lived, k chosen at random, or the k shortest-lived. Floor keeps the
    ablated channel count equal at G=16 and G=d_k: 3 groups x 2 = 6 channels at d_k=32 (DEV-11),
    3 x 4 = 12 at d_k=64.
    """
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


@contextlib.contextmanager
def ablate(model, mask: np.ndarray):
    """Inside a `with ablate(model, mask):` block, force the log-decay of the masked groups
    (bool [L, H*G]) to -20, so those groups forget at every token. On exit the model is restored.

    fla_chunk is swapped for fla_recurrent meanwhile: without safe_gate the chunk kernel's
    intra-chunk exp2(-cumsum g) can overflow at log-decay -20; the recurrent kernel decays per step.
    """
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


def run_ablation(model, batch: dict, bands: list, group_half_life: np.ndarray,
                 rng: np.random.Generator, batch_size: int, device) -> dict:
    """Eval-only H5: per-band accuracy and drop vs the intact model for each ablation condition.

    The intact baseline runs inside ablate() with an empty mask, so it uses the same backend as the
    ablated conditions (fla_recurrent on GPU) and the drop excludes chunk-vs-recurrent differences.
    """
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
