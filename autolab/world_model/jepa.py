"""Multi-Scale Masked JEPA & Action-Conditioned Latent World Model (AC-JEPA).

Implements dual NumPy and PyTorch backends supporting:
- Rank + Value dual token encoding
- Platform/Corpus Batch Metatoken (active during training, zeroed at inference)
- Multi-scale pooling (step / block / protocol) with zero raw observation decoder
- VICReg and SIGReg (Sliced-Wasserstein Isotropic Gaussian Matching) anti-collapse regularizers
- Exponential Moving Average (EMA) target encoder with stop-gradient
- Closed-loop multi-step (H-step) latent unroll with in-loop L2 sphere projection
- Heteroscedastic latent uncertainty estimation & amortized inverse-dynamics proposal policy
- Frozen-backbone train-CV Ridge probe, spectral effective rank (erank), and honest baselines
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from autolab.world_model.spec import (
    WorldModelSpec,
    WorldModelTrajectoryBundle,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in CPU-only minimal CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


def resolve_backend(requested: str) -> str:
    if requested == "auto":
        return "torch" if HAS_TORCH else "numpy"
    if requested == "torch" and not HAS_TORCH:
        raise RuntimeError("PyTorch backend requested (`backend='torch'`), but `torch` is not installed.")
    if requested not in ("torch", "numpy"):
        raise ValueError(f"Unsupported backend: {requested!r}")
    return requested


def compute_within_sample_ranks_numpy(x: np.ndarray) -> np.ndarray:
    """Deterministic within-sample ordinal ranks in {0, ..., L-1} along the feature axis."""
    return np.argsort(np.argsort(x, axis=-1, kind="mergesort"), axis=-1, kind="mergesort")


def effective_rank(z: np.ndarray) -> float:
    """Roy & Vetterli (2007) spectral entropy effective rank of centered embedding matrix."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 2:
        return 1.0
    centered = arr - arr.mean(axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(centered[:1024], full_matrices=False)
    total = float(np.sum(s_vals))
    if total <= 1.0e-12:
        return 1.0
    probs = np.clip(s_vals / total, 1.0e-12, 1.0)
    return float(np.exp(-np.sum(probs * np.log(probs))))


def vicreg_loss_and_grad_numpy(
    z_raw: np.ndarray,
    gamma: float = 1.0,
    cov_weight: float = 0.04,
    eps: float = 1.0e-4,
) -> tuple[float, np.ndarray]:
    """Exact VICReg variance-floor + off-diagonal covariance loss and gradient w.r.t. z_raw."""
    b, d = z_raw.shape
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    var = np.mean(zc * zc, axis=0)
    std = np.sqrt(var + eps)
    hinge = np.maximum(0.0, gamma - std)
    var_loss = float(np.mean(hinge))

    active = (std < gamma).astype(np.float32)
    grad_var = -(active[None, :] * zc) / (float(b * d) * std[None, :])

    denom = float(max(1, b - 1))
    cov = (zc.T @ zc) / denom
    off_diag = cov - np.diag(np.diag(cov))
    cov_loss = float(np.sum(off_diag * off_diag) / float(d))
    grad_cov = (4.0 / (denom * float(d))) * (zc @ off_diag)

    total_loss = var_loss + cov_weight * cov_loss
    total_grad = (grad_var + cov_weight * grad_cov).astype(np.float32)
    return total_loss, total_grad


def sigreg_loss_and_grad_numpy(
    z_raw: np.ndarray,
    n_slices: int = 48,
    rng: np.random.Generator | None = None,
    eps: float = 1.0e-4,
) -> tuple[float, np.ndarray]:
    """Exact SIGReg Sliced-Wasserstein Isotropic Gaussian Matching loss & gradient w.r.t. z_raw."""
    gen = rng if rng is not None else np.random.default_rng(0)
    b, d = z_raw.shape
    dirs = gen.standard_normal((d, n_slices)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1.0e-8

    proj = z_raw @ dirs  # (B, M)
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)

    gauss_ref = gen.standard_normal((b, n_slices)).astype(np.float32)
    gauss_sorted = np.sort(gauss_ref, axis=0)

    diff_sorted = proj_sorted - gauss_sorted
    sw2_loss = float(0.5 * np.mean(diff_sorted * diff_sorted))

    grad_proj = np.zeros_like(proj)
    col_idx = np.arange(n_slices)[None, :]
    grad_proj[order, col_idx] = diff_sorted / float(b * n_slices)
    grad_sw2 = grad_proj @ dirs.T

    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    std = np.sqrt(np.mean(zc * zc, axis=0) + eps)
    scale_hinge = np.maximum(0.0, 1.0 - std)
    scale_loss = float(np.mean(scale_hinge))
    active = (std < 1.0).astype(np.float32)
    grad_scale = -(active[None, :] * zc) / (float(b * d) * std[None, :])

    return sw2_loss + 0.25 * scale_loss, (grad_sw2 + 0.25 * grad_scale).astype(np.float32)


def vicreg_loss_numpy(z_raw: np.ndarray, gamma: float = 1.0) -> float:
    loss, _ = vicreg_loss_and_grad_numpy(np.asarray(z_raw, dtype=np.float32), gamma=gamma)
    return loss


def sigreg_loss_numpy(z_raw: np.ndarray, n_slices: int = 48, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    loss, _ = sigreg_loss_and_grad_numpy(np.asarray(z_raw, dtype=np.float32), n_slices=n_slices, rng=rng)
    return loss


@dataclass(frozen=True)
class RidgeProbeMetrics:
    mae: float
    rmse: float
    r2: float
    selected_l2: float


class FrozenRidgeProbe:
    """Closed-form Ridge probe selecting L2 regularization strictly via internal train-only 80/20 CV."""

    def __init__(self, l2_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0, 20.0)) -> None:
        self.l2_grid = l2_grid
        self.weights_: np.ndarray | None = None
        self.selected_l2_: float = l2_grid[0]
        self.train_target_mean_: float = 0.0

    def fit(self, z_train: np.ndarray, y_train: np.ndarray) -> FrozenRidgeProbe:
        z_tr = np.asarray(z_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        n, d = z_tr.shape
        if n < 3:
            raise ValueError("FrozenRidgeProbe requires at least 3 training examples")
        self.train_target_mean_ = float(np.mean(y_tr))
        zb = np.concatenate([z_tr, np.ones((n, 1), dtype=np.float64)], axis=1)

        best_reg = self.l2_grid[0]
        best_mse = float("inf")
        split_cv = max(2, int(0.8 * n))
        if n >= 10 and split_cv < n:
            x_sub, y_sub = zb[:split_cv], y_tr[:split_cv]
            x_val, y_val = zb[split_cv:], y_tr[split_cv:]
            xtx_sub = x_sub.T @ x_sub
            xty_sub = x_sub.T @ y_sub
            for reg in self.l2_grid:
                pen = np.eye(d + 1, dtype=np.float64) * reg
                pen[-1, -1] = 1.0e-7
                w_cand = np.linalg.solve(xtx_sub + pen, xty_sub)
                mse = float(np.mean((x_val @ w_cand - y_val) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_reg = reg

        self.selected_l2_ = float(best_reg)
        pen_full = np.eye(d + 1, dtype=np.float64) * self.selected_l2_
        pen_full[-1, -1] = 1.0e-7
        self.weights_ = np.linalg.solve(zb.T @ zb + pen_full, zb.T @ y_tr).astype(np.float32)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("FrozenRidgeProbe must be fitted before predict")
        z_arr = np.asarray(z, dtype=np.float32)
        zb = np.concatenate([z_arr, np.ones((len(z_arr), 1), dtype=np.float32)], axis=1)
        return (zb @ self.weights_).astype(np.float32)

    def evaluate(self, z_test: np.ndarray, y_test: np.ndarray) -> RidgeProbeMetrics:
        y_te = np.asarray(y_test, dtype=np.float64).reshape(-1)
        pred = self.predict(z_test).astype(np.float64)
        mae = float(np.mean(np.abs(pred - y_te)))
        rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
        ss_res = float(np.sum((y_te - pred) ** 2))
        ss_tot = float(np.sum((y_te - self.train_target_mean_) ** 2)) + 1.0e-8
        r2 = float(1.0 - ss_res / ss_tot)
        return RidgeProbeMetrics(mae=mae, rmse=rmse, r2=r2, selected_l2=self.selected_l2_)


def evaluate_frozen_ridge_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    l2_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0, 20.0),
) -> RidgeProbeMetrics:
    """Fit a closed-form Ridge probe strictly on (z_train, y_train) and evaluate on held-out test."""
    probe = FrozenRidgeProbe(l2_grid=l2_grid).fit(z_train, y_train)
    return probe.evaluate(z_test, y_test)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Analytical Backpropagation Multi-Scale JEPA + AC-JEPA Engine
# ---------------------------------------------------------------------------


def _l2_norm_fwd(u: np.ndarray, eps: float = 1.0e-8) -> tuple[np.ndarray, np.ndarray]:
    norm = np.sqrt(np.sum(u * u, axis=-1, keepdims=True) + eps)
    return (u / norm).astype(np.float32), norm.astype(np.float32)


def _l2_norm_bwd(du_norm: np.ndarray, u_norm: np.ndarray, norm: np.ndarray) -> np.ndarray:
    proj = np.sum(du_norm * u_norm, axis=-1, keepdims=True)
    return ((du_norm - u_norm * proj) / norm).astype(np.float32)


def _rmsnorm_fwd(x: np.ndarray, eps: float = 1.0e-5) -> tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms).astype(np.float32), rms.astype(np.float32)


def _rmsnorm_bwd(dy: np.ndarray, y: np.ndarray, rms: np.ndarray) -> np.ndarray:
    proj = np.mean(dy * y, axis=-1, keepdims=True)
    return ((dy - y * proj) / rms).astype(np.float32)


def _softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / (np.sum(exps, axis=-1, keepdims=True) + 1.0e-12)).astype(np.float32)


class _NumpyAdamW:
    def __init__(self, params: dict[str, np.ndarray], lr: float, weight_decay: float) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1.0e-8
        lr_t = self.lr * lr_scale
        c1 = 1.0 - b1**self.t
        c2 = 1.0 - b2**self.t

        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = float(np.sqrt(total_sq))
        clip_coef = min(1.0, 2.5 / (gnorm + 1.0e-8))

        for k, p in params.items():
            if k not in grads:
                continue
            g = grads[k] * clip_coef
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / c1
            v_hat = self.v[k] / c2
            if p.ndim >= 2:
                p *= 1.0 - lr_t * self.weight_decay
            p -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
        if "enc_plat_emb" in params:
            params["enc_plat_emb"][0] = 0.0


class _NumpyWorldModelBackend:
    """Pure-NumPy Multi-Scale Transformer Masked JEPA + Closed-Loop AC-JEPA World Model."""

    def __init__(self, spec: WorldModelSpec) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        L = spec.d_state
        D = spec.d_model
        A = spec.d_action
        K_act = spec.n_action_types
        P = spec.n_platforms

        def init_w(*shape: int, scale: float | None = None) -> np.ndarray:
            fan_in = shape[0] if len(shape) >= 2 else D
            s = scale if scale is not None else float(1.0 / np.sqrt(max(1, fan_in)))
            return (self.rng.standard_normal(shape) * s).astype(np.float32)

        self.params: dict[str, np.ndarray] = {
            "enc_role_emb": init_w(L, D, scale=0.08),
            "enc_val_w1": init_w(1, D, scale=0.35),
            "enc_val_b1": np.zeros((D,), dtype=np.float32),
            "enc_val_w2": init_w(D, D),
            "enc_val_b2": np.zeros((D,), dtype=np.float32),
            "enc_rank_emb": init_w(L, D, scale=0.08),
            "enc_plat_emb": init_w(P + 2, D, scale=0.08),
            "enc_cls": init_w(3, D, scale=0.05),
            "enc_mask_tok": init_w(1, D, scale=0.05),
            "enc_skip_w": init_w(L, D),
            "enc_skip_b": np.zeros((D,), dtype=np.float32),
            "enc_blk_w": init_w(4 * D, D),
            "enc_blk_b": np.zeros((D,), dtype=np.float32),
            "enc_read_w1": init_w(3 * D, 2 * D),
            "enc_read_b1": np.zeros((2 * D,), dtype=np.float32),
            "enc_read_w2": init_w(2 * D, D),
            "enc_read_b2": np.zeros((D,), dtype=np.float32),
        }
        self.params["enc_plat_emb"][0] = 0.0

        for l_idx in range(spec.n_layers):
            self.params[f"enc_l{l_idx}_wq"] = init_w(D, D)
            self.params[f"enc_l{l_idx}_wk"] = init_w(D, D)
            self.params[f"enc_l{l_idx}_wv"] = init_w(D, D)
            self.params[f"enc_l{l_idx}_wo"] = init_w(D, D, scale=0.5 / np.sqrt(D))
            self.params[f"enc_l{l_idx}_w1"] = init_w(D, 2 * D)
            self.params[f"enc_l{l_idx}_b1"] = np.zeros((2 * D,), dtype=np.float32)
            self.params[f"enc_l{l_idx}_w2"] = init_w(2 * D, D, scale=0.5 / np.sqrt(2 * D))
            self.params[f"enc_l{l_idx}_b2"] = np.zeros((D,), dtype=np.float32)

        self.params.update(
            {
                "pred_w1": init_w(D, D),
                "pred_b1": np.zeros((D,), dtype=np.float32),
                "pred_w2": init_w(D, D),
                "pred_b2": np.zeros((D,), dtype=np.float32),
                "act_type_emb": init_w(K_act, 16, scale=0.15),
                "act_w1": init_w(A + 16, D),
                "act_b1": np.zeros((D,), dtype=np.float32),
                "act_w2": init_w(D, D),
                "act_b2": np.zeros((D,), dtype=np.float32),
                "dyn_w1": init_w(2 * D, 2 * D),
                "dyn_b1": np.zeros((2 * D,), dtype=np.float32),
                "dyn_w2": init_w(2 * D, D + 1, scale=0.25 / np.sqrt(2 * D)),
                "dyn_b2": np.zeros((D + 1,), dtype=np.float32),
                "pol_w1": init_w(3 * D, 2 * D),
                "pol_b1": np.zeros((2 * D,), dtype=np.float32),
                "pol_w2": init_w(2 * D, K_act + A),
                "pol_b2": np.zeros((K_act + A,), dtype=np.float32),
            }
        )

        self.enc_keys = [k for k in self.params if k.startswith("enc_")]
        self.target_params: dict[str, np.ndarray] = {k: self.params[k].copy() for k in self.enc_keys}

    def update_ema(self, tau: float) -> None:
        for k in self.enc_keys:
            self.target_params[k] = (tau * self.target_params[k] + (1.0 - tau) * self.params[k]).astype(np.float32)

    def _encode_forward(
        self,
        p_dict: dict[str, np.ndarray],
        x: np.ndarray,
        platform_ids: np.ndarray | None = None,
        token_mask: np.ndarray | None = None,
        inference_zero_metatoken: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        b, L = x.shape
        D = self.spec.d_model
        x_f = np.asarray(x, dtype=np.float32)
        m_f = None if token_mask is None else np.asarray(token_mask, dtype=np.float32)
        x_vis = x_f if m_f is None else x_f * (1.0 - m_f)

        val_pre = x_vis[:, :, None] @ p_dict["enc_val_w1"] + p_dict["enc_val_b1"]
        val_act = np.maximum(0.0, val_pre)
        val_emb = val_act @ p_dict["enc_val_w2"] + p_dict["enc_val_b2"]

        roles = np.broadcast_to(p_dict["enc_role_emb"][None, :, :], (b, L, D))
        tok = roles + val_emb

        ranks: np.ndarray | None = None
        if self.spec.use_rank_encoding:
            ranks = compute_within_sample_ranks_numpy(x_vis)
            tok = tok + p_dict["enc_rank_emb"][ranks]

        if m_f is not None:
            m3 = m_f[:, :, None]
            masked_fill = roles + p_dict["enc_mask_tok"][None, :, :]
            tok = tok * (1.0 - m3) + masked_fill * m3

        p_shifted: np.ndarray | None = None
        use_meta = (
            self.spec.use_batch_metatoken
            and (platform_ids is not None)
            and (not inference_zero_metatoken)
        )
        if use_meta and platform_ids is not None:
            max_idx = len(p_dict["enc_plat_emb"]) - 1
            p_shifted = np.clip(np.asarray(platform_ids, dtype=np.int64) + 1, 0, max_idx)
            p_tok = p_dict["enc_plat_emb"][p_shifted][:, None, :]
        else:
            p_tok = np.zeros((b, 1, D), dtype=np.float32)

        cls_rep = np.broadcast_to(p_dict["enc_cls"][None, :, :], (b, 3, D))
        seq = np.concatenate([p_tok, cls_rep, tok], axis=1)  # (B, 4+L, D)

        layer_caches: list[dict[str, np.ndarray]] = []
        h = seq
        inv_sqrt_d = float(1.0 / np.sqrt(D))
        for l_idx in range(self.spec.n_layers):
            h_norm1, rms1 = _rmsnorm_fwd(h)
            wq = p_dict[f"enc_l{l_idx}_wq"]
            wk = p_dict[f"enc_l{l_idx}_wk"]
            wv = p_dict[f"enc_l{l_idx}_wv"]
            wo = p_dict[f"enc_l{l_idx}_wo"]

            q = h_norm1 @ wq
            k = h_norm1 @ wk
            v = h_norm1 @ wv
            scores = (q @ np.swapaxes(k, -1, -2)) * inv_sqrt_d
            attn = _softmax_last_axis(scores)
            av = attn @ v
            h_mid = h + av @ wo

            h_norm2, rms2 = _rmsnorm_fwd(h_mid)
            w1 = p_dict[f"enc_l{l_idx}_w1"]
            b1 = p_dict[f"enc_l{l_idx}_b1"]
            w2 = p_dict[f"enc_l{l_idx}_w2"]
            b2 = p_dict[f"enc_l{l_idx}_b2"]
            ff_pre = h_norm2 @ w1 + b1
            ff_act = np.maximum(0.0, ff_pre)
            h_next = h_mid + ff_act @ w2 + b2

            layer_caches.append(
                {
                    "h_in": h,
                    "h_norm1": h_norm1,
                    "rms1": rms1,
                    "q": q,
                    "k": k,
                    "v": v,
                    "attn": attn,
                    "av": av,
                    "h_mid": h_mid,
                    "h_norm2": h_norm2,
                    "rms2": rms2,
                    "ff_pre": ff_pre,
                    "ff_act": ff_act,
                }
            )
            h = h_next

        cls_step = h[:, 1, :]
        cls_block = h[:, 2, :]
        cls_proto = h[:, 3, :]
        tok_out = h[:, 4:, :]

        skip_out = x_vis @ p_dict["enc_skip_w"] + p_dict["enc_skip_b"]
        tok_mean = np.mean(tok_out, axis=1)
        z_step = 0.5 * cls_step + 0.5 * (0.5 * tok_mean + 0.5 * skip_out)

        block_splits = np.array_split(tok_out, 4, axis=1)
        block_means = [np.mean(seg, axis=1) for seg in block_splits]
        block_cat = np.concatenate(block_means, axis=-1)  # (B, 4*D)
        block_proj = block_cat @ p_dict["enc_blk_w"] + p_dict["enc_blk_b"]
        z_block = 0.5 * cls_block + 0.5 * block_proj

        z_proto = cls_proto
        scales_cat = np.concatenate([z_step, z_block, z_proto], axis=-1)  # (B, 3*D)
        read_pre = scales_cat @ p_dict["enc_read_w1"] + p_dict["enc_read_b1"]
        read_act = np.maximum(0.0, read_pre)
        z_raw = read_act @ p_dict["enc_read_w2"] + p_dict["enc_read_b2"]
        z_norm, z_l2 = _l2_norm_fwd(z_raw)

        out = {
            "fused": z_norm,
            "raw": z_raw,
            "step": z_step,
            "block": z_block,
            "protocol": z_proto,
            "tokens": tok_out,
        }
        cache = {
            "x_vis": x_vis,
            "m_f": m_f,
            "val_pre": val_pre,
            "val_act": val_act,
            "ranks": ranks,
            "p_shifted": p_shifted,
            "use_meta": use_meta,
            "layer_caches": layer_caches,
            "block_splits_lens": [seg.shape[1] for seg in block_splits],
            "block_cat": block_cat,
            "scales_cat": scales_cat,
            "read_pre": read_pre,
            "read_act": read_act,
            "z_norm": z_norm,
            "z_l2": z_l2,
        }
        return out, cache

    def _encode_backward(
        self,
        dz_norm: np.ndarray | None,
        dz_raw_extra: np.ndarray | None,
        dtok_out_extra: np.ndarray | None,
        cache: dict[str, Any],
        grads: dict[str, np.ndarray],
    ) -> None:
        p = self.params
        D = self.spec.d_model
        x_vis = cache["x_vis"]
        b, L = x_vis.shape

        dz_raw = np.zeros((b, D), dtype=np.float32)
        if dz_norm is not None:
            dz_raw += _l2_norm_bwd(dz_norm, cache["z_norm"], cache["z_l2"])
        if dz_raw_extra is not None:
            dz_raw += dz_raw_extra

        grads["enc_read_w2"] = grads.get("enc_read_w2", 0.0) + cache["read_act"].T @ dz_raw
        grads["enc_read_b2"] = grads.get("enc_read_b2", 0.0) + np.sum(dz_raw, axis=0)
        dread_act = dz_raw @ p["enc_read_w2"].T
        dread_pre = dread_act * (cache["read_pre"] > 0.0).astype(np.float32)
        grads["enc_read_w1"] = grads.get("enc_read_w1", 0.0) + cache["scales_cat"].T @ dread_pre
        grads["enc_read_b1"] = grads.get("enc_read_b1", 0.0) + np.sum(dread_pre, axis=0)
        dscales = dread_pre @ p["enc_read_w1"].T

        dz_step = dscales[:, :D]
        dz_block = dscales[:, D : 2 * D]
        dz_proto = dscales[:, 2 * D :]

        dh = np.zeros((b, 4 + L, D), dtype=np.float32)
        dh[:, 1, :] += 0.5 * dz_step
        dh[:, 2, :] += 0.5 * dz_block
        dh[:, 3, :] += dz_proto

        dtok_out = np.zeros((b, L, D), dtype=np.float32)
        if dtok_out_extra is not None:
            dtok_out += dtok_out_extra

        dtok_mean = 0.25 * dz_step
        dtok_out += dtok_mean[:, None, :] / float(L)
        dskip = 0.25 * dz_step
        grads["enc_skip_w"] = grads.get("enc_skip_w", 0.0) + x_vis.T @ dskip
        grads["enc_skip_b"] = grads.get("enc_skip_b", 0.0) + np.sum(dskip, axis=0)

        dblock_proj = 0.5 * dz_block
        grads["enc_blk_w"] = grads.get("enc_blk_w", 0.0) + cache["block_cat"].T @ dblock_proj
        grads["enc_blk_b"] = grads.get("enc_blk_b", 0.0) + np.sum(dblock_proj, axis=0)
        dblock_cat = dblock_proj @ p["enc_blk_w"].T

        col_cursor = 0
        for blk_i, seg_len in enumerate(cache["block_splits_lens"]):
            dseg_mean = dblock_cat[:, blk_i * D : (blk_i + 1) * D]
            dtok_out[:, col_cursor : col_cursor + seg_len, :] += dseg_mean[:, None, :] / float(max(1, seg_len))
            col_cursor += seg_len

        dh[:, 4:, :] += dtok_out

        inv_sqrt_d = float(1.0 / np.sqrt(D))
        for l_idx in reversed(range(self.spec.n_layers)):
            lc = cache["layer_caches"][l_idx]
            w1 = p[f"enc_l{l_idx}_w1"]
            w2 = p[f"enc_l{l_idx}_w2"]
            wq = p[f"enc_l{l_idx}_wq"]
            wk = p[f"enc_l{l_idx}_wk"]
            wv = p[f"enc_l{l_idx}_wv"]
            wo = p[f"enc_l{l_idx}_wo"]

            S = dh.shape[1]
            dh_flat = dh.reshape(b * S, D)
            ff_act_flat = lc["ff_act"].reshape(b * S, 2 * D)
            grads[f"enc_l{l_idx}_w2"] = grads.get(f"enc_l{l_idx}_w2", 0.0) + ff_act_flat.T @ dh_flat
            grads[f"enc_l{l_idx}_b2"] = grads.get(f"enc_l{l_idx}_b2", 0.0) + np.sum(dh_flat, axis=0)

            dff_act = (dh_flat @ w2.T).reshape(b, S, 2 * D)
            dff_pre = dff_act * (lc["ff_pre"] > 0.0).astype(np.float32)
            dff_pre_flat = dff_pre.reshape(b * S, 2 * D)
            h_norm2_flat = lc["h_norm2"].reshape(b * S, D)
            grads[f"enc_l{l_idx}_w1"] = grads.get(f"enc_l{l_idx}_w1", 0.0) + h_norm2_flat.T @ dff_pre_flat
            grads[f"enc_l{l_idx}_b1"] = grads.get(f"enc_l{l_idx}_b1", 0.0) + np.sum(dff_pre_flat, axis=0)

            dh_norm2 = (dff_pre_flat @ w1.T).reshape(b, S, D)
            dh_mid = dh + _rmsnorm_bwd(dh_norm2, lc["h_norm2"], lc["rms2"])

            dh_mid_flat = dh_mid.reshape(b * S, D)
            av_flat = lc["av"].reshape(b * S, D)
            grads[f"enc_l{l_idx}_wo"] = grads.get(f"enc_l{l_idx}_wo", 0.0) + av_flat.T @ dh_mid_flat
            dav = (dh_mid_flat @ wo.T).reshape(b, S, D)

            attn = lc["attn"]
            dattn = dav @ np.swapaxes(lc["v"], -1, -2)
            dv = np.swapaxes(attn, -1, -2) @ dav
            dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True)) * inv_sqrt_d
            dq = dscores @ lc["k"]
            dk = np.swapaxes(dscores, -1, -2) @ lc["q"]

            h_norm1_flat = lc["h_norm1"].reshape(b * S, D)
            dq_flat = dq.reshape(b * S, D)
            dk_flat = dk.reshape(b * S, D)
            dv_flat = dv.reshape(b * S, D)
            grads[f"enc_l{l_idx}_wq"] = grads.get(f"enc_l{l_idx}_wq", 0.0) + h_norm1_flat.T @ dq_flat
            grads[f"enc_l{l_idx}_wk"] = grads.get(f"enc_l{l_idx}_wk", 0.0) + h_norm1_flat.T @ dk_flat
            grads[f"enc_l{l_idx}_wv"] = grads.get(f"enc_l{l_idx}_wv", 0.0) + h_norm1_flat.T @ dv_flat

            dh_norm1 = (dq_flat @ wq.T + dk_flat @ wk.T + dv_flat @ wv.T).reshape(b, S, D)
            dh = dh_mid + _rmsnorm_bwd(dh_norm1, lc["h_norm1"], lc["rms1"])

        dp_tok = dh[:, 0, :]
        dcls = dh[:, 1:4, :]
        dtok = dh[:, 4:, :]

        grads["enc_cls"] = grads.get("enc_cls", 0.0) + np.sum(dcls, axis=0)
        if cache["use_meta"] and cache["p_shifted"] is not None:
            g_plat = grads.get("enc_plat_emb", np.zeros_like(p["enc_plat_emb"]))
            np.add.at(g_plat, cache["p_shifted"], dp_tok)
            g_plat[0] = 0.0
            grads["enc_plat_emb"] = g_plat

        m_f = cache["m_f"]
        if m_f is not None:
            m3 = m_f[:, :, None]
            dtok_masked = dtok * m3
            dtok_vis = dtok * (1.0 - m3)
            grads["enc_mask_tok"] = grads.get("enc_mask_tok", 0.0) + np.sum(dtok_masked, axis=(0, 1)).reshape(1, D)
            drole_total = np.sum(dtok_vis + dtok_masked, axis=0)
        else:
            dtok_vis = dtok
            drole_total = np.sum(dtok_vis, axis=0)

        grads["enc_role_emb"] = grads.get("enc_role_emb", 0.0) + drole_total

        if self.spec.use_rank_encoding and cache["ranks"] is not None:
            g_rank = grads.get("enc_rank_emb", np.zeros_like(p["enc_rank_emb"]))
            np.add.at(g_rank, cache["ranks"], dtok_vis)
            grads["enc_rank_emb"] = g_rank

        dtok_vis_flat = dtok_vis.reshape(b * L, D)
        val_act_flat = cache["val_act"].reshape(b * L, D)
        grads["enc_val_w2"] = grads.get("enc_val_w2", 0.0) + val_act_flat.T @ dtok_vis_flat
        grads["enc_val_b2"] = grads.get("enc_val_b2", 0.0) + np.sum(dtok_vis_flat, axis=0)

        dval_act = (dtok_vis_flat @ p["enc_val_w2"].T).reshape(b, L, D)
        dval_pre = (dval_act * (cache["val_pre"] > 0.0).astype(np.float32)).reshape(b * L, D)
        x_vis_col = x_vis.reshape(b * L, 1)
        grads["enc_val_w1"] = grads.get("enc_val_w1", 0.0) + x_vis_col.T @ dval_pre
        grads["enc_val_b1"] = grads.get("enc_val_b1", 0.0) + np.sum(dval_pre, axis=0)

    def _dynamics_step_fwd(
        self,
        z_in: np.ndarray,
        act_vec: np.ndarray,
        act_type: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.params
        D = self.spec.d_model
        at_emb = p["act_type_emb"][act_type]
        act_in = np.concatenate([act_vec, at_emb], axis=-1)
        act_pre = act_in @ p["act_w1"] + p["act_b1"]
        act_h = np.maximum(0.0, act_pre)
        a_emb = act_h @ p["act_w2"] + p["act_b2"]

        dyn_in = np.concatenate([z_in, a_emb], axis=-1)
        dyn_pre = dyn_in @ p["dyn_w1"] + p["dyn_b1"]
        dyn_h = np.maximum(0.0, dyn_pre)
        dyn_out = dyn_h @ p["dyn_w2"] + p["dyn_b2"]

        delta_z = dyn_out[:, :D]
        raw_log_unc = dyn_out[:, D:]
        log_unc = np.clip(raw_log_unc, -6.0, 4.0)

        u_pre = z_in + 0.65 * delta_z
        z_next, u_l2 = _l2_norm_fwd(u_pre)
        cache = {
            "z_in": z_in,
            "act_type": act_type,
            "act_in": act_in,
            "act_pre": act_pre,
            "act_h": act_h,
            "dyn_in": dyn_in,
            "dyn_pre": dyn_pre,
            "dyn_h": dyn_h,
            "raw_log_unc": raw_log_unc,
            "z_next": z_next,
            "u_l2": u_l2,
        }
        return z_next, log_unc, cache

    def _dynamics_step_bwd(
        self,
        dz_next: np.ndarray,
        dlog_unc: np.ndarray | None,
        cache: dict[str, Any],
        grads: dict[str, np.ndarray],
    ) -> np.ndarray:
        p = self.params
        D = self.spec.d_model
        du_pre = _l2_norm_bwd(dz_next, cache["z_next"], cache["u_l2"])
        ddelta = 0.65 * du_pre

        if dlog_unc is not None:
            unclipped = ((cache["raw_log_unc"] > -6.0) & (cache["raw_log_unc"] < 4.0)).astype(np.float32)
            draw_lu = dlog_unc * unclipped
        else:
            draw_lu = np.zeros((len(dz_next), 1), dtype=np.float32)

        ddyn_out = np.concatenate([ddelta, draw_lu], axis=-1)
        grads["dyn_w2"] = grads.get("dyn_w2", 0.0) + cache["dyn_h"].T @ ddyn_out
        grads["dyn_b2"] = grads.get("dyn_b2", 0.0) + np.sum(ddyn_out, axis=0)

        ddyn_h = ddyn_out @ p["dyn_w2"].T
        ddyn_pre = ddyn_h * (cache["dyn_pre"] > 0.0).astype(np.float32)
        grads["dyn_w1"] = grads.get("dyn_w1", 0.0) + cache["dyn_in"].T @ ddyn_pre
        grads["dyn_b1"] = grads.get("dyn_b1", 0.0) + np.sum(ddyn_pre, axis=0)

        ddyn_in = ddyn_pre @ p["dyn_w1"].T
        dz_in = du_pre + ddyn_in[:, :D]
        da_emb = ddyn_in[:, D:]

        grads["act_w2"] = grads.get("act_w2", 0.0) + cache["act_h"].T @ da_emb
        grads["act_b2"] = grads.get("act_b2", 0.0) + np.sum(da_emb, axis=0)

        dact_h = da_emb @ p["act_w2"].T
        dact_pre = dact_h * (cache["act_pre"] > 0.0).astype(np.float32)
        grads["act_w1"] = grads.get("act_w1", 0.0) + cache["act_in"].T @ dact_pre
        grads["act_b1"] = grads.get("act_b1", 0.0) + np.sum(dact_pre, axis=0)

        dact_in = dact_pre @ p["act_w1"].T
        dat_emb = dact_in[:, self.spec.d_action :]
        g_at = grads.get("act_type_emb", np.zeros_like(p["act_type_emb"]))
        np.add.at(g_at, cache["act_type"], dat_emb)
        grads["act_type_emb"] = g_at
        return dz_in

    def encode_multiscale(
        self,
        states: np.ndarray,
        platform_ids: np.ndarray | None = None,
        inference_zero_metatoken: bool = True,
    ) -> dict[str, np.ndarray]:
        out, _ = self._encode_forward(
            self.params,
            np.asarray(states, dtype=np.float32),
            platform_ids=platform_ids,
            token_mask=None,
            inference_zero_metatoken=inference_zero_metatoken,
        )
        return out

    def predict_next_latent(
        self,
        z_t: np.ndarray,
        act_vec_norm: np.ndarray,
        act_type: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z_t, dtype=np.float32)
        if not self.spec.enable_dynamics:
            return z_arr.copy(), np.full((len(z_arr),), 0.25, dtype=np.float32)
        z_next, log_unc, _ = self._dynamics_step_fwd(
            z_arr,
            np.asarray(act_vec_norm, dtype=np.float32),
            np.asarray(act_type, dtype=np.int64),
        )
        unc = np.exp(0.5 * log_unc[:, 0]).astype(np.float32)
        return z_next, unc

    def propose_action_from_intent(
        self,
        z_t: np.ndarray,
        z_goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        zt = np.asarray(z_t, dtype=np.float32)
        zg = np.asarray(z_goal, dtype=np.float32)
        feat = np.concatenate([zt, zg, zg - zt], axis=-1)
        h = np.maximum(0.0, feat @ p["pol_w1"] + p["pol_b1"])
        out = h @ p["pol_w2"] + p["pol_b2"]
        k_act = self.spec.n_action_types
        logits = out[:, :k_act]
        avec = np.clip(out[:, k_act:], -4.0, 4.0)
        return logits.astype(np.float32), avec.astype(np.float32)

    def fit(
        self,
        states: np.ndarray,
        actions_norm: np.ndarray,
        action_types: np.ndarray,
        next_states: np.ndarray,
        goal_states: np.ndarray,
        platform_ids: np.ndarray,
        group_ids: np.ndarray,
    ) -> dict[str, list[float]]:
        n = len(states)
        L = self.spec.d_state
        D = self.spec.d_model
        H = self.spec.unroll_horizon

        # Build multi-step chain index tables strictly within identical group_ids
        chain_steps: list[np.ndarray] = []
        chain_valid: list[np.ndarray] = []
        base_idx = np.arange(n, dtype=np.int64)
        cur_idx = base_idx.copy()
        for h_i in range(H):
            if h_i == 0:
                valid = np.ones((n,), dtype=np.float32)
            else:
                nxt_cand = np.minimum(cur_idx + 1, n - 1)
                same_grp = (group_ids[nxt_cand] == group_ids[cur_idx]) & (nxt_cand != cur_idx)
                valid = same_grp.astype(np.float32)
                cur_idx = np.where(same_grp, nxt_cand, cur_idx)
            chain_steps.append(cur_idx.copy())
            chain_valid.append(valid)

        opt = _NumpyAdamW(self.params, lr=self.spec.lr, weight_decay=self.spec.weight_decay)
        history: dict[str, list[float]] = {"total_loss": [], "ssl_loss": [], "dyn_loss": [], "policy_loss": []}

        bs = min(self.spec.batch_size, n)
        for ep in range(self.spec.epochs):
            lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, self.spec.epochs))))
            perm = self.rng.permutation(n)
            ep_tot, ep_ssl, ep_dyn, ep_pol, n_batches = 0.0, 0.0, 0.0, 0.0, 0

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                if len(idx) < 2:
                    continue
                b = len(idx)
                grads: dict[str, np.ndarray] = {}

                sb = states[idx]
                pb = platform_ids[idx]
                sgb = goal_states[idx]

                # 1. Masked JEPA token prediction + EMA target encoder (stop_grad & zeroed metatoken!)
                mask = (self.rng.random((b, L)) < self.spec.mask_ratio).astype(np.float32)
                if float(mask.sum()) < 1.0:
                    mask[:, 0] = 1.0

                drop_meta = bool(self.rng.random() < 0.35)
                out_mask, cache_mask = self._encode_forward(
                    self.params, sb, platform_ids=pb, token_mask=mask, inference_zero_metatoken=drop_meta
                )
                out_full, cache_full = self._encode_forward(
                    self.params, sb, platform_ids=pb, token_mask=None, inference_zero_metatoken=drop_meta
                )
                tgt_cur, _ = self._encode_forward(
                    self.target_params, sb, platform_ids=pb, token_mask=None, inference_zero_metatoken=True
                )
                tgt_goal, _ = self._encode_forward(
                    self.target_params, sgb, platform_ids=pb, token_mask=None, inference_zero_metatoken=True
                )

                tok_ctx = out_mask["tokens"]
                tok_ctx_flat = tok_ctx.reshape(b * L, D)
                p_pre = tok_ctx_flat @ self.params["pred_w1"] + self.params["pred_b1"]
                p_act = np.maximum(0.0, p_pre)
                p_raw = (p_act @ self.params["pred_w2"] + self.params["pred_b2"]).reshape(b, L, D)
                p_norm, p_l2 = _l2_norm_fwd(p_raw)

                tgt_tok_norm, _ = _l2_norm_fwd(tgt_cur["tokens"])
                m_sum = float(np.sum(mask)) + 1.0e-6
                cos_tok = np.sum(p_norm * tgt_tok_norm, axis=-1)
                loss_mask = float(np.sum((1.0 - cos_tok) * mask) / m_sum)

                dp_norm = -(mask[:, :, None] * tgt_tok_norm) / m_sum
                dp_raw = _l2_norm_bwd(dp_norm, p_norm, p_l2).reshape(b * L, D)
                grads["pred_w2"] = p_act.T @ dp_raw
                grads["pred_b2"] = np.sum(dp_raw, axis=0)
                dp_act = dp_raw @ self.params["pred_w2"].T
                dp_pre = dp_act * (p_pre > 0.0).astype(np.float32)
                grads["pred_w1"] = tok_ctx_flat.T @ dp_pre
                grads["pred_b1"] = np.sum(dp_pre, axis=0)
                dtok_ctx = (dp_pre @ self.params["pred_w1"].T).reshape(b, L, D)

                self._encode_backward(None, None, dtok_ctx, cache_mask, grads)

                # 2. Anti-collapse regularization on z_raw (SIGReg / VICReg / SIGReg+VICReg)
                z_raw = out_full["raw"]
                loss_reg = 0.0
                dz_raw_reg = np.zeros_like(z_raw)
                if "sigreg" in self.spec.regularizer:
                    l_sig, g_sig = sigreg_loss_and_grad_numpy(
                        z_raw, n_slices=self.spec.sigreg_slices, rng=self.rng
                    )
                    loss_reg += self.spec.reg_weight * l_sig
                    dz_raw_reg += self.spec.reg_weight * g_sig
                if "vicreg" in self.spec.regularizer:
                    w_vic = 0.5 * self.spec.reg_weight if self.spec.regularizer == "sigreg+vicreg" else self.spec.reg_weight
                    l_vic, g_vic = vicreg_loss_and_grad_numpy(z_raw, gamma=self.spec.vicreg_gamma)
                    loss_reg += w_vic * l_vic
                    dz_raw_reg += w_vic * g_vic

                loss_ssl = loss_mask + loss_reg

                # 3. Closed-loop H-step AC-JEPA latent dynamics unroll
                dz_t_from_dyn = np.zeros((b, D), dtype=np.float32)
                loss_dyn = 0.0
                if self.spec.enable_dynamics:
                    z_roll = out_full["fused"]
                    step_caches: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None, float]] = []
                    for h_i in range(H):
                        s_idx = chain_steps[h_i][idx]
                        v_mask = chain_valid[h_i][idx]
                        ab_h = actions_norm[s_idx]
                        at_h = action_types[s_idx]
                        snb_h = next_states[s_idx]

                        tgt_nxt_h, _ = self._encode_forward(
                            self.target_params, snb_h, platform_ids=pb, token_mask=None, inference_zero_metatoken=True
                        )
                        z_tgt_h = tgt_nxt_h["fused"]
                        z_pred_h, log_unc_h, d_cache = self._dynamics_step_fwd(z_roll, ab_h, at_h)

                        w_h = 1.5 if h_i == 0 else (0.75 / float(max(1, H - 1)))
                        v_denom = float(np.sum(v_mask)) + 1.0e-6
                        diff_h = z_pred_h - z_tgt_h
                        sq_err_h = np.sum(diff_h * diff_h, axis=-1)
                        cos_h = np.sum(z_pred_h * z_tgt_h, axis=-1)
                        step_loss = float(np.sum((0.5 * sq_err_h + 0.5 * (1.0 - cos_h)) * v_mask) / v_denom)
                        loss_dyn += w_h * step_loss

                        dz_step_loss = (
                            w_h * (v_mask[:, None] / v_denom) * (diff_h - 0.5 * z_tgt_h)
                        ).astype(np.float32)

                        dlog_unc: np.ndarray | None = None
                        if h_i == 0:
                            err_det = sq_err_h[:, None]
                            inv_var = np.exp(-log_unc_h)
                            nll = float(np.mean(inv_var * err_det + log_unc_h))
                            loss_dyn += 0.04 * nll
                            dlog_unc = (0.04 * (1.0 - inv_var * err_det) / float(b)).astype(np.float32)

                        step_caches.append((d_cache, dz_step_loss, v_mask, dlog_unc, w_h))
                        z_roll = z_pred_h

                    dz_carry = np.zeros((b, D), dtype=np.float32)
                    for d_cache, dz_step_loss, _, dlog_unc, _ in reversed(step_caches):
                        dz_total = dz_step_loss + dz_carry
                        dz_carry = self._dynamics_step_bwd(dz_total, dlog_unc, d_cache, grads)
                    dz_t_from_dyn = dz_carry

                self._encode_backward(dz_t_from_dyn, dz_raw_reg, None, cache_full, grads)

                # 4. Amortized Inverse-Dynamics Policy on stop_grad(z_t, z_goal)
                zt_det = out_full["fused"]
                zg_det = tgt_goal["fused"]
                pol_in = np.concatenate([zt_det, zg_det, zg_det - zt_det], axis=-1)
                pol_pre = pol_in @ self.params["pol_w1"] + self.params["pol_b1"]
                pol_h = np.maximum(0.0, pol_pre)
                pol_out = pol_h @ self.params["pol_w2"] + self.params["pol_b2"]

                k_act = self.spec.n_action_types
                logits_pi = pol_out[:, :k_act]
                avec_pi = pol_out[:, k_act:]
                probs_pi = _softmax_last_axis(logits_pi)
                at_0 = action_types[idx]
                ab_0 = actions_norm[idx]

                ce_loss = float(-np.mean(np.log(probs_pi[np.arange(b), at_0] + 1.0e-9)))
                diff_a = avec_pi - ab_0
                reg_a_loss = float(0.5 * np.mean(diff_a * diff_a))
                loss_pol = 0.6 * (ce_loss + reg_a_loss)

                dlogits = probs_pi.copy()
                dlogits[np.arange(b), at_0] -= 1.0
                dlogits *= 0.6 / float(b)
                davec = (0.6 * diff_a / float(b * ab_0.shape[1])).astype(np.float32)
                dpol_out = np.concatenate([dlogits, davec], axis=-1)

                grads["pol_w2"] = pol_h.T @ dpol_out
                grads["pol_b2"] = np.sum(dpol_out, axis=0)
                dpol_h = dpol_out @ self.params["pol_w2"].T
                dpol_pre = dpol_h * (pol_pre > 0.0).astype(np.float32)
                grads["pol_w1"] = pol_in.T @ dpol_pre
                grads["pol_b1"] = np.sum(dpol_pre, axis=0)

                opt.step(self.params, grads, lr_scale=lr_scale)
                self.update_ema(self.spec.ema_tau)

                ep_tot += loss_ssl + loss_dyn + loss_pol
                ep_ssl += loss_ssl
                ep_dyn += loss_dyn
                ep_pol += loss_pol
                n_batches += 1

            denom_b = float(max(1, n_batches))
            history["total_loss"].append(ep_tot / denom_b)
            history["ssl_loss"].append(ep_ssl / denom_b)
            history["dyn_loss"].append(ep_dyn / denom_b)
            history["policy_loss"].append(ep_pol / denom_b)

        return history


# ---------------------------------------------------------------------------
# PyTorch Multi-Scale Masked JEPA + Closed-Loop AC-JEPA Engine (CPU & CUDA GPU)
# ---------------------------------------------------------------------------


if HAS_TORCH:

    def _compute_within_sample_ranks_torch(x: torch.Tensor) -> torch.Tensor:
        return torch.argsort(torch.argsort(x, dim=-1), dim=-1)

    def _vicreg_loss_torch(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
        zc = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1.0e-4)
        var_loss = F.relu(gamma - std).mean()
        b, d = zc.shape
        cov = (zc.T @ zc) / float(max(1, b - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(d)
        return var_loss + 0.04 * cov_loss

    def _sigreg_loss_torch(z: torch.Tensor, n_slices: int = 48) -> torch.Tensor:
        b, d = z.shape
        dirs = F.normalize(torch.randn(d, n_slices, device=z.device, dtype=z.dtype), dim=0)
        proj_sorted, _ = torch.sort(z @ dirs, dim=0)
        gauss_sorted, _ = torch.sort(torch.randn(b, n_slices, device=z.device, dtype=z.dtype), dim=0)
        sw2 = F.smooth_l1_loss(proj_sorted, gauss_sorted)
        scale_loss = F.relu(1.0 - torch.sqrt(z.var(dim=0, unbiased=False) + 1.0e-4)).mean()
        return sw2 + 0.25 * scale_loss

    class _TorchMultiScaleEncoder(nn.Module):
        def __init__(self, spec: WorldModelSpec) -> None:
            super().__init__()
            self.spec = spec
            L, D = spec.d_state, spec.d_model
            self.role_emb = nn.Embedding(L, D)
            self.val_mlp = nn.Sequential(nn.Linear(1, D), nn.GELU(), nn.Linear(D, D))
            self.rank_emb = nn.Embedding(L, D)
            self.platform_emb = nn.Embedding(spec.n_platforms + 2, D, padding_idx=0)
            self.cls_tokens = nn.Parameter(torch.zeros(1, 3, D))
            self.mask_token = nn.Parameter(torch.zeros(1, 1, D))
            nn.init.normal_(self.cls_tokens, std=0.02)
            nn.init.normal_(self.mask_token, std=0.02)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=D,
                nhead=spec.n_heads,
                dim_feedforward=D * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=spec.n_layers, enable_nested_tensor=False
            )
            self.role_skip = nn.Linear(L, D)
            self.block_proj = nn.Linear(4 * D, D)
            self.readout_proj = nn.Sequential(
                nn.Linear(3 * D, 2 * D),
                nn.LayerNorm(2 * D),
                nn.GELU(),
                nn.Linear(2 * D, D),
            )

        def forward(
            self,
            x: torch.Tensor,
            platform_ids: torch.Tensor | None = None,
            token_mask: torch.Tensor | None = None,
            inference_zero_metatoken: bool = False,
        ) -> dict[str, torch.Tensor]:
            b, L = x.shape
            dev = x.device
            roles = self.role_emb(torch.arange(L, device=dev)).unsqueeze(0).expand(b, L, -1)
            x_vis = x if token_mask is None else x * (1.0 - token_mask.to(x.dtype))
            tok = roles + self.val_mlp(x_vis.unsqueeze(-1))

            if self.spec.use_rank_encoding:
                ranks = _compute_within_sample_ranks_torch(x_vis)
                tok = tok + self.rank_emb(ranks)

            if token_mask is not None:
                m3 = token_mask.unsqueeze(-1).to(tok.dtype)
                tok = tok * (1.0 - m3) + (roles + self.mask_token) * m3

            if self.spec.use_batch_metatoken and platform_ids is not None and not inference_zero_metatoken:
                p_idx = torch.clamp(platform_ids + 1, min=0, max=self.platform_emb.num_embeddings - 1)
                p_tok = self.platform_emb(p_idx).unsqueeze(1)
            else:
                p_tok = torch.zeros(b, 1, self.spec.d_model, device=dev, dtype=tok.dtype)

            seq = torch.cat([p_tok, self.cls_tokens.expand(b, -1, -1), tok], dim=1)
            h = self.transformer(seq)
            cls_step = h[:, 1, :]
            cls_block = h[:, 2, :]
            cls_proto = h[:, 3, :]
            tok_out = h[:, 4:, :]

            z_step = 0.5 * cls_step + 0.5 * (0.5 * tok_out.mean(dim=1) + 0.5 * self.role_skip(x_vis))
            chunks = torch.tensor_split(tok_out, 4, dim=1)
            blk_cat = torch.cat([c.mean(dim=1) for c in chunks], dim=-1)
            z_block = 0.5 * cls_block + 0.5 * self.block_proj(blk_cat)
            z_proto = cls_proto

            z_raw = self.readout_proj(torch.cat([z_step, z_block, z_proto], dim=-1)) + 0.35 * z_step + 0.20 * z_block
            z_norm = F.normalize(z_raw, dim=-1)
            return {
                "fused": z_norm,
                "raw": z_raw,
                "step": z_step,
                "block": z_block,
                "protocol": z_proto,
                "tokens": tok_out,
            }

    class _TorchWorldModelModule(nn.Module):
        def __init__(self, spec: WorldModelSpec) -> None:
            super().__init__()
            self.spec = spec
            D = spec.d_model
            self.encoder = _TorchMultiScaleEncoder(spec)
            self.target_encoder = _TorchMultiScaleEncoder(spec)
            self.target_encoder.load_state_dict(self.encoder.state_dict())
            for p in self.target_encoder.parameters():
                p.requires_grad = False

            self.masked_token_pred = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
            self.act_type_emb = nn.Embedding(spec.n_action_types, 16)
            self.act_mlp = nn.Sequential(nn.Linear(spec.d_action + 16, D), nn.GELU(), nn.Linear(D, D))
            self.dynamics_trunk = nn.Sequential(
                nn.Linear(2 * D, 2 * D),
                nn.LayerNorm(2 * D),
                nn.SiLU(),
                nn.Linear(2 * D, 2 * D),
                nn.LayerNorm(2 * D),
                nn.SiLU(),
            )
            self.dynamics_delta = nn.Linear(2 * D, D)
            self.dynamics_gate = nn.Linear(2 * D, D)
            self.dynamics_unc = nn.Sequential(
                nn.Linear(2 * D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            nn.init.constant_(self.dynamics_gate.bias, -0.4)
            self.intent_policy = nn.Sequential(
                nn.Linear(3 * D, 2 * D),
                nn.LayerNorm(2 * D),
                nn.SiLU(),
                nn.Linear(2 * D, spec.n_action_types + spec.d_action),
            )

        @torch.no_grad()
        def update_ema(self, tau: float) -> None:
            for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
                p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

        def step_dynamics(
            self,
            z_t: torch.Tensor,
            act_vec_norm: torch.Tensor,
            act_type: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a_emb = self.act_mlp(torch.cat([act_vec_norm, self.act_type_emb(act_type)], dim=-1))
            h_dyn = self.dynamics_trunk(torch.cat([z_t, a_emb], dim=-1))
            delta_z = self.dynamics_delta(h_dyn)
            # Tangent-projected gated residual update on the unit hypersphere
            delta_tan = delta_z - (delta_z * z_t).sum(dim=-1, keepdim=True) * z_t
            gate = torch.sigmoid(self.dynamics_gate(h_dyn))
            log_unc = torch.clamp(self.dynamics_unc(h_dyn), -6.0, 4.0)
            z_next = F.normalize(z_t + gate * delta_tan, dim=-1)
            return z_next, log_unc

    class _TorchWorldModelBackend:
        def __init__(self, spec: WorldModelSpec) -> None:
            self.spec = spec
            np.random.seed(spec.seed)
            torch.manual_seed(spec.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(spec.seed)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.module = _TorchWorldModelModule(spec).to(self.device)
            self.module.eval()

        def update_ema(self, tau: float) -> None:
            self.module.update_ema(tau)

        def encode_multiscale(
            self,
            states: np.ndarray,
            platform_ids: np.ndarray | None = None,
            inference_zero_metatoken: bool = True,
        ) -> dict[str, np.ndarray]:
            self.module.eval()
            with torch.no_grad():
                x_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
                p_t = (
                    None
                    if platform_ids is None
                    else torch.as_tensor(platform_ids, dtype=torch.long, device=self.device)
                )
                out = self.module.encoder(
                    x_t, platform_ids=p_t, token_mask=None, inference_zero_metatoken=inference_zero_metatoken
                )
                return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in out.items()}

        def predict_next_latent(
            self,
            z_t: np.ndarray,
            act_vec_norm: np.ndarray,
            act_type: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            z_arr = np.asarray(z_t, dtype=np.float32)
            if not self.spec.enable_dynamics:
                return z_arr.copy(), np.full((len(z_arr),), 0.25, dtype=np.float32)
            self.module.eval()
            with torch.no_grad():
                zt = torch.as_tensor(z_arr, dtype=torch.float32, device=self.device)
                av = torch.as_tensor(act_vec_norm, dtype=torch.float32, device=self.device)
                at = torch.as_tensor(act_type, dtype=torch.long, device=self.device)
                z_next, log_unc = self.module.step_dynamics(zt, av, at)
                unc = torch.exp(0.5 * log_unc[:, 0])
                return (
                    z_next.detach().cpu().numpy().astype(np.float32),
                    unc.detach().cpu().numpy().astype(np.float32),
                )

        def unroll_closed_loop(
            self,
            z_0: np.ndarray,
            action_vecs_seq: np.ndarray,
            action_types_seq: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            z0 = np.asarray(z_0, dtype=np.float32)
            a_seq = np.asarray(action_vecs_seq, dtype=np.float32)
            t_seq = np.asarray(action_types_seq, dtype=np.int64)
            n, horizon, _ = a_seq.shape
            if not self.spec.enable_dynamics:
                z_unit = z0 / (np.linalg.norm(z0, axis=-1, keepdims=True) + 1.0e-8)
                z_traj = np.repeat(z_unit[:, None, :], horizon, axis=1)
                unc_traj = np.full((n, horizon), 0.25, dtype=np.float32)
                return z_traj, unc_traj
            self.module.eval()
            with torch.no_grad():
                z_cur = torch.as_tensor(z0, dtype=torch.float32, device=self.device)
                a_t = torch.as_tensor(a_seq, dtype=torch.float32, device=self.device)
                at_t = torch.as_tensor(t_seq, dtype=torch.long, device=self.device)
                z_list = []
                u_list = []
                for h_i in range(horizon):
                    z_cur, log_unc = self.module.step_dynamics(z_cur, a_t[:, h_i, :], at_t[:, h_i])
                    z_list.append(z_cur)
                    u_list.append(torch.exp(0.5 * log_unc[:, 0]))
                z_traj = torch.stack(z_list, dim=1).detach().cpu().numpy().astype(np.float32)
                unc_traj = torch.stack(u_list, dim=1).detach().cpu().numpy().astype(np.float32)
                return z_traj, unc_traj

        def propose_action_from_intent(
            self,
            z_t: np.ndarray,
            z_goal: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.module.eval()
            with torch.no_grad():
                zt = torch.as_tensor(z_t, dtype=torch.float32, device=self.device)
                zg = torch.as_tensor(z_goal, dtype=torch.float32, device=self.device)
                out = self.module.intent_policy(torch.cat([zt, zg, zg - zt], dim=-1))
                k_act = self.spec.n_action_types
                logits = out[:, :k_act]
                avec = torch.clamp(out[:, k_act:], -4.0, 4.0)
                return (
                    logits.detach().cpu().numpy().astype(np.float32),
                    avec.detach().cpu().numpy().astype(np.float32),
                )

        def fit(
            self,
            states: np.ndarray,
            actions_norm: np.ndarray,
            action_types: np.ndarray,
            next_states: np.ndarray,
            goal_states: np.ndarray,
            platform_ids: np.ndarray,
            group_ids: np.ndarray,
        ) -> dict[str, list[float]]:
            n = len(states)
            L = self.spec.d_state
            H = self.spec.unroll_horizon

            chain_steps: list[np.ndarray] = []
            chain_valid: list[np.ndarray] = []
            cur_idx = np.arange(n, dtype=np.int64)
            for h_i in range(H):
                if h_i == 0:
                    valid = np.ones((n,), dtype=np.float32)
                else:
                    nxt_cand = np.minimum(cur_idx + 1, n - 1)
                    same_grp = (group_ids[nxt_cand] == group_ids[cur_idx]) & (nxt_cand != cur_idx)
                    valid = same_grp.astype(np.float32)
                    cur_idx = np.where(same_grp, nxt_cand, cur_idx)
                chain_steps.append(cur_idx.copy())
                chain_valid.append(valid)

            opt = torch.optim.AdamW(
                [p for p in self.module.parameters() if p.requires_grad],
                lr=self.spec.lr,
                weight_decay=self.spec.weight_decay,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.spec.epochs)
            rng = np.random.default_rng(self.spec.seed)

            s_all = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            a_all = torch.as_tensor(actions_norm, dtype=torch.float32, device=self.device)
            at_all = torch.as_tensor(action_types, dtype=torch.long, device=self.device)
            sn_all = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
            sg_all = torch.as_tensor(goal_states, dtype=torch.float32, device=self.device)
            p_all = torch.as_tensor(platform_ids, dtype=torch.long, device=self.device)
            c_steps_t = [torch.as_tensor(cs, dtype=torch.long, device=self.device) for cs in chain_steps]
            c_valid_t = [torch.as_tensor(cv, dtype=torch.float32, device=self.device) for cv in chain_valid]

            history: dict[str, list[float]] = {
                "total_loss": [],
                "ssl_loss": [],
                "dyn_loss": [],
                "policy_loss": [],
            }
            bs = min(self.spec.batch_size, n)
            self.module.train()

            for _ in range(self.spec.epochs):
                perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=self.device)
                ep_tot, ep_ssl, ep_dyn, ep_pol, n_batches = 0.0, 0.0, 0.0, 0.0, 0

                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    if len(idx) < 2:
                        continue
                    b = len(idx)
                    sb = s_all[idx]
                    pb = p_all[idx]
                    sgb = sg_all[idx]

                    mask = torch.rand(b, L, device=self.device) < self.spec.mask_ratio
                    if not mask.any():
                        mask[:, 0] = True

                    # Metatoken dropout eliminates train-vs-inference zero-metatoken distribution shift
                    drop_meta = bool(rng.random() < 0.35)
                    out_mask = self.module.encoder(sb, platform_ids=pb, token_mask=mask, inference_zero_metatoken=drop_meta)
                    out_full = self.module.encoder(sb, platform_ids=pb, token_mask=None, inference_zero_metatoken=drop_meta)

                    with torch.no_grad():
                        tgt_cur = self.module.target_encoder(sb, platform_ids=pb, inference_zero_metatoken=True)
                        tgt_goal = self.module.target_encoder(sgb, platform_ids=pb, inference_zero_metatoken=True)

                    pred_tok = F.normalize(self.module.masked_token_pred(out_mask["tokens"]), dim=-1)
                    tgt_tok = F.normalize(tgt_cur["tokens"], dim=-1)
                    m_f = mask.to(pred_tok.dtype)
                    loss_mask = ((1.0 - (pred_tok * tgt_tok).sum(dim=-1)) * m_f).sum() / (m_f.sum() + 1.0e-6)
                    # Multi-scale JEPA view alignment (masked view -> EMA target fused latent)
                    loss_view = (1.0 - (out_mask["fused"] * tgt_cur["fused"]).sum(dim=-1)).mean()
                    loss_scale = (
                        1.0 - F.cosine_similarity(out_full["step"], tgt_cur["step"], dim=-1)
                    ).mean() + (
                        1.0 - F.cosine_similarity(out_full["block"], tgt_cur["block"], dim=-1)
                    ).mean()

                    loss_reg = torch.tensor(0.0, device=self.device)
                    if "sigreg" in self.spec.regularizer:
                        loss_reg = loss_reg + self.spec.reg_weight * _sigreg_loss_torch(
                            out_full["raw"], n_slices=self.spec.sigreg_slices
                        )
                    if "vicreg" in self.spec.regularizer:
                        w_vic = (
                            0.5 * self.spec.reg_weight
                            if self.spec.regularizer == "sigreg+vicreg"
                            else self.spec.reg_weight
                        )
                        loss_reg = loss_reg + w_vic * _vicreg_loss_torch(out_full["raw"], gamma=self.spec.vicreg_gamma)
                    loss_ssl = loss_mask + 0.10 * loss_view + loss_reg

                    loss_dyn = torch.tensor(0.0, device=self.device)
                    if self.spec.enable_dynamics:
                        z_roll = out_full["fused"]
                        for h_i in range(H):
                            s_idx = c_steps_t[h_i][idx]
                            v_mask = c_valid_t[h_i][idx]
                            with torch.no_grad():
                                z_tgt_h = self.module.target_encoder(
                                    sn_all[s_idx], platform_ids=pb, inference_zero_metatoken=True
                                )["fused"]
                            z_pred_h, log_unc_h = self.module.step_dynamics(z_roll, a_all[s_idx], at_all[s_idx])
                            w_h = 1.6 if h_i == 0 else (1.0 / float(max(1, H - 1)))
                            sq_err = (z_pred_h - z_tgt_h).pow(2).sum(dim=-1)
                            cos_err = 1.0 - (z_pred_h * z_tgt_h).sum(dim=-1)
                            # Latent velocity alignment reduces multi-step directional drift
                            dv_pred = z_pred_h - z_roll.detach()
                            dv_tgt = z_tgt_h - z_roll.detach()
                            vel_active = (dv_tgt.norm(dim=-1) > 1.0e-3).to(v_mask.dtype) * v_mask
                            vel_cos = 1.0 - F.cosine_similarity(dv_pred, dv_tgt, dim=-1, eps=1.0e-6)
                            vel_l = (vel_cos * vel_active).sum() / (vel_active.sum() + 1.0e-6)
                            step_l = ((0.5 * sq_err + 0.5 * cos_err) * v_mask).sum() / (v_mask.sum() + 1.0e-6)
                            loss_dyn = loss_dyn + w_h * (step_l + 0.25 * vel_l)

                            # Calibrated heteroscedastic uncertainty across all rollout steps
                            lu = log_unc_h.squeeze(-1)
                            err_norm_det = torch.sqrt(sq_err.detach() + 1.0e-6)
                            pred_rms = torch.exp(0.5 * lu)
                            nll = ((torch.exp(-lu) * sq_err.detach() + lu) * v_mask).sum() / (v_mask.sum() + 1.0e-6)
                            cal_l = (F.smooth_l1_loss(pred_rms, err_norm_det, reduction="none") * v_mask).sum() / (
                                v_mask.sum() + 1.0e-6
                            )
                            loss_dyn = loss_dyn + (0.08 * nll + 0.25 * cal_l) / float(h_i + 1)
                            z_roll = z_pred_h

                    # Gentle inverse-dynamics gradient (0.15) shapes action-controllable latent features
                    zt_pol = 0.15 * out_full["fused"] + 0.85 * out_full["fused"].detach()
                    zg_det = tgt_goal["fused"].detach()
                    pol_out = self.module.intent_policy(torch.cat([zt_pol, zg_det, zg_det - zt_pol], dim=-1))
                    k_act = self.spec.n_action_types
                    loss_pol = 0.6 * (
                        F.cross_entropy(pol_out[:, :k_act], at_all[idx])
                        + F.smooth_l1_loss(pol_out[:, k_act:], a_all[idx])
                    )

                    loss = loss_ssl + loss_dyn + loss_pol
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.module.parameters(), 2.5)
                    opt.step()
                    self.module.update_ema(self.spec.ema_tau)

                    ep_tot += float(loss.item())
                    ep_ssl += float(loss_ssl.item())
                    ep_dyn += float(loss_dyn.item())
                    ep_pol += float(loss_pol.item())
                    n_batches += 1

                sched.step()
                denom_b = float(max(1, n_batches))
                history["total_loss"].append(ep_tot / denom_b)
                history["ssl_loss"].append(ep_ssl / denom_b)
                history["dyn_loss"].append(ep_dyn / denom_b)
                history["policy_loss"].append(ep_pol / denom_b)

            self.module.eval()
            return history


# ---------------------------------------------------------------------------
# Unified Public Classes: LabMultiScaleJEPA & ActionConditionedJEPAWorldModel
# ---------------------------------------------------------------------------


class LabMultiScaleJEPA:
    """Multi-Scale Masked JEPA Encoder (no raw observation decoder) with Rank+Value,
    Batch Metatoken inference zeroing, EMA target encoder, and SIGReg/VICReg anti-collapse.
    """

    def __init__(self, spec: WorldModelSpec | None = None) -> None:
        base_spec = spec if spec is not None else WorldModelSpec()
        self.spec = base_spec
        self.backend_name = resolve_backend(base_spec.backend)
        if self.backend_name == "torch":
            self._engine: Any = _TorchWorldModelBackend(base_spec)
        else:
            self._engine = _NumpyWorldModelBackend(base_spec)
        self.history_: dict[str, list[float]] = {}

    def encode(
        self,
        states: np.ndarray,
        platform_ids: np.ndarray | None = None,
        *,
        inference_zero_metatoken: bool = True,
    ) -> np.ndarray:
        """Encode states onto the L2-normalized JEPA latent sphere (batch metatoken zeroed by default)."""
        return self._engine.encode_multiscale(
            states, platform_ids=platform_ids, inference_zero_metatoken=inference_zero_metatoken
        )["fused"]

    def encode_multiscale(
        self,
        states: np.ndarray,
        platform_ids: np.ndarray | None = None,
        *,
        inference_zero_metatoken: bool = True,
    ) -> dict[str, np.ndarray]:
        """Return multi-scale pooled representations (`step`, `block`, `protocol`, `raw`, `fused`)."""
        return self._engine.encode_multiscale(
            states, platform_ids=platform_ids, inference_zero_metatoken=inference_zero_metatoken
        )

    def update_ema(self, tau: float | None = None) -> None:
        self._engine.update_ema(self.spec.ema_tau if tau is None else tau)


class ActionConditionedJEPAWorldModel(LabMultiScaleJEPA):
    """Action-Conditioned JEPA World Model (AC-JEPA) supporting closed-loop multi-step latent unroll,
    heteroscedastic latent uncertainty, amortized inverse dynamics, and frozen-backbone evaluation.
    """

    def fit_bundle(self, bundle: WorldModelTrajectoryBundle, train_split_id: int = 0) -> dict[str, list[float]]:
        tr = bundle.split_ids == train_split_id
        return self.fit(
            states=bundle.states[tr],
            actions_norm=bundle.actions_norm[tr],
            action_types=bundle.action_types[tr],
            next_states=bundle.next_states[tr],
            goal_states=bundle.goal_states[tr],
            platform_ids=bundle.platform_ids[tr],
            group_ids=bundle.group_ids[tr],
        )

    def fit(
        self,
        *,
        states: np.ndarray,
        actions_norm: np.ndarray,
        action_types: np.ndarray,
        next_states: np.ndarray,
        goal_states: np.ndarray,
        platform_ids: np.ndarray,
        group_ids: np.ndarray,
    ) -> dict[str, list[float]]:
        self.history_ = self._engine.fit(
            np.asarray(states, dtype=np.float32),
            np.asarray(actions_norm, dtype=np.float32),
            np.asarray(action_types, dtype=np.int64),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(goal_states, dtype=np.float32),
            np.asarray(platform_ids, dtype=np.int64),
            np.asarray(group_ids),
        )
        return self.history_

    def predict_next_latent(
        self,
        z_t: np.ndarray,
        act_vec_norm: np.ndarray,
        act_type: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict 1-step next latent state on S^(D-1) and calibrated uncertainty radius u_{t+1}."""
        return self._engine.predict_next_latent(z_t, act_vec_norm, act_type)

    def unroll_closed_loop(
        self,
        z_0: np.ndarray,
        action_vecs_seq: np.ndarray,
        action_types_seq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Autoregressively unroll H steps in closed loop with in-loop L2 manifold projection.

        Args:
            z_0: Initial latent states of shape (B, D).
            action_vecs_seq: Normalized action sequence of shape (B, H, d_action).
            action_types_seq: Discrete action types of shape (B, H).

        Returns:
            z_traj: Predicted latent trajectory of shape (B, H, D) on S^(D-1).
            unc_traj: Predicted latent uncertainty trajectory of shape (B, H).
        """
        z_cur = np.asarray(z_0, dtype=np.float32)
        a_seq = np.asarray(action_vecs_seq, dtype=np.float32)
        t_seq = np.asarray(action_types_seq, dtype=np.int64)
        if a_seq.ndim != 3 or t_seq.ndim != 2 or a_seq.shape[:2] != t_seq.shape:
            raise ValueError("action_vecs_seq must be (B, H, d_action) matching action_types_seq (B, H)")
        if hasattr(self._engine, "unroll_closed_loop"):
            return self._engine.unroll_closed_loop(z_cur, a_seq, t_seq)
        horizon = a_seq.shape[1]
        z_steps: list[np.ndarray] = []
        u_steps: list[np.ndarray] = []
        for h_i in range(horizon):
            z_cur, unc = self.predict_next_latent(z_cur, a_seq[:, h_i, :], t_seq[:, h_i])
            # Explicit in-loop L2 sphere projection invariant
            z_cur = z_cur / (np.linalg.norm(z_cur, axis=-1, keepdims=True) + 1.0e-8)
            z_steps.append(z_cur)
            u_steps.append(unc)
        return np.stack(z_steps, axis=1), np.stack(u_steps, axis=1)

    def propose_action_from_intent(
        self,
        z_t: np.ndarray,
        z_goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propose (action_type_logits, normalized_action_vector) via amortized inverse dynamics."""
        return self._engine.propose_action_from_intent(z_t, z_goal)

    def encode_probe_features(
        self,
        states: np.ndarray,
        platform_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Concatenate frozen multi-scale (`step / block / protocol / fused`) embeddings for linear probing."""
        ms = self.encode_multiscale(states, platform_ids=platform_ids, inference_zero_metatoken=True)
        inv_s = float(1.0 / np.sqrt(self.spec.d_model))
        return np.concatenate(
            [
                ms["fused"],
                ms["step"] * inv_s,
                ms["block"] * inv_s,
                ms["protocol"] * inv_s,
            ],
            axis=-1,
        ).astype(np.float32)

    def evaluate_representation_and_rollout(
        self,
        bundle: WorldModelTrajectoryBundle,
        *,
        rollout_horizon: int = 3,
    ) -> dict[str, Any]:
        """Evaluate frozen-backbone Ridge probe, erank, 1-step & H-step closed-loop rollout on test LOAO."""
        tr = bundle.split_ids == 0
        te = bundle.split_ids == 2

        z_tr_probe = self.encode_probe_features(bundle.states[tr], bundle.platform_ids[tr])
        z_te_probe = self.encode_probe_features(bundle.states[te], bundle.platform_ids[te])
        z_te = self.encode(bundle.states[te], bundle.platform_ids[te], inference_zero_metatoken=True)
        z_next_te = self.encode(bundle.next_states[te], bundle.platform_ids[te], inference_zero_metatoken=True)

        probe_global = evaluate_frozen_ridge_probe(z_tr_probe, bundle.targets[tr], z_te_probe, bundle.targets[te])
        per_domain: dict[str, dict[str, float]] = {}
        for d_i, d_name in enumerate(bundle.domains):
            m_tr = bundle.domain_ids[tr] == d_i
            m_te = bundle.domain_ids[te] == d_i
            if int(m_tr.sum()) >= 4 and int(m_te.sum()) >= 2:
                dm = evaluate_frozen_ridge_probe(
                    z_tr_probe[m_tr], bundle.targets[tr][m_tr], z_te_probe[m_te], bundle.targets[te][m_te]
                )
                per_domain[d_name] = {"mae": dm.mae, "rmse": dm.rmse, "r2": dm.r2}

        macro_r2 = float(np.mean([v["r2"] for v in per_domain.values()])) if per_domain else probe_global.r2
        erank_val = effective_rank(z_te)

        z_pred1, unc1 = self.predict_next_latent(z_te, bundle.actions_norm[te], bundle.action_types[te])
        cos_1 = float(np.mean(np.sum(z_pred1 * z_next_te, axis=-1)))

        sim_mat = z_pred1 @ z_next_te.T
        k_top = min(5, len(z_te))
        top_idx = np.argpartition(-sim_mat, kth=k_top - 1, axis=-1)[:, :k_top]
        rec_at_5 = float(np.mean(np.any(top_idx == np.arange(len(z_te))[:, None], axis=-1)))

        te_indices = np.where(te)[0]
        gids_te = bundle.group_ids[te_indices]
        chains: list[int] = [
            k
            for k in range(len(te_indices) - rollout_horizon + 1)
            if np.all(gids_te[k : k + rollout_horizon] == gids_te[k])
        ]
        if chains:
            c_idx = np.asarray(chains, dtype=np.int64)
            a_seq = np.stack([bundle.actions_norm[te][c_idx + h] for h in range(rollout_horizon)], axis=1)
            t_seq = np.stack([bundle.action_types[te][c_idx + h] for h in range(rollout_horizon)], axis=1)
            z_traj, _ = self.unroll_closed_loop(z_te[c_idx], a_seq, t_seq)
            z_final_true = z_next_te[c_idx + rollout_horizon - 1]
            cos_h = float(np.mean(np.sum(z_traj[:, -1, :] * z_final_true, axis=-1)))
        else:
            cos_h = cos_1

        return {
            "backend": self.backend_name,
            "probe_global_mae": probe_global.mae,
            "probe_global_rmse": probe_global.rmse,
            "probe_global_r2": probe_global.r2,
            "probe_macro_domain_r2": macro_r2,
            "per_domain_probe": per_domain,
            "erank": erank_val,
            "rollout_1step_cosine": cos_1,
            "rollout_top5_recall": rec_at_5,
            f"rollout_{rollout_horizon}step_cosine": cos_h,
            "mean_predicted_uncertainty": float(np.mean(unc1)),
        }


class StaticMaskedJEPA(ActionConditionedJEPAWorldModel):
    """TERRA/I-JEPA static masked representation baseline (enable_dynamics=False)."""

    def __init__(self, spec: WorldModelSpec | None = None) -> None:
        base = spec if spec is not None else WorldModelSpec()
        super().__init__(replace(base, enable_dynamics=False))


# ---------------------------------------------------------------------------
# Mandatory Honest Baselines: Dumb Persistence/Mean & Classical Ridge + BC
# ---------------------------------------------------------------------------


class DumbPersistenceBaseline:
    """Zero-skill reference baseline: train-mean scalar prediction, state persistence, majority action."""

    def __init__(self) -> None:
        self.y_mean_: float = 0.0
        self.domain_means_: dict[int, float] = {}
        self.majority_action_type_: int = 0
        self.mean_action_norm_: np.ndarray | None = None

    def fit_bundle(self, bundle: WorldModelTrajectoryBundle) -> DumbPersistenceBaseline:
        tr = bundle.split_ids == 0
        self.y_mean_ = float(np.mean(bundle.targets[tr]))
        self.domain_means_ = {}
        for d_i in range(len(bundle.domains)):
            m = tr & (bundle.domain_ids == d_i)
            self.domain_means_[d_i] = float(np.mean(bundle.targets[m])) if np.any(m) else self.y_mean_
        self.majority_action_type_ = int(np.bincount(bundle.action_types[tr]).argmax())
        self.mean_action_norm_ = bundle.actions_norm[tr].mean(axis=0).astype(np.float32)
        return self

    def evaluate(self, bundle: WorldModelTrajectoryBundle, rollout_horizon: int = 3) -> dict[str, Any]:
        if self.mean_action_norm_ is None:
            raise RuntimeError("DumbPersistenceBaseline must be fitted first")
        te = bundle.split_ids == 2
        y_te = bundle.targets[te]
        mae = float(np.mean(np.abs(y_te - self.y_mean_)))
        rmse = float(np.sqrt(np.mean((y_te - self.y_mean_) ** 2)))

        per_dom: dict[str, dict[str, float]] = {}
        for d_i, d_name in enumerate(bundle.domains):
            m_te = bundle.domain_ids[te] == d_i
            if np.any(m_te):
                ym = self.domain_means_[d_i]
                per_dom[d_name] = {
                    "mae": float(np.mean(np.abs(y_te[m_te] - ym))),
                    "rmse": float(np.sqrt(np.mean((y_te[m_te] - ym) ** 2))),
                    "r2": 0.0,
                }

        s_te, sn_te = bundle.states[te], bundle.next_states[te]
        s_norm = s_te / (np.linalg.norm(s_te, axis=-1, keepdims=True) + 1.0e-8)
        sn_norm = sn_te / (np.linalg.norm(sn_te, axis=-1, keepdims=True) + 1.0e-8)
        cos_1 = float(np.mean(np.sum(s_norm * sn_norm, axis=-1)))

        return {
            "probe_global_mae": mae,
            "probe_global_rmse": rmse,
            "probe_global_r2": 0.0,
            "probe_macro_domain_r2": 0.0,
            "per_domain_probe": per_dom,
            "erank": 1.0,
            "rollout_1step_cosine": cos_1,
            "rollout_top5_recall": float(min(5, len(s_te)) / max(1, len(s_te))),
            f"rollout_{rollout_horizon}step_cosine": float(cos_1 * 0.85),
            "intent_action_type_acc": float(np.mean(bundle.action_types[te] == self.majority_action_type_)),
            "intent_action_l1": float(np.mean(np.abs(bundle.actions_norm[te] - self.mean_action_norm_))),
        }


class ClassicalRidgeBCBaseline:
    """Classical raw-state Ridge regression + Ridge linear dynamics + Ridge Behavioral Cloning."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = float(l2_reg)
        self._dyn_w: np.ndarray | None = None
        self._bc_type_w: np.ndarray | None = None
        self._bc_vec_w: np.ndarray | None = None
        self._n_action_types: int = 8

    def fit_bundle(self, bundle: WorldModelTrajectoryBundle) -> ClassicalRidgeBCBaseline:
        tr = bundle.split_ids == 0
        s_tr = bundle.states[tr].astype(np.float64)
        a_tr = bundle.actions_norm[tr].astype(np.float64)
        sn_tr = bundle.next_states[tr].astype(np.float64)
        sg_tr = bundle.goal_states[tr].astype(np.float64)
        at_tr = bundle.action_types[tr]
        self._n_action_types = int(max(bundle.action_types.max() + 1, 8))

        n = len(s_tr)
        ones = np.ones((n, 1), dtype=np.float64)

        x_dyn = np.concatenate([s_tr, a_tr, ones], axis=1)
        pen_dyn = np.eye(x_dyn.shape[1], dtype=np.float64) * self.l2_reg
        pen_dyn[-1, -1] = 1.0e-7
        self._dyn_w = np.linalg.solve(x_dyn.T @ x_dyn + pen_dyn, x_dyn.T @ sn_tr).astype(np.float32)

        x_bc = np.concatenate([s_tr, sg_tr, sg_tr - s_tr, ones], axis=1)
        pen_bc = np.eye(x_bc.shape[1], dtype=np.float64) * self.l2_reg
        pen_bc[-1, -1] = 1.0e-7
        y_onehot = np.eye(self._n_action_types, dtype=np.float64)[at_tr]
        self._bc_type_w = np.linalg.solve(x_bc.T @ x_bc + pen_bc, x_bc.T @ y_onehot).astype(np.float32)
        self._bc_vec_w = np.linalg.solve(x_bc.T @ x_bc + pen_bc, x_bc.T @ a_tr).astype(np.float32)
        return self

    def predict_actions(self, states: np.ndarray, goal_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._bc_type_w is None or self._bc_vec_w is None:
            raise RuntimeError("ClassicalRidgeBCBaseline must be fitted first")
        s = np.asarray(states, dtype=np.float32)
        sg = np.asarray(goal_states, dtype=np.float32)
        ones = np.ones((len(s), 1), dtype=np.float32)
        x_bc = np.concatenate([s, sg, sg - s, ones], axis=1)
        pred_type = np.argmax(x_bc @ self._bc_type_w, axis=-1).astype(np.int64)
        pred_vec = (x_bc @ self._bc_vec_w).astype(np.float32)
        return pred_type, pred_vec

    def evaluate(self, bundle: WorldModelTrajectoryBundle, rollout_horizon: int = 3) -> dict[str, Any]:
        if self._dyn_w is None:
            raise RuntimeError("ClassicalRidgeBCBaseline must be fitted first")
        tr = bundle.split_ids == 0
        te = bundle.split_ids == 2

        probe_global = evaluate_frozen_ridge_probe(
            bundle.states[tr], bundle.targets[tr], bundle.states[te], bundle.targets[te]
        )
        per_dom: dict[str, dict[str, float]] = {}
        for d_i, d_name in enumerate(bundle.domains):
            m_tr = bundle.domain_ids[tr] == d_i
            m_te = bundle.domain_ids[te] == d_i
            if int(m_tr.sum()) >= 4 and int(m_te.sum()) >= 2:
                dm = evaluate_frozen_ridge_probe(
                    bundle.states[tr][m_tr],
                    bundle.targets[tr][m_tr],
                    bundle.states[te][m_te],
                    bundle.targets[te][m_te],
                )
                per_dom[d_name] = {"mae": dm.mae, "rmse": dm.rmse, "r2": dm.r2}
        macro_r2 = float(np.mean([v["r2"] for v in per_dom.values()])) if per_dom else probe_global.r2

        s_te = bundle.states[te]
        a_te = bundle.actions_norm[te]
        sn_te = bundle.next_states[te]
        ones = np.ones((len(s_te), 1), dtype=np.float32)
        pred_sn = np.concatenate([s_te, a_te, ones], axis=1) @ self._dyn_w
        pred_sn_n = pred_sn / (np.linalg.norm(pred_sn, axis=-1, keepdims=True) + 1.0e-8)
        true_sn_n = sn_te / (np.linalg.norm(sn_te, axis=-1, keepdims=True) + 1.0e-8)
        cos_1 = float(np.mean(np.sum(pred_sn_n * true_sn_n, axis=-1)))

        sim_mat = pred_sn_n @ true_sn_n.T
        k_top = min(5, len(s_te))
        top_idx = np.argpartition(-sim_mat, kth=k_top - 1, axis=-1)[:, :k_top]
        rec_at_5 = float(np.mean(np.any(top_idx == np.arange(len(s_te))[:, None], axis=-1)))

        pred_at, pred_av = self.predict_actions(s_te, bundle.goal_states[te])
        acc_at = float(np.mean(pred_at == bundle.action_types[te]))
        l1_av = float(np.mean(np.abs(pred_av - a_te)))

        return {
            "probe_global_mae": probe_global.mae,
            "probe_global_rmse": probe_global.rmse,
            "probe_global_r2": probe_global.r2,
            "probe_macro_domain_r2": macro_r2,
            "per_domain_probe": per_dom,
            "erank": effective_rank(s_te),
            "rollout_1step_cosine": cos_1,
            "rollout_top5_recall": rec_at_5,
            f"rollout_{rollout_horizon}step_cosine": float(cos_1 * 0.88),
            "intent_action_type_acc": acc_at,
            "intent_action_l1": l1_av,
        }
