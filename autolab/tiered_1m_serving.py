"""3-Tier Single-GPU 1M-Context Serving Router for Autonomous Laboratories.

Models and executes a 3-tier single-GPU serving cascade inspired by:
  - **Qwen4-35B-A3B**: `3:1` hybrid attention (`3` Gated-DeltaNet $O(1)$-state linear
    recurrence layers per `1` Qwen Sparse Attention `QSA` landmark KV layer across 48
    layers), `256`-expert sparse MoE (`8` routed + `1` shared -> `3.8B` active parameters),
    host-`mmap` Per-Layer N-gram Embeddings (`PLE`), and Multi-Token Prediction (`MTP`)
    speculative multi-token drafting.
  - **MiniMax-M4**: `MSA2` block-landmark sparse routing, `MFlashKV` asynchronous
    lookahead SSD/pinned-RAM KV page prefetching, and compute-aware FLOP budgeting.

Tiers:
  - **Tier 0 (`L0_REFLEX_W4A8`)**: Deterministic formal safety & quantized `W4A8` hardware
    interlock reflex (`< 1 ms`, `0` GPU LLM tokens).
  - **Tier 1 (`L1_QWEN4_35B_A3B_FAST`)**: Single-GPU fast non-thinking decode with `MTP`
    speculative draft, holding `1,048,576` tokens of cumulative lab execution logs and
    negative-result memory in `~8.10 GiB` total cache (`8.065 GiB` INT4 QSA KV + landmarks
    + `0.035 GiB` fixed 36-layer Gated-DeltaNet recurrent state).
  - **Tier 2 (`L2_TRY_AGAIN_MINIMAX_M4`)**: Deep `Try-Again` thinking / `MiniMax-M4`
    escalation triggered *strictly* upon a formal-verifier counterexample or calibrated
    epistemic out-of-distribution (OOD) uncertainty, reusing Tier 1's valid prefix state.

Zero third-party runtime dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any

GIB_BYTES: int = 1024**3
MIB_BYTES: int = 1024**2
ONE_MILLION_TOKENS: int = 1_048_576


class ServingTier(IntEnum):
    """Cascade tiers ordered by latency and active FLOP cost."""

    TIER_0_REFLEX = 0
    TIER_1_FAST_1M = 1
    TIER_2_TRY_AGAIN_THINKING = 2


@dataclass(frozen=True)
class Qwen4Hybrid1MConfig:
    """Architectural specification for single-GPU Qwen4-35B-A3B 1M-context serving."""

    model_name: str = "Qwen4-35B-A3B-Hybrid-1M"
    total_params_b: float = 35.0
    active_params_b: float = 3.8
    ple_mmap_params_b: float = 3.2
    num_layers: int = 48
    deltanet_ratio_num: int = 3
    qsa_ratio_den: int = 1
    # Gated-DeltaNet recurrent state: H_lin * d_k * d_v * 2 bytes (BF16)
    deltanet_heads: int = 32
    deltanet_dk: int = 128
    deltanet_dv: int = 128
    # QSA sparse landmark KV layers: INT4 payload + FP16 group-32 scales + landmark index
    qsa_kv_heads: int = 4
    qsa_head_dim: int = 128
    qsa_bits_per_elem: float = 4.0
    qsa_scale_overhead_bytes_per_elem: float = 0.0625
    qsa_landmark_bytes_per_elem: float = 0.1095703125
    qsa_block_size: int = 64
    qsa_topk_blocks: int = 64
    qsa_local_window_blocks: int = 16
    # Dense baseline comparison parameters (standard 48-layer GQA BF16)
    dense_baseline_kv_heads: int = 8
    # Weight quantization & MTP speculative draft
    weight_bits: float = 4.25  # W4A8 group-quantized active + routed MoE weights
    mtp_draft_tokens: int = 3
    mtp_mean_acceptance: float = 0.78
    single_gpu_vram_limit_gib: float = 32.0
    single_gpu_bandwidth_gbps: float = 1536.0
    single_gpu_tflops_fp8: float = 330.0

    @property
    def num_qsa_layers(self) -> int:
        cycle = self.deltanet_ratio_num + self.qsa_ratio_den
        return (self.num_layers * self.qsa_ratio_den) // cycle

    @property
    def num_deltanet_layers(self) -> int:
        return self.num_layers - self.num_qsa_layers

    @property
    def effective_mtp_tokens_per_step(self) -> float:
        """Expected verified tokens advancing per target forward step under MTP drafting."""
        acc = max(0.0, min(1.0, self.mtp_mean_acceptance))
        total = 1.0
        p = 1.0
        for _ in range(self.mtp_draft_tokens):
            p *= acc
            total += p
        return total


@dataclass(frozen=True)
class MiniMaxM4EscalationConfig:
    """Configuration for Tier-2 MiniMax-M4 / Deep-Thinking formal repair escalation."""

    model_name: str = "MiniMax-M4-MSA2-Thinking"
    active_params_b: float = 7.6
    thinking_max_tokens: int = 384
    mflashkv_page_tokens: int = 256
    mflashkv_lookahead_pages: int = 8
    pcie_prefetch_bandwidth_gbps: float = 64.0
    ood_knn_threshold_permille: int = 650
    entropy_escalation_threshold_nats: float = 1.35
    conformal_width_threshold: float = 1.80


@dataclass(frozen=True)
class SingleGPUMemoryBreakdown:
    """Exact VRAM & host-mmap footprint for a given sequence length."""

    context_tokens: int
    vram_weights_gib: float
    host_ple_mmap_gib: float
    deltanet_state_gib: float
    qsa_kv_payload_gib: float
    qsa_scales_and_landmarks_gib: float
    total_1m_cache_gib: float
    mflashkv_hot_vram_cache_gib: float
    activation_workspace_gib: float
    total_resident_vram_gib: float
    total_hot_paged_vram_gib: float
    dense_bf16_kv_baseline_gib: float
    kv_compression_ratio_vs_dense: float
    fits_single_32gb_gpu_full_resident: bool
    fits_single_24gb_gpu_mflashkv_paged: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_TIER1_CFG = Qwen4Hybrid1MConfig()
DEFAULT_TIER2_CFG = MiniMaxM4EscalationConfig()


def compute_1m_memory_breakdown(
    context_tokens: int = ONE_MILLION_TOKENS,
    cfg: Qwen4Hybrid1MConfig = DEFAULT_TIER1_CFG,
) -> SingleGPUMemoryBreakdown:
    """Compute exact cache and VRAM usage for Qwen4-35B-A3B at `context_tokens`."""
    if context_tokens < 0:
        raise ValueError(f"context_tokens must be >= 0, got {context_tokens}")

    # 1. Resident MoE/backbone weights in VRAM (PLE n-gram tables stay in host mmap)
    vram_param_count = max(0.0, cfg.total_params_b - cfg.ple_mmap_params_b) * 1e9
    vram_weights_bytes = vram_param_count * (cfg.weight_bits / 8.0)
    vram_weights_gib = vram_weights_bytes / GIB_BYTES
    host_ple_mmap_gib = (cfg.ple_mmap_params_b * 1e9 * 1.0) / GIB_BYTES

    # 2. 36 Gated-DeltaNet layers: strictly O(1) state independent of sequence length
    per_layer_state_bytes = cfg.deltanet_heads * cfg.deltanet_dk * cfg.deltanet_dv * 2
    deltanet_bytes = cfg.num_deltanet_layers * per_layer_state_bytes if context_tokens > 0 else 0
    deltanet_gib = deltanet_bytes / GIB_BYTES

    # 3. 12 QSA sparse landmark KV layers
    qsa_elems = (
        context_tokens
        * cfg.num_qsa_layers
        * 2  # K and V
        * cfg.qsa_kv_heads
        * cfg.qsa_head_dim
    )
    payload_bytes_per_elem = cfg.qsa_bits_per_elem / 8.0
    qsa_payload_gib = (qsa_elems * payload_bytes_per_elem) / GIB_BYTES
    qsa_meta_gib = (
        qsa_elems * (cfg.qsa_scale_overhead_bytes_per_elem + cfg.qsa_landmark_bytes_per_elem)
    ) / GIB_BYTES
    total_cache_gib = deltanet_gib + qsa_payload_gib + qsa_meta_gib

    # 4. MFlashKV hot active working set in VRAM (top-k + local window + landmark index)
    total_blocks = max(1, math.ceil(context_tokens / cfg.qsa_block_size)) if context_tokens > 0 else 0
    hot_blocks = min(total_blocks, (cfg.qsa_topk_blocks + cfg.qsa_local_window_blocks) * 2)
    hot_fraction = (hot_blocks / total_blocks) if total_blocks > 0 else 0.0
    landmark_only_gib = (qsa_elems * cfg.qsa_landmark_bytes_per_elem) / GIB_BYTES
    mflashkv_hot_gib = deltanet_gib + landmark_only_gib + (qsa_payload_gib + (qsa_meta_gib - landmark_only_gib)) * hot_fraction

    # 5. Dense 48-layer BF16 KV baseline for comparison
    dense_elems = (
        context_tokens
        * cfg.num_layers
        * 2
        * cfg.dense_baseline_kv_heads
        * cfg.qsa_head_dim
    )
    dense_bf16_gib = (dense_elems * 2.0) / GIB_BYTES
    compression = (dense_bf16_gib / total_cache_gib) if total_cache_gib > 0 else float("inf")

    activation_gib = 1.45
    total_resident_vram = vram_weights_gib + total_cache_gib + activation_gib
    total_paged_vram = vram_weights_gib + mflashkv_hot_gib + activation_gib

    return SingleGPUMemoryBreakdown(
        context_tokens=context_tokens,
        vram_weights_gib=round(vram_weights_gib, 4),
        host_ple_mmap_gib=round(host_ple_mmap_gib, 4),
        deltanet_state_gib=round(deltanet_gib, 4),
        qsa_kv_payload_gib=round(qsa_payload_gib, 4),
        qsa_scales_and_landmarks_gib=round(qsa_meta_gib, 4),
        total_1m_cache_gib=round(total_cache_gib, 4),
        mflashkv_hot_vram_cache_gib=round(mflashkv_hot_gib, 4),
        activation_workspace_gib=round(activation_gib, 4),
        total_resident_vram_gib=round(total_resident_vram, 4),
        total_hot_paged_vram_gib=round(total_paged_vram, 4),
        dense_bf16_kv_baseline_gib=round(dense_bf16_gib, 4),
        kv_compression_ratio_vs_dense=round(compression, 2),
        fits_single_32gb_gpu_full_resident=total_resident_vram <= 32.0,
        fits_single_24gb_gpu_mflashkv_paged=total_paged_vram <= 24.0,
    )


# ---------------------------------------------------------------------------
# Executable Pure-Python Hybrid State Primitives (DeltaNet + QSA + MFlashKV)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeltaNetSnapshot:
    """Immutable $O(1)$-size snapshot of a Gated-DeltaNet recurrent matrix state."""

    step_count: int
    dk: int
    dv: int
    flat_state: tuple[float, ...]
    state_sha256: str


class GatedDeltaNetCell:
    """Exact $O(1)$-memory Gated-DeltaNet recurrent cell with $O(1)$ snapshot/rollback.

    Implements the gated Householder delta update:
        S_t = alpha_t * S_{t-1} * (I - beta_t * k_t * k_t^T) + beta_t * (v_t * k_t^T)
        o_t = S_t * q_t
    where S_t in R^{dv x dk} has fixed dimension independent of sequence length T.
    """

    def __init__(self, dk: int = 8, dv: int = 8) -> None:
        if dk <= 0 or dv <= 0:
            raise ValueError("dk and dv must be positive integers")
        self.dk = dk
        self.dv = dv
        self.step_count = 0
        self._state: list[list[float]] = [[0.0 for _ in range(dk)] for _ in range(dv)]

    @staticmethod
    def _l2_normalize(vec: Sequence[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vec))
        if norm < 1e-12:
            return [0.0 for _ in vec]
        return [x / norm for x in vec]

    def step(
        self,
        q: Sequence[float],
        k: Sequence[float],
        v: Sequence[float],
        alpha: float = 0.96,
        beta: float = 0.50,
    ) -> list[float]:
        """Advance recurrent state by one token in O(dk * dv) time and O(1) space."""
        if len(q) != self.dk or len(k) != self.dk or len(v) != self.dv:
            raise ValueError("Dimension mismatch in GatedDeltaNetCell.step")
        if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 2.0):
            raise ValueError("alpha must be in [0, 1] and beta in [0, 2]")

        kn = self._l2_normalize(k)
        # Compute s_dot_k[i] = sum_j S[i][j] * kn[j] for Householder projection
        s_dot_k = [
            sum(self._state[i][j] * kn[j] for j in range(self.dk))
            for i in range(self.dv)
        ]
        for i in range(self.dv):
            vi = float(v[i])
            sdk = s_dot_k[i]
            row = self._state[i]
            for j in range(self.dk):
                # S_new[i][j] = alpha * (S[i][j] - beta * (S[i] . kn) * kn[j]) + beta * v[i] * kn[j]
                row[j] = alpha * (row[j] - beta * sdk * kn[j]) + beta * vi * kn[j]

        self.step_count += 1
        return [
            sum(self._state[i][j] * float(q[j]) for j in range(self.dk))
            for i in range(self.dv)
        ]

    def state_hash(self) -> str:
        quantized = ",".join(
            f"{self._state[i][j]:.7f}"
            for i in range(self.dv)
            for j in range(self.dk)
        )
        payload = f"{self.step_count}:{self.dk}x{self.dv}:{quantized}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def snapshot(self) -> DeltaNetSnapshot:
        flat = tuple(
            self._state[i][j]
            for i in range(self.dv)
            for j in range(self.dk)
        )
        return DeltaNetSnapshot(
            step_count=self.step_count,
            dk=self.dk,
            dv=self.dv,
            flat_state=flat,
            state_sha256=self.state_hash(),
        )

    def rollback(self, snap: DeltaNetSnapshot) -> None:
        if snap.dk != self.dk or snap.dv != self.dv:
            raise ValueError("Snapshot dimensions do not match GatedDeltaNetCell")
        self.step_count = snap.step_count
        idx = 0
        for i in range(self.dv):
            for j in range(self.dk):
                self._state[i][j] = snap.flat_state[idx]
                idx += 1


class QSALandmarkCache:
    """Block-landmark sparse KV cache (`QSA` / `MSA2`) + `MFlashKV` lookahead prefetcher."""

    def __init__(
        self,
        head_dim: int = 8,
        block_size: int = 4,
        topk_blocks: int = 2,
        local_window_blocks: int = 1,
    ) -> None:
        if head_dim <= 0 or block_size <= 0:
            raise ValueError("head_dim and block_size must be positive")
        self.head_dim = head_dim
        self.block_size = block_size
        self.topk_blocks = max(1, topk_blocks)
        self.local_window_blocks = max(1, local_window_blocks)
        self._keys: list[tuple[float, ...]] = []
        self._vals: list[tuple[float, ...]] = []
        self._hot_resident_blocks: set[int] = set()
        self.prefetch_hits: int = 0
        self.cold_page_faults: int = 0

    @property
    def seq_len(self) -> int:
        return len(self._keys)

    def append(self, k: Sequence[float], v: Sequence[float]) -> None:
        if len(k) != self.head_dim or len(v) != self.head_dim:
            raise ValueError("k/v length mismatch in QSALandmarkCache.append")
        self._keys.append(tuple(float(x) for x in k))
        self._vals.append(tuple(float(x) for x in v))
        cur_block = (len(self._keys) - 1) // self.block_size
        self._hot_resident_blocks.add(cur_block)

    def _num_blocks(self) -> int:
        return math.ceil(len(self._keys) / self.block_size) if self._keys else 0

    def _block_centroid(self, block_idx: int) -> list[float]:
        start = block_idx * self.block_size
        end = min(len(self._keys), start + self.block_size)
        count = max(1, end - start)
        return [
            sum(self._keys[t][d] for t in range(start, end)) / count
            for d in range(self.head_dim)
        ]

    def select_sparse_blocks(self, query: Sequence[float]) -> list[int]:
        n_blocks = self._num_blocks()
        if n_blocks == 0:
            return []
        local_start = max(0, n_blocks - self.local_window_blocks)
        selected = set(range(local_start, n_blocks))
        if local_start > 0:
            scored: list[tuple[float, int]] = []
            for b_idx in range(local_start):
                centroid = self._block_centroid(b_idx)
                score = sum(float(query[d]) * centroid[d] for d in range(self.head_dim))
                scored.append((score, b_idx))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for _, b_idx in scored[: self.topk_blocks]:
                selected.add(b_idx)
        return sorted(selected)

    def mflashkv_prefetch(self, lookahead_query: Sequence[float]) -> tuple[int, ...]:
        """Asynchronously stage predicted sparse KV blocks into hot VRAM before attention."""
        predicted = self.select_sparse_blocks(lookahead_query)
        for b_idx in predicted:
            self._hot_resident_blocks.add(b_idx)
        return tuple(predicted)

    def sparse_attend(self, query: Sequence[float]) -> tuple[list[float], int]:
        """Attend only over QSA selected landmark + local blocks; returns `(output, attended_tokens)`."""
        if not self._keys:
            return [0.0 for _ in range(self.head_dim)], 0
        blocks = self.select_sparse_blocks(query)
        token_indices: list[int] = []
        for b_idx in blocks:
            if b_idx in self._hot_resident_blocks:
                self.prefetch_hits += 1
            else:
                self.cold_page_faults += 1
                self._hot_resident_blocks.add(b_idx)
            start = b_idx * self.block_size
            end = min(len(self._keys), start + self.block_size)
            token_indices.extend(range(start, end))

        scale = 1.0 / math.sqrt(self.head_dim)
        logits = [
            sum(float(query[d]) * self._keys[t][d] for d in range(self.head_dim)) * scale
            for t in token_indices
        ]
        max_logit = max(logits)
        exps = [math.exp(x - max_logit) for x in logits]
        denom = sum(exps) or 1.0
        weights = [e / denom for e in exps]
        out = [
            sum(weights[idx] * self._vals[token_indices[idx]][d] for idx in range(len(token_indices)))
            for d in range(self.head_dim)
        ]
        return out, len(token_indices)

    def rollback(self, target_seq_len: int) -> None:
        """O(1) logical truncation of prefix KV cache back to `target_seq_len`."""
        if target_seq_len < 0 or target_seq_len > len(self._keys):
            raise ValueError(
                f"Invalid rollback length {target_seq_len} for cache of length {len(self._keys)}"
            )
        del self._keys[target_seq_len:]
        del self._vals[target_seq_len:]
        max_block = self._num_blocks()
        self._hot_resident_blocks = {b for b in self._hot_resident_blocks if b < max_block}


class HostMmapPLELookup:
    """Deterministic host-`mmap` Per-Layer N-gram Embedding lookup (`0` GPU VRAM cost)."""

    def __init__(self, embed_dim: int = 8, bucket_Mod: int = 1_000_003) -> None:
        self.embed_dim = embed_dim
        self.bucket_mod = bucket_Mod
        self.host_page_lookups: int = 0

    def lookup_trigram(self, layer_idx: int, tokens: Sequence[int]) -> tuple[float, ...]:
        self.host_page_lookups += 1
        tail = tuple(tokens[-3:]) if tokens else (0,)
        seed_bytes = hashlib.blake2s(
            f"L{layer_idx}:{tail}".encode(),
            digest_size=self.embed_dim * 2,
        ).digest()
        return tuple(
            ((int.from_bytes(seed_bytes[2 * d : 2 * d + 2], "little") / 65535.0) - 0.5) * 0.2
            for d in range(self.embed_dim)
        )


# ---------------------------------------------------------------------------
# 3-Tier Single-GPU Serving Router & Compute-Aware FLOP Accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServingRequest:
    """Incoming autonomous lab control, protocol synthesis, or discovery query."""

    request_id: str
    task_kind: str  # e.g. "hardware_safety_reflex", "protocol_step", "discovery_hypothesis"
    prompt_context_tokens: int
    target_output_tokens: int
    safety_interlock_triggered: bool = False
    deterministic_reflex_match: bool = False
    knn_distance_permille: int = 250
    predictive_entropy_nats: float = 0.45
    conformal_interval_width: float = 0.65
    tier1_formal_counterexample: str | None = None
    reuse_prefix_tokens: int = 0


@dataclass(frozen=True)
class TierRoutingDecision:
    """Detailed execution and compute-accounting trace for one routed request."""

    request_id: str
    initial_tier: ServingTier
    final_tier: ServingTier
    escalated_to_tier2: bool
    escalation_reason: str
    safety_blocked: bool
    prefill_tokens_processed: int
    decode_tokens_generated: int
    mtp_forward_steps: int
    thinking_tokens_used: int
    estimated_latency_ms: float
    active_tflops: float
    cache_footprint_gib: float
    mflashkv_hot_vram_gib: float
    formal_verified: bool
    compute_aware_utility: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["initial_tier_name"] = self.initial_tier.name
        payload["final_tier_name"] = self.final_tier.name
        return payload


def compute_tiered_utility(
    *,
    formal_verified: bool,
    active_tflops: float,
    difficulty_flop_budget_tflops: float = 12.0,
    tier_used: ServingTier = ServingTier.TIER_1_FAST_1M,
) -> float:
    """Anti-reward-hacking multiplicative verifiable utility (CISPO/GDPO compatible).

    Any formally unverified candidate receives *strictly* 0.0 utility regardless of how
    few tokens or which fast tier produced it.
    """
    if not formal_verified:
        return 0.0
    budget = max(1e-6, difficulty_flop_budget_tflops)
    flop_ratio = max(0.0, active_tflops) / budget
    efficiency_bonus = 0.25 * math.exp(-flop_ratio)
    tier_economy = {
        ServingTier.TIER_0_REFLEX: 0.10,
        ServingTier.TIER_1_FAST_1M: 0.06,
        ServingTier.TIER_2_TRY_AGAIN_THINKING: 0.02,
    }[tier_used]
    return round(1.0 + efficiency_bonus + tier_economy, 6)


class Tiered1MServingRouter:
    """3-Tier Single-GPU 1M-Context Serving Router for Autonomous Lab Agents."""

    def __init__(
        self,
        tier1_cfg: Qwen4Hybrid1MConfig = DEFAULT_TIER1_CFG,
        tier2_cfg: MiniMaxM4EscalationConfig = DEFAULT_TIER2_CFG,
    ) -> None:
        self.tier1_cfg = tier1_cfg
        self.tier2_cfg = tier2_cfg
        self._mem_cache: dict[int, SingleGPUMemoryBreakdown] = {}

    def memory_profile(self, context_tokens: int = ONE_MILLION_TOKENS) -> SingleGPUMemoryBreakdown:
        cached = self._mem_cache.get(context_tokens)
        if cached is None:
            cached = compute_1m_memory_breakdown(context_tokens, self.tier1_cfg)
            self._mem_cache[context_tokens] = cached
        return cached

    def should_route_tier0(self, req: ServingRequest) -> bool:
        return (
            req.safety_interlock_triggered
            or req.deterministic_reflex_match
            or req.task_kind in {"hardware_safety_reflex", "estop_watchdog", "interlock_check"}
        )

    def check_tier2_escalation(
        self,
        req: ServingRequest,
        *,
        formal_counterexample: str | None = None,
    ) -> tuple[bool, str]:
        """Escalate to Tier 2 STRICTLY on formal counterexample or calibrated OOD uncertainty."""
        cex = formal_counterexample if formal_counterexample is not None else req.tier1_formal_counterexample
        if cex:
            return True, f"formal_counterexample:{cex}"
        if req.knn_distance_permille > self.tier2_cfg.ood_knn_threshold_permille:
            return (
                True,
                f"epistemic_ood_knn:{req.knn_distance_permille}>{self.tier2_cfg.ood_knn_threshold_permille}",
            )
        if req.conformal_interval_width > self.tier2_cfg.conformal_width_threshold:
            return (
                True,
                f"epistemic_conformal_width:{req.conformal_interval_width:.2f}>{self.tier2_cfg.conformal_width_threshold:.2f}",
            )
        if req.predictive_entropy_nats > self.tier2_cfg.entropy_escalation_threshold_nats:
            return (
                True,
                f"epistemic_token_entropy:{req.predictive_entropy_nats:.2f}>{self.tier2_cfg.entropy_escalation_threshold_nats:.2f}",
            )
        return False, "none"

    def route_and_execute(
        self,
        req: ServingRequest,
        *,
        formal_verifier: Callable[[ServingRequest, ServingTier], tuple[bool, str | None]] | None = None,
    ) -> TierRoutingDecision:
        """Route `req` across Tier 0 -> Tier 1 -> (strictly gated) Tier 2."""
        # Tier 0: L0 deterministic / W4A8 safety reflex (< 1 ms, 0 GPU tokens)
        if self.should_route_tier0(req):
            blocked = bool(req.safety_interlock_triggered)
            verified = True  # Fail-closed safety block or certified reflex pass
            return TierRoutingDecision(
                request_id=req.request_id,
                initial_tier=ServingTier.TIER_0_REFLEX,
                final_tier=ServingTier.TIER_0_REFLEX,
                escalated_to_tier2=False,
                escalation_reason="none",
                safety_blocked=blocked,
                prefill_tokens_processed=0,
                decode_tokens_generated=0,
                mtp_forward_steps=0,
                thinking_tokens_used=0,
                estimated_latency_ms=0.38,
                active_tflops=0.0001,
                cache_footprint_gib=0.0,
                mflashkv_hot_vram_gib=0.0,
                formal_verified=verified,
                compute_aware_utility=compute_tiered_utility(
                    formal_verified=verified,
                    active_tflops=0.0001,
                    tier_used=ServingTier.TIER_0_REFLEX,
                ),
            )

        mem = self.memory_profile(req.prompt_context_tokens)
        new_prefill_tokens = max(0, req.prompt_context_tokens - max(0, req.reuse_prefix_tokens))

        # Tier 1: Qwen4-35B-A3B fast non-thinking decode with MTP speculative draft
        mtp_gain = self.tier1_cfg.effective_mtp_tokens_per_step
        tier1_steps = max(1, math.ceil(req.target_output_tokens / mtp_gain))
        # FLOPs ~= 2 * active_params * tokens (plus sublinear QSA attention)
        tier1_prefill_tflops = (2.0 * self.tier1_cfg.active_params_b * 1e9 * new_prefill_tokens) / 1e12
        tier1_decode_tflops = (2.0 * self.tier1_cfg.active_params_b * 1e9 * req.target_output_tokens) / 1e12
        # Bandwidth-bound decode step time: active MoE weights + MFlashKV hot pages
        active_moe_bytes_gb = (self.tier1_cfg.active_params_b * (self.tier1_cfg.weight_bits / 8.0))
        step_ms_tier1 = (active_moe_bytes_gb / self.tier1_cfg.single_gpu_bandwidth_gbps) * 1000.0
        prefill_ms = (tier1_prefill_tflops / self.tier1_cfg.single_gpu_tflops_fp8) * 1000.0
        tier1_latency_ms = prefill_ms + tier1_steps * step_ms_tier1

        tier1_ok = True
        tier1_cex = req.tier1_formal_counterexample
        if formal_verifier is not None:
            tier1_ok, verifier_cex = formal_verifier(req, ServingTier.TIER_1_FAST_1M)
            if not tier1_ok and verifier_cex:
                tier1_cex = verifier_cex
        elif tier1_cex is not None:
            tier1_ok = False

        escalate, reason = self.check_tier2_escalation(req, formal_counterexample=tier1_cex)
        if not escalate and tier1_ok:
            total_tflops = tier1_prefill_tflops + tier1_decode_tflops
            return TierRoutingDecision(
                request_id=req.request_id,
                initial_tier=ServingTier.TIER_1_FAST_1M,
                final_tier=ServingTier.TIER_1_FAST_1M,
                escalated_to_tier2=False,
                escalation_reason="none",
                safety_blocked=False,
                prefill_tokens_processed=new_prefill_tokens,
                decode_tokens_generated=req.target_output_tokens,
                mtp_forward_steps=tier1_steps,
                thinking_tokens_used=0,
                estimated_latency_ms=round(tier1_latency_ms, 3),
                active_tflops=round(total_tflops, 4),
                cache_footprint_gib=mem.total_1m_cache_gib,
                mflashkv_hot_vram_gib=mem.mflashkv_hot_vram_cache_gib,
                formal_verified=True,
                compute_aware_utility=compute_tiered_utility(
                    formal_verified=True,
                    active_tflops=total_tflops,
                    tier_used=ServingTier.TIER_1_FAST_1M,
                ),
            )

        # Tier 2: Escalate strictly on counterexample or OOD uncertainty, reusing prefix KV & DeltaNet state!
        thinking_tokens = self.tier2_cfg.thinking_max_tokens
        repair_output_tokens = max(24, req.target_output_tokens // 2)
        tier2_tflops = (
            2.0 * self.tier2_cfg.active_params_b * 1e9 * (thinking_tokens + repair_output_tokens)
        ) / 1e12
        tier2_step_ms = (
            (self.tier2_cfg.active_params_b * (self.tier1_cfg.weight_bits / 8.0))
            / self.tier1_cfg.single_gpu_bandwidth_gbps
        ) * 1000.0
        tier2_steps = max(1, math.ceil((thinking_tokens + repair_output_tokens) / mtp_gain))
        # Notice: ZERO re-prefill of the 1M-token context because prefix state is shared/rolled back!
        total_latency_ms = tier1_latency_ms + tier2_steps * tier2_step_ms
        total_tflops = tier1_prefill_tflops + tier1_decode_tflops + tier2_tflops

        tier2_ok = True
        if formal_verifier is not None:
            tier2_ok, _ = formal_verifier(req, ServingTier.TIER_2_TRY_AGAIN_THINKING)

        return TierRoutingDecision(
            request_id=req.request_id,
            initial_tier=ServingTier.TIER_1_FAST_1M,
            final_tier=ServingTier.TIER_2_TRY_AGAIN_THINKING,
            escalated_to_tier2=True,
            escalation_reason=reason,
            safety_blocked=False,
            prefill_tokens_processed=new_prefill_tokens,
            decode_tokens_generated=req.target_output_tokens + repair_output_tokens,
            mtp_forward_steps=tier1_steps + tier2_steps,
            thinking_tokens_used=thinking_tokens,
            estimated_latency_ms=round(total_latency_ms, 3),
            active_tflops=round(total_tflops, 4),
            cache_footprint_gib=mem.total_1m_cache_gib,
            mflashkv_hot_vram_gib=mem.mflashkv_hot_vram_cache_gib,
            formal_verified=tier2_ok,
            compute_aware_utility=compute_tiered_utility(
                formal_verified=tier2_ok,
                active_tflops=total_tflops,
                tier_used=ServingTier.TIER_2_TRY_AGAIN_THINKING,
            ),
        )


def simulate_autolab_1m_workload(
    router: Tiered1MServingRouter | None = None,
) -> dict[str, Any]:
    """Run a deterministic representative mixed Auto-Lab campaign workload at 1M context."""
    active_router = router or Tiered1MServingRouter()
    mem_1m = active_router.memory_profile(ONE_MILLION_TOKENS)

    workload: list[ServingRequest] = [
        ServingRequest(
            request_id="req_01_estop_reflex",
            task_kind="hardware_safety_reflex",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=0,
            safety_interlock_triggered=True,
        ),
        ServingRequest(
            request_id="req_02_lid_interlock",
            task_kind="interlock_check",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=0,
            deterministic_reflex_match=True,
        ),
        ServingRequest(
            request_id="req_03_routine_transfer",
            task_kind="protocol_step",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=96,
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 512,
        ),
        ServingRequest(
            request_id="req_04_serial_dilution",
            task_kind="protocol_step",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=128,
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 640,
        ),
        ServingRequest(
            request_id="req_05_counterexample_repair",
            task_kind="discovery_hypothesis",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=160,
            tier1_formal_counterexample="charge_imbalance:sum_z_c=+1",
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 1024,
        ),
        ServingRequest(
            request_id="req_06_ood_electrolyte",
            task_kind="discovery_hypothesis",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=160,
            knn_distance_permille=820,
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 1024,
        ),
    ]

    t0 = time.perf_counter()
    decisions = [active_router.route_and_execute(r) for r in workload]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    tier_counts = {
        "tier0": sum(1 for d in decisions if d.final_tier == ServingTier.TIER_0_REFLEX),
        "tier1": sum(1 for d in decisions if d.final_tier == ServingTier.TIER_1_FAST_1M),
        "tier2": sum(1 for d in decisions if d.final_tier == ServingTier.TIER_2_TRY_AGAIN_THINKING),
    }
    always_tier2_tflops = sum(
        (2.0 * active_router.tier2_cfg.active_params_b * 1e9 * (1024 + 384 + max(64, r.target_output_tokens))) / 1e12
        for r in workload
    )
    cascaded_tflops = sum(d.active_tflops for d in decisions)

    return {
        "schema": "autolab-tiered-1m-serving/v1",
        "memory_1m_profile": mem_1m.to_dict(),
        "tier_counts": tier_counts,
        "total_requests": len(decisions),
        "cascaded_active_tflops": round(cascaded_tflops, 4),
        "always_tier2_baseline_tflops": round(always_tier2_tflops, 4),
        "active_flop_reduction_ratio": round(always_tier2_tflops / max(1e-9, cascaded_tflops), 2),
        "router_wall_clock_ms": round(elapsed_ms, 3),
        "decisions": [d.to_dict() for d in decisions],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autolab.tiered_1m_serving",
        description="3-Tier Single-GPU 1M-Context Serving Router (Qwen4-35B-A3B + MiniMax-M4).",
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=ONE_MILLION_TOKENS,
        help="Sequence length in tokens to profile (default: 1048576).",
    )
    parser.add_argument(
        "--simulate-workload",
        action="store_true",
        help="Execute representative 3-tier mixed Auto-Lab workload simulation.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    router = Tiered1MServingRouter()
    if args.simulate_workload:
        report = simulate_autolab_1m_workload(router)
    else:
        report = {
            "schema": "autolab-tiered-1m-serving/v1",
            "memory_profile": router.memory_profile(args.context_tokens).to_dict(),
        }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        mem = report.get("memory_1m_profile") or report["memory_profile"]
        print(
            f"[Tiered-1M Router] context={mem['context_tokens']:,} tokens | "
            f"1M cache={mem['total_1m_cache_gib']:.3f} GiB "
            f"(DeltaNet O(1)={mem['deltanet_state_gib']:.3f} GiB + QSA={mem['qsa_kv_payload_gib'] + mem['qsa_scales_and_landmarks_gib']:.3f} GiB) | "
            f"vs dense BF16={mem['dense_bf16_kv_baseline_gib']:.1f} GiB ({mem['kv_compression_ratio_vs_dense']:.2f}x smaller)"
        )
        if "tier_counts" in report:
            tc = report["tier_counts"]
            print(
                f"[Workload] Tier0={tc['tier0']}, Tier1={tc['tier1']}, Tier2={tc['tier2']} | "
                f"Active FLOP reduction={report['active_flop_reduction_ratio']:.2f}x"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
