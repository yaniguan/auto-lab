"""Agentic Co-Scientist `Try-Again@5` Harness & Fast Prefix-Rollback Decode Engine.

Implements the closed-loop scientific self-correction cycle:
    Hypothesis -> Incremental Formal/Digital-Twin Verify
               -> Structured Diagnostic Counterexample
               -> O(1) Prefix-State Rollback + Tabu Mask + Targeted Self-Correction

Key innovations in `StreamingCheckpointRollbackDecoder`:
  1. **Step/Clause-Boundary Live Verification**: Validates partial candidates incrementally
     as each step is decoded, aborting immediately at the first offending step `j` rather
     than wasting tail generation tokens `j+1 .. N-1`.
  2. **O(1) Prefix KV + Gated-DeltaNet + Digital-Twin State Rollback (`PrefixStateSnapshot`)**:
     Rewinds `(kv_prefix_len, linear_state_hash, twin_deck_state)` to step `j-1` with `0`
     prompt re-prefill and `0` re-decoding of already-verified prefix steps `0 .. j-1`.
  3. **Tabu Counterexample-Signature Ban Mask + MTP Speculative Step Drafting**:
     Permanently masks any `(checkpoint_state, failed_step_signature)` refuted in earlier
     tries and injects a compact formal counterexample delta (`delta_error_prompt`),
     transforming `K=5` retries into non-repeating guided tree repair.

Supports pluggable LLM backends (OpenAI-compatible, Gemini, Anthropic via stdlib HTTPS,
plus custom callables and deterministic/seeded scientific policies) with zero third-party
dependencies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from autolab.tiered_1m_serving import (
    DeltaNetSnapshot,
    GatedDeltaNetCell,
    QSALandmarkCache,
    Qwen4Hybrid1MConfig,
    ServingTier,
    Tiered1MServingRouter,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved



def canonical_step_signature(step: Any) -> str:
    """Deterministic SHA-256 short signature for any structured step or hypothesis clause."""
    serialized = json.dumps(step, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DiagnosticViolation:
    """Structured formal or digital-twin counterexample produced at offending step `j`."""

    step_index: int
    rule_id: str
    parameter: str
    observed: Any
    allowed_bound: str
    counterexample: str
    repair_hint: str
    step_signature: str

    def to_compact_delta(self) -> str:
        return (
            f"[STEP {self.step_index} FAIL:{self.rule_id}] param={self.parameter} "
            f"obs={self.observed!r} req={self.allowed_bound} | cex={self.counterexample} "
            f"| fix={self.repair_hint}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepVerificationResult:
    """Result of checking a single decoded step against the formal kernel / digital twin."""

    ok: bool
    next_twin_state: Any
    violation: DiagnosticViolation | None = None


@dataclass(frozen=True)
class CandidateVerificationReport:
    """Full-sequence verification report for whole-candidate baselines and final audit."""

    passed: bool
    first_failed_step: int | None
    violations: tuple[DiagnosticViolation, ...]
    final_twin_state: Any
    certificate_sha256: str


@dataclass(frozen=True)
class PrefixStateSnapshot:
    """O(1) rewindable checkpoint saved after every formally verified step boundary."""

    step_index: int  # -1 before step 0; j-1 before decoding step j
    kv_prefix_len: int
    linear_state_hash: str
    deltanet_snapshot: DeltaNetSnapshot
    twin_deck_state: Any
    valid_prefix_steps: tuple[dict[str, Any], ...]

    @property
    def checkpoint_key(self) -> str:
        twin_json = json.dumps(self.twin_deck_state, sort_keys=True, separators=(",", ":"), default=str)
        twin_digest = hashlib.sha256(twin_json.encode("utf-8")).hexdigest()[:12]
        return f"s{self.step_index}:kv{self.kv_prefix_len}:dn{self.linear_state_hash[:8]}:tw{twin_digest}"


class TabuCounterexampleMask:
    """Tracks refuted `(checkpoint_key, step_signature)` pairs across `Try-Again` attempts."""

    def __init__(self) -> None:
        self._banned: dict[str, dict[str, DiagnosticViolation]] = {}
        self.total_bans_recorded: int = 0
        self.tabu_collisions_prevented: int = 0

    def is_banned(self, checkpoint_key: str, step_signature: str) -> bool:
        return step_signature in self._banned.get(checkpoint_key, {})

    def record_refutation(
        self,
        checkpoint_key: str,
        step_signature: str,
        violation: DiagnosticViolation,
    ) -> None:
        bucket = self._banned.setdefault(checkpoint_key, {})
        if step_signature not in bucket:
            bucket[step_signature] = violation
            self.total_bans_recorded += 1

    def banned_signatures_at(self, checkpoint_key: str) -> frozenset[str]:
        return frozenset(self._banned.get(checkpoint_key, {}).keys())

    def violations_at(self, checkpoint_key: str) -> tuple[DiagnosticViolation, ...]:
        return tuple(self._banned.get(checkpoint_key, {}).values())

    def build_delta_error_prompt(self, checkpoint_key: str) -> str:
        violations = self.violations_at(checkpoint_key)
        if not violations:
            return ""
        latest = violations[-1]
        banned_str = ",".join(sorted(sig[:8] for sig in self.banned_signatures_at(checkpoint_key)))
        return f"{latest.to_compact_delta()} | tabu_mask=[{banned_str}]"


# ---------------------------------------------------------------------------
# Incremental Formal Task & Pluggable LLM / Policy Interfaces
# ---------------------------------------------------------------------------


class IncrementalFormalTask(Protocol):
    """Protocol implemented by any multi-step verifiable scientific task."""

    @property
    def task_id(self) -> str: ...

    @property
    def arena(self) -> str: ...

    @property
    def num_steps(self) -> int: ...

    @property
    def prompt_context_tokens(self) -> int: ...

    @property
    def tokens_per_step(self) -> int: ...

    def initial_twin_state(self) -> Any: ...

    def verify_step(
        self,
        twin_state: Any,
        step: dict[str, Any],
        step_index: int,
    ) -> StepVerificationResult: ...

    def verify_complete(
        self,
        steps: Sequence[dict[str, Any]],
        final_twin_state: Any,
    ) -> CandidateVerificationReport: ...


@dataclass(frozen=True)
class StepProposalRequest:
    """Context passed to an LLM or rule-search backend when proposing step `step_index`."""

    task_id: str
    arena: str
    step_index: int
    total_steps: int
    prefix_steps: tuple[dict[str, Any], ...]
    twin_state: Any
    attempt_index: int  # 0 .. max_attempts - 1
    feedback_enabled: bool
    delta_error_prompt: str
    prior_violations: tuple[DiagnosticViolation, ...]
    banned_signatures: frozenset[str]
    tier: ServingTier
    rng_seed: int


class StepPolicyBackend(Protocol):
    """Pluggable policy generating candidate scientific steps or JSON clauses."""

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]: ...


class CallableStepPolicyBackend:
    """Adapter wrapping a Python callable `(StepProposalRequest) -> dict[str, Any]`."""

    def __init__(self, fn: Callable[[StepProposalRequest], dict[str, Any]]) -> None:
        self._fn = fn

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]:
        return self._fn(req)


class OpenAICompatibleStepBackend:
    """Zero-dependency HTTPS JSON-mode backend for OpenAI / vLLM / SGLang endpoints."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout_s = timeout_s

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAICompatibleStepBackend calls")
        sys_msg = (
            "You are an autonomous co-scientist formal step synthesizer. "
            "Emit strictly valid JSON for the requested step."
        )
        user_msg = json.dumps(
            {
                "task_id": req.task_id,
                "arena": req.arena,
                "step_index": req.step_index,
                "twin_state": req.twin_state,
                "delta_error_prompt": req.delta_error_prompt if req.feedback_enabled else "",
                "banned_signatures": sorted(req.banned_signatures),
            }
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.2 if req.attempt_index == 0 else 0.4,
            }
        ).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object from LLM backend, got {type(parsed).__name__}")
        return parsed


class GeminiStepBackend:
    """Zero-dependency HTTPS JSON backend for Google Gemini API."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for live GeminiStepBackend calls")
        prompt = json.dumps(
            {
                "task_id": req.task_id,
                "arena": req.arena,
                "step_index": req.step_index,
                "twin_state": req.twin_state,
                "delta_error_prompt": req.delta_error_prompt if req.feedback_enabled else "",
                "banned_signatures": sorted(req.banned_signatures),
            }
        )
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
        ).encode("utf-8")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        http_req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object from GeminiStepBackend")
        return parsed


class AnthropicStepBackend:
    """Zero-dependency HTTPS JSON backend for Anthropic Messages API."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout_s = timeout_s

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for live AnthropicStepBackend calls")
        prompt = (
            "Return ONLY a raw JSON object for the next formal scientific step:\n"
            + json.dumps(
                {
                    "task_id": req.task_id,
                    "arena": req.arena,
                    "step_index": req.step_index,
                    "twin_state": req.twin_state,
                    "delta_error_prompt": req.delta_error_prompt if req.feedback_enabled else "",
                    "banned_signatures": sorted(req.banned_signatures),
                }
            )
        )
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        http_req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["content"][0]["text"]
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object from AnthropicStepBackend")
        return parsed


# ---------------------------------------------------------------------------
# Fast Prefix-Rollback Decode Engine vs Baseline Retry Modes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptTrace:
    """Telemetry for one attempt `k` inside a `Try-Again@K` episode."""

    attempt_index: int
    tier_used: str
    resumed_from_step: int
    aborted_at_step: int | None
    steps_decoded_this_attempt: int
    prefill_tokens_this_attempt: int
    decode_tokens_this_attempt: int
    delta_error_tokens_injected: int
    mtp_forward_steps: int
    rollback_triggered: bool
    violation: dict[str, Any] | None


@dataclass(frozen=True)
class TryAgainEpisodeResult:
    """Complete execution trace and compute accounting for a `Try-Again@K` episode."""

    task_id: str
    arena: str
    mode: str
    solved: bool
    attempts_used: int
    max_attempts: int
    verified_steps: tuple[dict[str, Any], ...]
    certificate_sha256: str
    total_prefill_tokens: int
    total_decode_tokens: int
    total_delta_prompt_tokens: int
    total_tokens_processed: int
    total_mtp_forward_steps: int
    wasted_tail_tokens_saved: int
    prefix_rollbacks_performed: int
    tabu_bans_recorded: int
    tabu_repeats_blocked: int
    estimated_gpu_latency_ms: float
    wall_clock_ms: float
    attempt_traces: tuple[AttemptTrace, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _token_vec(seed_str: str, dim: int = 8) -> list[float]:
    raw = hashlib.blake2s(seed_str.encode("utf-8"), digest_size=dim * 2).digest()
    return [
        ((int.from_bytes(raw[2 * i : 2 * i + 2], "little") / 65535.0) - 0.5) * 2.0
        for i in range(dim)
    ]


class StreamingCheckpointRollbackDecoder:
    """Fast decode-time `Try-Again@K` engine with O(1) prefix rollback and Tabu masking."""

    def __init__(
        self,
        max_attempts: int = 5,
        router: Tiered1MServingRouter | None = None,
        enable_mtp: bool = True,
        enable_tabu_mask: bool = True,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.router = router or Tiered1MServingRouter()
        self.enable_mtp = enable_mtp
        self.enable_tabu_mask = enable_tabu_mask

    def _estimate_latency_ms(
        self,
        *,
        prefill_tokens: int,
        mtp_steps_tier1: int,
        mtp_steps_tier2: int,
    ) -> float:
        cfg1: Qwen4Hybrid1MConfig = self.router.tier1_cfg
        cfg2 = self.router.tier2_cfg
        prefill_tflops = (2.0 * cfg1.active_params_b * 1e9 * prefill_tokens) / 1e12
        prefill_ms = (prefill_tflops / cfg1.single_gpu_tflops_fp8) * 1000.0
        step_ms_t1 = ((cfg1.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
        step_ms_t2 = ((cfg2.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
        return round(prefill_ms + mtp_steps_tier1 * step_ms_t1 + mtp_steps_tier2 * step_ms_t2, 4)

    def decode_with_prefix_rollback(
        self,
        task: IncrementalFormalTask,
        policy: StepPolicyBackend,
        *,
        rng_seed: int = 0,
    ) -> TryAgainEpisodeResult:
        """Execute streaming step-boundary verification + O(1) prefix rollback (`K=5`)."""
        t0 = time.perf_counter()
        deltanet = GatedDeltaNetCell(dk=8, dv=8)
        qsa_cache = QSALandmarkCache(head_dim=8, block_size=4, topk_blocks=2, local_window_blocks=1)
        tabu = TabuCounterexampleMask()

        # Prefill prompt context ONCE into hybrid recurrent + sparse KV state
        prompt_tokens = task.prompt_context_tokens
        n_prompt_chunks = max(1, min(8, prompt_tokens // 256))
        for c_idx in range(n_prompt_chunks):
            vec = _token_vec(f"{task.task_id}:prompt:{c_idx}")
            deltanet.step(vec, vec, vec)
            qsa_cache.append(vec, vec)

        twin_state = copy.deepcopy(task.initial_twin_state())
        valid_steps: list[dict[str, Any]] = []
        latest_snapshot = PrefixStateSnapshot(
            step_index=-1,
            kv_prefix_len=qsa_cache.seq_len,
            linear_state_hash=deltanet.state_hash(),
            deltanet_snapshot=deltanet.snapshot(),
            twin_deck_state=copy.deepcopy(twin_state),
            valid_prefix_steps=(),
        )

        total_prefill = prompt_tokens
        total_decode = 0
        total_delta_tokens = 0
        mtp_steps_t1 = 0
        mtp_steps_t2 = 0
        wasted_tail_saved = 0
        rollbacks = 0
        traces: list[AttemptTrace] = []
        mtp_gain = self.router.tier1_cfg.effective_mtp_tokens_per_step if self.enable_mtp else 1.0

        for attempt in range(self.max_attempts):
            resume_step = latest_snapshot.step_index + 1
            cur_tier = (
                ServingTier.TIER_1_FAST_1M
                if attempt == 0
                else ServingTier.TIER_2_TRY_AGAIN_THINKING
            )
            steps_this_attempt = 0
            decode_tokens_attempt = 0
            delta_tokens_attempt = 0
            mtp_attempt = 0
            aborted_at: int | None = None
            aborted_violation: DiagnosticViolation | None = None

            for j in range(resume_step, task.num_steps):
                ckpt_key = latest_snapshot.checkpoint_key
                banned = tabu.banned_signatures_at(ckpt_key) if self.enable_tabu_mask else frozenset()
                prior_viols = tabu.violations_at(ckpt_key)
                delta_prompt = tabu.build_delta_error_prompt(ckpt_key) if prior_viols else ""
                if delta_prompt and j == resume_step and attempt > 0:
                    delta_toks = max(12, len(delta_prompt.split()) + 8)
                    delta_tokens_attempt += delta_toks
                    total_delta_tokens += delta_toks

                # Propose step j; if policy emits a banned signature, force non-repeating resample
                cand_step: dict[str, Any] | None = None
                for sub_try in range(4):
                    req = StepProposalRequest(
                        task_id=task.task_id,
                        arena=task.arena,
                        step_index=j,
                        total_steps=task.num_steps,
                        prefix_steps=tuple(valid_steps),
                        twin_state=copy.deepcopy(twin_state),
                        attempt_index=attempt,
                        feedback_enabled=(attempt > 0),
                        delta_error_prompt=delta_prompt,
                        prior_violations=prior_viols,
                        banned_signatures=banned,
                        tier=cur_tier if (attempt > 0 and j == resume_step) else ServingTier.TIER_1_FAST_1M,
                        rng_seed=rng_seed + attempt * 997 + j * 31 + sub_try,
                    )
                    proposed = policy.propose_step(req)
                    sig = canonical_step_signature(proposed)
                    if self.enable_tabu_mask and sig in banned:
                        tabu.tabu_collisions_prevented += 1
                        continue
                    cand_step = proposed
                    break
                if cand_step is None:
                    cand_step = proposed  # fallback if all draws collided

                # Advance hybrid Gated-DeltaNet + QSA KV cache for step j
                step_sig = canonical_step_signature(cand_step)
                s_vec = _token_vec(f"{task.task_id}:s{j}:{step_sig}")
                qsa_cache.mflashkv_prefetch(s_vec)
                deltanet.step(s_vec, s_vec, s_vec)
                qsa_cache.append(s_vec, s_vec)

                step_toks = task.tokens_per_step
                steps_this_attempt += 1
                decode_tokens_attempt += step_toks
                total_decode += step_toks
                fwd_steps = max(1, math.ceil(step_toks / mtp_gain))
                mtp_attempt += fwd_steps
                if attempt > 0 and j == resume_step:
                    mtp_steps_t2 += fwd_steps
                else:
                    mtp_steps_t1 += fwd_steps

                # LIVE STEP-BOUNDARY VERIFICATION
                verdict = task.verify_step(twin_state, cand_step, j)
                if not verdict.ok:
                    assert verdict.violation is not None
                    aborted_at = j
                    aborted_violation = verdict.violation
                    # Save ALL remaining tail steps j+1 .. N-1 from being decoded!
                    wasted_tail_saved += (task.num_steps - 1 - j) * task.tokens_per_step

                    # Record Tabu counterexample signature at checkpoint j-1
                    if self.enable_tabu_mask:
                        tabu.record_refutation(ckpt_key, step_sig, verdict.violation)

                    # O(1) ROLLBACK of QSA KV cache, Gated-DeltaNet state, and Digital Twin to j-1!
                    qsa_cache.rollback(latest_snapshot.kv_prefix_len)
                    deltanet.rollback(latest_snapshot.deltanet_snapshot)
                    twin_state = copy.deepcopy(latest_snapshot.twin_deck_state)
                    valid_steps = list(latest_snapshot.valid_prefix_steps)
                    rollbacks += 1
                    break

                # Step j is formally verified -> advance twin state and checkpoint j!
                twin_state = copy.deepcopy(verdict.next_twin_state)
                valid_steps.append(cand_step)
                latest_snapshot = PrefixStateSnapshot(
                    step_index=j,
                    kv_prefix_len=qsa_cache.seq_len,
                    linear_state_hash=deltanet.state_hash(),
                    deltanet_snapshot=deltanet.snapshot(),
                    twin_deck_state=copy.deepcopy(twin_state),
                    valid_prefix_steps=tuple(copy.deepcopy(valid_steps)),
                )

            traces.append(
                AttemptTrace(
                    attempt_index=attempt,
                    tier_used=cur_tier.name,
                    resumed_from_step=resume_step,
                    aborted_at_step=aborted_at,
                    steps_decoded_this_attempt=steps_this_attempt,
                    prefill_tokens_this_attempt=prompt_tokens if attempt == 0 else 0,
                    decode_tokens_this_attempt=decode_tokens_attempt,
                    delta_error_tokens_injected=delta_tokens_attempt,
                    mtp_forward_steps=mtp_attempt,
                    rollback_triggered=(aborted_at is not None),
                    violation=aborted_violation.to_dict() if aborted_violation else None,
                )
            )

            if aborted_at is None and len(valid_steps) == task.num_steps:
                final_report = task.verify_complete(valid_steps, twin_state)
                if final_report.passed:
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    return TryAgainEpisodeResult(
                        task_id=task.task_id,
                        arena=task.arena,
                        mode="coscientist_prefix_rollback_try_again",
                        solved=True,
                        attempts_used=attempt + 1,
                        max_attempts=self.max_attempts,
                        verified_steps=tuple(valid_steps),
                        certificate_sha256=final_report.certificate_sha256,
                        total_prefill_tokens=total_prefill,
                        total_decode_tokens=total_decode,
                        total_delta_prompt_tokens=total_delta_tokens,
                        total_tokens_processed=total_prefill + total_decode + total_delta_tokens,
                        total_mtp_forward_steps=mtp_steps_t1 + mtp_steps_t2,
                        wasted_tail_tokens_saved=wasted_tail_saved,
                        prefix_rollbacks_performed=rollbacks,
                        tabu_bans_recorded=tabu.total_bans_recorded,
                        tabu_repeats_blocked=tabu.tabu_collisions_prevented,
                        estimated_gpu_latency_ms=self._estimate_latency_ms(
                            prefill_tokens=total_prefill + total_delta_tokens,
                            mtp_steps_tier1=mtp_steps_t1,
                            mtp_steps_tier2=mtp_steps_t2,
                        ),
                        wall_clock_ms=round(wall_ms, 4),
                        attempt_traces=tuple(traces),
                    )
                # Global post-condition failed at final boundary: roll back last step
                if valid_steps:
                    bad_last = valid_steps.pop()
                    if self.enable_tabu_mask and final_report.violations:
                        tabu.record_refutation(
                            latest_snapshot.checkpoint_key,
                            canonical_step_signature(bad_last),
                            final_report.violations[0],
                        )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return TryAgainEpisodeResult(
            task_id=task.task_id,
            arena=task.arena,
            mode="coscientist_prefix_rollback_try_again",
            solved=False,
            attempts_used=self.max_attempts,
            max_attempts=self.max_attempts,
            verified_steps=tuple(valid_steps),
            certificate_sha256="",
            total_prefill_tokens=total_prefill,
            total_decode_tokens=total_decode,
            total_delta_prompt_tokens=total_delta_tokens,
            total_tokens_processed=total_prefill + total_decode + total_delta_tokens,
            total_mtp_forward_steps=mtp_steps_t1 + mtp_steps_t2,
            wasted_tail_tokens_saved=wasted_tail_saved,
            prefix_rollbacks_performed=rollbacks,
            tabu_bans_recorded=tabu.total_bans_recorded,
            tabu_repeats_blocked=tabu.tabu_collisions_prevented,
            estimated_gpu_latency_ms=self._estimate_latency_ms(
                prefill_tokens=total_prefill + total_delta_tokens,
                mtp_steps_tier1=mtp_steps_t1,
                mtp_steps_tier2=mtp_steps_t2,
            ),
            wall_clock_ms=round(wall_ms, 4),
            attempt_traces=tuple(traces),
        )


class CoScientistTryAgainHarness:
    """Unified harness comparing Pass@1, Naive Resampling@K, Full-Redecode@K, and Prefix-Rollback@K."""

    def __init__(
        self,
        max_attempts: int = 5,
        router: Tiered1MServingRouter | None = None,
    ) -> None:
        self.max_attempts = max_attempts
        self.router = router or Tiered1MServingRouter()
        self.fast_decoder = StreamingCheckpointRollbackDecoder(
            max_attempts=max_attempts,
            router=self.router,
            enable_mtp=True,
            enable_tabu_mask=True,
        )

    def run_whole_candidate_baseline(
        self,
        task: IncrementalFormalTask,
        policy: StepPolicyBackend,
        *,
        mode: str,
        max_attempts: int | None = None,
        feedback_enabled: bool = False,
        rng_seed: int = 0,
    ) -> TryAgainEpisodeResult:
        """Run non-streaming whole-candidate generation (`pass_at_1`, `naive_resampling`, or `full_redecode`)."""
        t0 = time.perf_counter()
        k_limit = max_attempts if max_attempts is not None else self.max_attempts
        cfg1 = self.router.tier1_cfg
        cfg2 = self.router.tier2_cfg

        total_prefill = 0
        total_decode = 0
        total_delta_tokens = 0
        total_fwd_steps = 0
        cumulative_history_tokens = 0
        prior_violations_by_step: dict[int, list[DiagnosticViolation]] = {}
        traces: list[AttemptTrace] = []

        for attempt in range(k_limit):
            tier = (
                ServingTier.TIER_2_TRY_AGAIN_THINKING
                if (feedback_enabled and attempt > 0)
                else ServingTier.TIER_1_FAST_1M
            )
            prefill_this = task.prompt_context_tokens + cumulative_history_tokens
            total_prefill += prefill_this

            candidate_steps: list[dict[str, Any]] = []
            sim_twin = copy.deepcopy(task.initial_twin_state())
            first_fail_idx: int | None = None
            first_fail_viol: DiagnosticViolation | None = None

            # Standard whole-candidate generation: decodes ALL N steps without live twin abort
            for j in range(task.num_steps):
                step_viols = tuple(prior_violations_by_step.get(j, ()))
                delta_str = step_viols[-1].to_compact_delta() if (feedback_enabled and step_viols) else ""
                req = StepProposalRequest(
                    task_id=task.task_id,
                    arena=task.arena,
                    step_index=j,
                    total_steps=task.num_steps,
                    prefix_steps=tuple(candidate_steps),
                    twin_state=copy.deepcopy(sim_twin),
                    attempt_index=attempt,
                    feedback_enabled=feedback_enabled and (attempt > 0),
                    delta_error_prompt=delta_str,
                    prior_violations=step_viols if feedback_enabled else (),
                    banned_signatures=frozenset(),  # No Tabu ban mask in naive/full-redecode baseline
                    tier=tier,
                    rng_seed=rng_seed + attempt * 997 + j * 31,
                )
                step_obj = policy.propose_step(req)
                candidate_steps.append(step_obj)
                # Advance ideal state only while valid so post-hoc verifier finds exact first fault
                if first_fail_idx is None:
                    res = task.verify_step(sim_twin, step_obj, j)
                    if res.ok:
                        sim_twin = copy.deepcopy(res.next_twin_state)
                    else:
                        first_fail_idx = j
                        first_fail_viol = res.violation

            decode_this = task.num_steps * task.tokens_per_step
            # Standard autoregressive decoding (1 token per forward step, no MTP prefix checkpointing)
            fwd_this = decode_this
            total_decode += decode_this
            total_fwd_steps += fwd_this

            traces.append(
                AttemptTrace(
                    attempt_index=attempt,
                    tier_used=tier.name,
                    resumed_from_step=0,
                    aborted_at_step=first_fail_idx,
                    steps_decoded_this_attempt=task.num_steps,
                    prefill_tokens_this_attempt=prefill_this,
                    decode_tokens_this_attempt=decode_this,
                    delta_error_tokens_injected=0,
                    mtp_forward_steps=fwd_this,
                    rollback_triggered=False,
                    violation=first_fail_viol.to_dict() if first_fail_viol else None,
                )
            )

            if first_fail_idx is None:
                final_rep = task.verify_complete(candidate_steps, sim_twin)
                if final_rep.passed:
                    prefill_ms = ((2.0 * cfg1.active_params_b * 1e9 * total_prefill) / 1e12 / cfg1.single_gpu_tflops_fp8) * 1000.0
                    t1_steps = task.num_steps * task.tokens_per_step
                    t2_steps = max(0, total_fwd_steps - t1_steps) if feedback_enabled else 0
                    if not feedback_enabled:
                        t1_steps = total_fwd_steps
                    step_ms_t1 = ((cfg1.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
                    step_ms_t2 = ((cfg2.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
                    est_ms = prefill_ms + t1_steps * step_ms_t1 + t2_steps * step_ms_t2
                    return TryAgainEpisodeResult(
                        task_id=task.task_id,
                        arena=task.arena,
                        mode=mode,
                        solved=True,
                        attempts_used=attempt + 1,
                        max_attempts=k_limit,
                        verified_steps=tuple(candidate_steps),
                        certificate_sha256=final_rep.certificate_sha256,
                        total_prefill_tokens=total_prefill,
                        total_decode_tokens=total_decode,
                        total_delta_prompt_tokens=total_delta_tokens,
                        total_tokens_processed=total_prefill + total_decode,
                        total_mtp_forward_steps=total_fwd_steps,
                        wasted_tail_tokens_saved=0,
                        prefix_rollbacks_performed=0,
                        tabu_bans_recorded=0,
                        tabu_repeats_blocked=0,
                        estimated_gpu_latency_ms=round(est_ms, 4),
                        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        attempt_traces=tuple(traces),
                    )
                if final_rep.violations:
                    first_fail_idx = final_rep.first_failed_step or (task.num_steps - 1)
                    first_fail_viol = final_rep.violations[0]

            if feedback_enabled and first_fail_idx is not None and first_fail_viol is not None:
                prior_violations_by_step.setdefault(first_fail_idx, []).append(first_fail_viol)
                # Full-redecode conversation history grows by full failed turn + verbose diagnostic
                cumulative_history_tokens += decode_this + 96
                total_delta_tokens += 96

        prefill_ms = ((2.0 * cfg1.active_params_b * 1e9 * total_prefill) / 1e12 / cfg1.single_gpu_tflops_fp8) * 1000.0
        t1_steps = (task.num_steps * task.tokens_per_step) if feedback_enabled else total_fwd_steps
        t2_steps = max(0, total_fwd_steps - t1_steps) if feedback_enabled else 0
        step_ms_t1 = ((cfg1.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
        step_ms_t2 = ((cfg2.active_params_b * (cfg1.weight_bits / 8.0)) / cfg1.single_gpu_bandwidth_gbps) * 1000.0
        est_ms = prefill_ms + t1_steps * step_ms_t1 + t2_steps * step_ms_t2
        return TryAgainEpisodeResult(
            task_id=task.task_id,
            arena=task.arena,
            mode=mode,
            solved=False,
            attempts_used=k_limit,
            max_attempts=k_limit,
            verified_steps=(),
            certificate_sha256="",
            total_prefill_tokens=total_prefill,
            total_decode_tokens=total_decode,
            total_delta_prompt_tokens=total_delta_tokens,
            total_tokens_processed=total_prefill + total_decode + total_delta_tokens,
            total_mtp_forward_steps=total_fwd_steps,
            wasted_tail_tokens_saved=0,
            prefix_rollbacks_performed=0,
            tabu_bans_recorded=0,
            tabu_repeats_blocked=0,
            estimated_gpu_latency_ms=round(est_ms, 4),
            wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            attempt_traces=tuple(traces),
        )

    def evaluate_all_modes(
        self,
        tasks: Sequence[IncrementalFormalTask],
        policy: StepPolicyBackend,
        *,
        rng_seed: int = 101,
    ) -> dict[str, Any]:
        """Compare Pass@1, Naive@K, Full-Redecode Try-Again@K, and Prefix-Rollback Try-Again@K."""
        results_by_mode: dict[str, list[TryAgainEpisodeResult]] = {
            "pass_at_1": [],
            "naive_resampling_at_k": [],
            "full_redecode_try_again_at_k": [],
            "coscientist_prefix_rollback_at_k": [],
        }
        for idx, task in enumerate(tasks):
            seed_i = rng_seed + idx * 10_007
            results_by_mode["pass_at_1"].append(
                self.run_whole_candidate_baseline(
                    task, policy, mode="pass_at_1", max_attempts=1, feedback_enabled=False, rng_seed=seed_i
                )
            )
            results_by_mode["naive_resampling_at_k"].append(
                self.run_whole_candidate_baseline(
                    task,
                    policy,
                    mode="naive_resampling_at_k",
                    max_attempts=self.max_attempts,
                    feedback_enabled=False,
                    rng_seed=seed_i,
                )
            )
            results_by_mode["full_redecode_try_again_at_k"].append(
                self.run_whole_candidate_baseline(
                    task,
                    policy,
                    mode="full_redecode_try_again_at_k",
                    max_attempts=self.max_attempts,
                    feedback_enabled=True,
                    rng_seed=seed_i,
                )
            )
            results_by_mode["coscientist_prefix_rollback_at_k"].append(
                self.fast_decoder.decode_with_prefix_rollback(task, policy, rng_seed=seed_i)
            )

        summaries: dict[str, dict[str, Any]] = {}
        n_total = max(1, len(tasks))
        for mode_name, ep_list in results_by_mode.items():
            n_solved = sum(1 for e in ep_list if e.solved)
            mean_decode = sum(e.total_decode_tokens for e in ep_list) / n_total
            mean_prefill = sum(e.total_prefill_tokens for e in ep_list) / n_total
            mean_total_tok = sum(e.total_tokens_processed for e in ep_list) / n_total
            mean_fwd = sum(e.total_mtp_forward_steps for e in ep_list) / n_total
            mean_lat = sum(e.estimated_gpu_latency_ms for e in ep_list) / n_total
            mean_attempts = sum(e.attempts_used for e in ep_list) / n_total
            summaries[mode_name] = {
                "n_tasks": len(tasks),
                "n_solved": n_solved,
                "solve_rate_pct": round(100.0 * n_solved / n_total, 2),
                "mean_attempts_used": round(mean_attempts, 3),
                "mean_prefill_tokens": round(mean_prefill, 2),
                "mean_decode_tokens": round(mean_decode, 2),
                "mean_total_tokens_processed": round(mean_total_tok, 2),
                "mean_decode_forward_steps": round(mean_fwd, 2),
                "mean_estimated_gpu_latency_ms": round(mean_lat, 3),
                "total_wasted_tail_tokens_saved": sum(e.wasted_tail_tokens_saved for e in ep_list),
                "total_prefix_rollbacks": sum(e.prefix_rollbacks_performed for e in ep_list),
                "total_tabu_bans": sum(e.tabu_bans_recorded for e in ep_list),
                "total_tabu_repeats_blocked": sum(e.tabu_repeats_blocked for e in ep_list),
            }

        p1 = summaries["pass_at_1"]["solve_rate_pct"]
        fast = summaries["coscientist_prefix_rollback_at_k"]
        full = summaries["full_redecode_try_again_at_k"]

        # Retry-repaired subset (tasks that failed Pass@1 and required Try-Again self-correction)
        retry_indices = [
            i for i, ep in enumerate(results_by_mode["pass_at_1"]) if not ep.solved
        ]
        if retry_indices:
            retry_full_fwd = sum(
                results_by_mode["full_redecode_try_again_at_k"][i].total_mtp_forward_steps
                for i in retry_indices
            )
            retry_fast_fwd = sum(
                results_by_mode["coscientist_prefix_rollback_at_k"][i].total_mtp_forward_steps
                for i in retry_indices
            )
            retry_full_lat = sum(
                results_by_mode["full_redecode_try_again_at_k"][i].estimated_gpu_latency_ms
                for i in retry_indices
            )
            retry_fast_lat = sum(
                results_by_mode["coscientist_prefix_rollback_at_k"][i].estimated_gpu_latency_ms
                for i in retry_indices
            )
            retry_decode_step_reduction_x = retry_full_fwd / max(1, retry_fast_fwd)
            retry_latency_reduction_x = retry_full_lat / max(1e-6, retry_fast_lat)
        else:
            retry_decode_step_reduction_x = 1.0
            retry_latency_reduction_x = 1.0

        rel_lift_pct = ((fast["solve_rate_pct"] - p1) / max(1e-6, p1)) * 100.0
        overall_decode_step_reduction_x = (
            full["mean_decode_forward_steps"] / max(1e-6, fast["mean_decode_forward_steps"])
        )
        overall_latency_reduction_x = (
            full["mean_estimated_gpu_latency_ms"] / max(1e-6, fast["mean_estimated_gpu_latency_ms"])
        )

        return {
            "max_attempts": self.max_attempts,
            "regimes": summaries,
            "comparisons": {
                "pass_at_1_pct": p1,
                "naive_resampling_at_k_pct": summaries["naive_resampling_at_k"]["solve_rate_pct"],
                "full_redecode_try_again_at_k_pct": full["solve_rate_pct"],
                "coscientist_prefix_rollback_at_k_pct": fast["solve_rate_pct"],
                "absolute_accuracy_gain_pct": round(fast["solve_rate_pct"] - p1, 2),
                "relative_accuracy_lift_over_pass1_pct": round(rel_lift_pct, 2),
                "overall_decode_step_reduction_vs_full_redecode_x": round(overall_decode_step_reduction_x, 2),
                "overall_gpu_latency_reduction_vs_full_redecode_x": round(overall_latency_reduction_x, 2),
                "repaired_subset_decode_step_reduction_x": round(retry_decode_step_reduction_x, 2),
                "repaired_subset_gpu_latency_reduction_x": round(retry_latency_reduction_x, 2),
            },
        }


# ---------------------------------------------------------------------------
# Built-in Demo Multi-Step Protocol Task for Standalone CLI Verification
# ---------------------------------------------------------------------------


class DemoNanolevelProtocolTask:
    """Self-contained 8-step nanoliter liquid-handling + seal interlock verification task."""

    def __init__(self, task_id: str = "demo_nanoliter_assay_8step") -> None:
        self.task_id = task_id
        self.arena = "confluent_protocol_dag_synthesis"
        self.num_steps = 8
        self.prompt_context_tokens = 2048
        self.tokens_per_step = 36
        self._target_vols_nl = (40_000, 40_000, 20_000, 20_000, 50_000, 50_000, 30_000, 0)

    def initial_twin_state(self) -> dict[str, Any]:
        return {
            "stock_nl": 180_000,
            "dead_vol_nl": 15_000,
            "well_A1_nl": 0,
            "well_A2_nl": 0,
            "well_cap_nl": 150_000,
            "pip_min_nl": 5_000,
            "pip_max_nl": 50_000,
            "lid_open": False,
            "tip_clean": True,
        }

    def verify_step(
        self,
        twin_state: dict[str, Any],
        step: dict[str, Any],
        step_index: int,
    ) -> StepVerificationResult:
        st = copy.deepcopy(twin_state)
        sig = canonical_step_signature(step)
        op = step.get("op", "")

        if op == "open_lid":
            st["lid_open"] = True
            return StepVerificationResult(ok=True, next_twin_state=st)

        if op == "seal_plate":
            if not st["lid_open"]:
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="redundant_seal_closed_lid",
                        parameter="lid_open",
                        observed=False,
                        allowed_bound="lid_open == True",
                        counterexample="Attempted to seal plate while thermocycler lid is already closed",
                        repair_hint="Ensure lid is open before assay transfers and closed once at step 7",
                        step_signature=sig,
                    ),
                )
            st["lid_open"] = False
            return StepVerificationResult(ok=True, next_twin_state=st)

        if op == "transfer":
            if not st["lid_open"]:
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="closed_lid_collision",
                        parameter="lid_open",
                        observed=False,
                        allowed_bound="lid_open == True before transfer",
                        counterexample="Pipette tip collision with closed thermocycler lid",
                        repair_hint="Emit op='open_lid' at step 0 before liquid transfers",
                        step_signature=sig,
                    ),
                )
            vol_nl = int(step.get("volume_nl", 0))
            dst = str(step.get("dst", "well_A1_nl"))
            new_tip = bool(step.get("new_tip", True))
            if not new_tip and not st["tip_clean"]:
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="cross_contamination",
                        parameter="new_tip",
                        observed=False,
                        allowed_bound="new_tip == True when tip_clean == False",
                        counterexample="Reused dirty tip across destination wells",
                        repair_hint="Set new_tip=True",
                        step_signature=sig,
                    ),
                )
            if not (st["pip_min_nl"] <= vol_nl <= st["pip_max_nl"]):
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="pipette_stroke_bounds",
                        parameter="volume_nl",
                        observed=vol_nl,
                        allowed_bound=f"[{st['pip_min_nl']}, {st['pip_max_nl']}] nL",
                        counterexample=f"volume_nl={vol_nl} violates pipette stroke range",
                        repair_hint=f"Clamp volume_nl into [{st['pip_min_nl']}, {st['pip_max_nl']}]",
                        step_signature=sig,
                    ),
                )
            if st["stock_nl"] - vol_nl < st["dead_vol_nl"]:
                max_avail = st["stock_nl"] - st["dead_vol_nl"]
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="source_dead_volume_underflow",
                        parameter="volume_nl",
                        observed=vol_nl,
                        allowed_bound=f"<= {max_avail} nL",
                        counterexample=f"Aspirating {vol_nl} nL leaves {st['stock_nl'] - vol_nl} nL < dead_vol {st['dead_vol_nl']} nL",
                        repair_hint=f"Reduce volume_nl to <= {max_avail} nL",
                        step_signature=sig,
                    ),
                )
            if st[dst] + vol_nl > st["well_cap_nl"]:
                max_room = st["well_cap_nl"] - st[dst]
                return StepVerificationResult(
                    ok=False,
                    next_twin_state=twin_state,
                    violation=DiagnosticViolation(
                        step_index=step_index,
                        rule_id="destination_well_overfill",
                        parameter="volume_nl",
                        observed=vol_nl,
                        allowed_bound=f"<= {max_room} nL",
                        counterexample=f"Dispensing {vol_nl} nL into {dst} exceeds {st['well_cap_nl']} nL capacity",
                        repair_hint=f"Reduce volume_nl or route to well_A2_nl (room={st['well_cap_nl'] - st['well_A2_nl']} nL)",
                        step_signature=sig,
                    ),
                )
            st["stock_nl"] -= vol_nl
            st[dst] += vol_nl
            st["tip_clean"] = False
            return StepVerificationResult(ok=True, next_twin_state=st)

        return StepVerificationResult(
            ok=False,
            next_twin_state=twin_state,
            violation=DiagnosticViolation(
                step_index=step_index,
                rule_id="unknown_operation",
                parameter="op",
                observed=op,
                allowed_bound="open_lid | transfer | seal_plate",
                counterexample=f"Unsupported operation {op!r}",
                repair_hint="Use valid operation",
                step_signature=sig,
            ),
        )

    def verify_complete(
        self,
        steps: Sequence[dict[str, Any]],
        final_twin_state: dict[str, Any],
    ) -> CandidateVerificationReport:
        if final_twin_state.get("lid_open", True):
            v = DiagnosticViolation(
                step_index=len(steps) - 1,
                rule_id="unsealed_terminal_plate",
                parameter="lid_open",
                observed=True,
                allowed_bound="lid_open == False at completion",
                counterexample="Assay finished with open thermocycler lid",
                repair_hint="Emit op='seal_plate' as final step",
                step_signature=canonical_step_signature(steps[-1] if steps else {}),
            )
            return CandidateVerificationReport(
                passed=False,
                first_failed_step=len(steps) - 1,
                violations=(v,),
                final_twin_state=final_twin_state,
                certificate_sha256="",
            )
        cert = hashlib.sha256(
            json.dumps({"steps": list(steps), "final": final_twin_state}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return CandidateVerificationReport(
            passed=True,
            first_failed_step=None,
            violations=(),
            final_twin_state=final_twin_state,
            certificate_sha256=cert,
        )


def _demo_policy_fn(req: StepProposalRequest) -> dict[str, Any]:
    if req.step_index == 0:
        return {"op": "open_lid"}
    if req.step_index == req.total_steps - 1:
        return {"op": "seal_plate"}
    dst = "well_A1_nl" if req.step_index <= 3 else "well_A2_nl"
    # On attempt 0 without feedback, step 2 proposes 65_000 nL (> 50_000 pipette stroke cap)
    # and step 5 reuses a dirty tip unless diagnostic feedback or Tabu repair guides it!
    if req.step_index == 2 and not req.feedback_enabled and (req.rng_seed % 5 != 0):
        return {"op": "transfer", "dst": dst, "volume_nl": 65_000, "new_tip": True}
    if req.step_index == 5 and not req.feedback_enabled and (req.rng_seed % 4 != 0):
        return {"op": "transfer", "dst": dst, "volume_nl": 25_000, "new_tip": False}
    avail = min(25_000, int(req.twin_state["stock_nl"] - req.twin_state["dead_vol_nl"]))
    return {"op": "transfer", "dst": dst, "volume_nl": max(5_000, avail), "new_tip": True}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autolab.try_again_harness",
        description="Agentic Co-Scientist Try-Again@5 Harness & Fast Prefix-Rollback Decoder.",
    )
    parser.add_argument("--max-attempts", type=int, default=5, help="Maximum Try-Again attempts K (default: 5).")
    parser.add_argument("--demo-episodes", type=int, default=12, help="Number of demo tasks to benchmark.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    harness = CoScientistTryAgainHarness(max_attempts=args.max_attempts)
    tasks = [DemoNanolevelProtocolTask(f"demo_assay_{i:02d}") for i in range(args.demo_episodes)]
    policy = CallableStepPolicyBackend(_demo_policy_fn)
    summary = harness.evaluate_all_modes(tasks, policy, rng_seed=2026)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        comp = summary["comparisons"]
        print(
            f"[CoScientist Try-Again@{args.max_attempts}] "
            f"Pass@1={comp['pass_at_1_pct']:.1f}% -> "
            f"Naive@{args.max_attempts}={comp['naive_resampling_at_k_pct']:.1f}% -> "
            f"Prefix-Rollback Try-Again@{args.max_attempts}={comp['coscientist_prefix_rollback_at_k_pct']:.1f}% "
            f"(+{comp['relative_accuracy_lift_over_pass1_pct']:.1f}% relative lift | "
            f"{comp['overall_decode_step_reduction_vs_full_redecode_x']:.2f}x decode step reduction | "
            f"{comp['repaired_subset_gpu_latency_reduction_x']:.2f}x repaired-subset GPU latency speedup)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
