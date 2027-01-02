"""Three-Tier Funnel Verifier (L1 Deterministic -> L2 Failure/VERDICT -> L3 World Model).

Architecture:
  - L1 (Deterministic, ms-level, Default-Deny):
      SQL read-only safety check (single-statement SELECT/WITH, blocking comments, mutating
      keywords, EXEC/CALL/MERGE, and side-effect functions like `load_extension`), Lean 4
      static hygiene pre-filter (blocking sorry/admit/native_decide/axiom/unsafe/sorryAx/
      admitGoal/#exit/opaque) plus fail-closed live Lean 4 kernel verification via
      `autolab.rehearsal.gate.lean_gate.verify_lean` (static-only checks never certify or
      authorize wetlab), ProtoIR v1 / fuzzy-lexicon/v1 vague fail-closed hole scan (with
      RT-PCR exclusion), liquid-handling protocol verification across ALL steps
      (`autolab.rehearsal.gate.protocol_gate.verify_protocol`), explicit default-deny
      tip/seal/transfer/volume-bounds state-machine legality check, and hard biophysical /
      container / volume / temperature / humidity / shear-rate invariants. Any L1 violation
      short-circuits immediately with `l2_invoked=False, l3_invoked=False`.
  - L2 (Historical Failure Memory + VERDICT Multi-Engine Consensus, s/min-level):
      (a) `HistoricalFailureGate` blocks recurring lab failures and dynamically compiles new
          post-execution records into gates -- strictly promoting only `CERTIFIED_NEGATIVE` and
          `EXECUTION_ARTIFACT` (`AttributionOutcome`), while quarantining
          `AMBIGUOUS_CHARACTERIZATION` so noisy characterization never poisons future gating.
      (b) `VerdictConsensusFilter` requires strictly unique `engine_id` values (preventing
          self-echo multi-vote bugs) and applies the >= 3/4 unlabeled consensus rule:
          >= 3 SAFE -> gold pass to L3; >= 3 RISKY -> gold block before L3;
          otherwise -> logged to `disagreement_pool` for active learning and conservatively held.
  - L3 (Physics / State-Evolution World Model Surrogate):
      Rolls out a dense T-step intermediate trajectory (volume, temperature, evaporation loss,
      dissolved O2, yield progress, instantaneous hazard) anchored by
      `autolab.virtual_world.full_corpus_outcome.evaluate_scientific_outcome`, computes
      epistemic uncertainty and Gaussian Information Gain (nats), and emits a structured
      authorization decision.

Note on scientific honesty:
  L3 outputs are explicitly tagged `oracle_kind="sim_oracle_l3_multiphysics_surrogate"` and
  must not be reported as wet-lab measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from autolab.decision.attrib.blame import AttributionOutcome
from autolab.protocol.lexicon_generated import (
    ALL_LEXICON_SPECS,
    CARGO_FRAGILITY_MAX_SHEAR_S_INV,
    LEXICON_ALIASES,
    LEXICON_VERSION,
    SOLVENT_BOILING_POINTS_DECI_C,
    VAGUE_FAIL_CLOSED_TERMS,
)
from autolab.rehearsal.gate.lean_gate import (
    FORBIDDEN_LEAN_IDENTIFIERS,
    _FORBIDDEN_DIRECTIVES,
    _STATIC_ONLY_EXTRA_IDENTIFIERS,
    strip_lean_comments,
    verify_lean,
)
from autolab.rehearsal.gate.protocol_gate import verify_protocol
from autolab.rehearsal.gate.verdict import VerifyVerdict
from autolab.virtual_world.full_corpus_outcome import (
    AIRTIGHT_VESSELS,
    THERMAL_FRAGILE_VESSELS,
    TOXIC_ORGANIC_SOLVENTS,
    evaluate_scientific_outcome,
)

FUNNEL_SCHEMA_VERSION = "three-tier-funnel-verifier/v1"
L3_ORACLE_KIND = "sim_oracle_l3_multiphysics_surrogate"
LEAN_STATIC_ONLY_REASON = "lean_static_only_not_kernel_verified"

# Physical hard envelopes for L1 default-deny
MIN_TEMP_C = -85.0
MAX_TEMP_C = 180.0  # covers sealed PTFE solvothermal/cross-coupling reactors (corpus max 150 C)
MIN_HUMIDITY_PCT = 0.0
MAX_HUMIDITY_PCT = 100.0
MIN_VOLUME_UL = 0.0
MAX_DEFAULT_VOLUME_UL = 2500.0
MIN_DURATION_S = 1.0
MAX_DURATION_S = 7.0 * 24.0 * 3600.0  # 7 days upper benchtop/bioreactor envelope
PS_DISSOLVE_VESSELS = frozenset({"tc_96_plate", "t75_flask", "ula_96_plate"})
PS_DISSOLVE_SOLVENTS = frozenset({"dioxane_14", "dmf", "ec_emc_3_7"})

# Solvent alias mapping into SOLVENT_BOILING_POINTS_DECI_C keys
_SOLVENT_BP_MAP: dict[str, str] = {
    "aqueous_buffer": "water",
    "aqueous_media": "water",
    "water": "water",
    "h2o": "water",
    "pbs": "pbs",
    "ethanol_80": "ethanol",
    "ethanol": "ethanol",
    "etoh": "ethanol",
    "methanol": "methanol",
    "meoh": "methanol",
    "isopropanol": "isopropanol",
    "ipa": "isopropanol",
    "dioxane_14": "dioxane",
    "dioxane": "dioxane",
    "dmf": "dmf",
    "dmso_neat": "dmso",
    "dmso": "dmso",
    "dcm": "dcm",
    "thf": "thf",
    "acetone": "acetone",
    "acetonitrile": "acetonitrile",
    "hexane": "hexane",
    "toluene": "toluene",
    "chloroform": "chloroform",
    "ethyl_acetate": "ethyl_acetate",
    # EC/EMC carbonate blend effective atmospheric boiling point (~107 C for EMC)
}
_EXTRA_BP_C: dict[str, float] = {
    "ec_emc_3_7": 107.0,
    "ec_pure": 248.0,
    "histidine_sucrose": 100.0,
}

# Precompiled SQL hygiene patterns
_SQL_FORBIDDEN_KW_RE = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|ATTACH|DETACH|REPLACE|VACUUM|PRAGMA|CREATE|TRUNCATE|GRANT|REVOKE|EXEC|EXECUTE|CALL|MERGE|COPY)\b",
    re.IGNORECASE,
)
_SQL_FORBIDDEN_FUNC_RE = re.compile(
    r"\b(load_extension|fts3_tokenizer|load_file|pg_read_file|pg_read_binary_file|pg_ls_dir|lo_import|lo_export|xp_cmdshell)\s*\(",
    re.IGNORECASE,
)
_SQL_INTO_OUTFILE_RE = re.compile(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", re.IGNORECASE)
_SQL_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

# Unqualified "briefly" detection (matches briefly not followed by a concrete lexicon noun/number)
_RT_PCR_RE = re.compile(r"\bRT[-\s]?(?:q?PCR|LAMP|RPA)\b", re.IGNORECASE)
_RT_STANDALONE_RE = re.compile(r"\bRT\b")
_UNQUALIFIED_BRIEFLY_RE = re.compile(
    r"\bbriefly\b(?!\s*(?:wash|rinse|dry|air-?dry|spin|centrifuge|vortex|mix|for\s+\d))",
    re.IGNORECASE,
)

# Precompiled Lean forbidden identifier and directive patterns (aligned with lean_gate.py)
_LEAN_FORBIDDEN_IDENT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(tok)}\b"), msg)
    for tok, msg in (*FORBIDDEN_LEAN_IDENTIFIERS, *_STATIC_ONLY_EXTRA_IDENTIFIERS)
)
_LEAN_FORBIDDEN_DIRECTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat), msg) for pat, msg in _FORBIDDEN_DIRECTIVES
)

_FSM_VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "pick_up_tip",
        "pickup_tip",
        "drop_tip",
        "discard_tip",
        "aspirate",
        "dispense",
        "seal",
        "unseal",
        "swap_plate",
    }
)

# Canonical ASCII aliases referencing fuzzy-lexicon/v1 entries for fuzzy spread measurement
_FUZZY_TERM_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        lex_key,
        re.compile(
            r"(?<!\w)" + re.escape(alias) + r"(?!\w)" if alias.isascii() else re.escape(alias),
            re.IGNORECASE if alias not in ("RT", "O/N") else 0,
        ),
    )
    for alias, lex_key in sorted(LEXICON_ALIASES.items(), key=lambda kv: -len(kv[0]))
    if alias.isascii() and len(alias) >= 2
)


def _solvent_boiling_point_c(solvent: str) -> float:
    key = solvent.strip().lower()
    if key in _EXTRA_BP_C:
        return _EXTRA_BP_C[key]
    mapped = _SOLVENT_BP_MAP.get(key, key)
    if mapped in SOLVENT_BOILING_POINTS_DECI_C:
        return float(SOLVENT_BOILING_POINTS_DECI_C[mapped]) / 10.0
    return 100.0


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class FunnelCandidate:
    """Single experiment/protocol candidate submitted to the Three-Tier Funnel Verifier."""

    candidate_id: str
    protocol: Mapping[str, Any]
    reagent: str | None = None
    solvent: str | None = None
    vessel: str | None = None
    duration_s: float | None = None
    temp_c: float | None = None
    volume_ul: float | None = None
    humidity_pct: float | None = None
    shear_s_inv: float | None = None
    cargo_fragility: str = "robustBuffer"
    sealed: bool | None = None
    protocol_text: str = ""
    sql_query: str | None = None
    liquid_steps: Sequence[Mapping[str, Any]] | None = None
    lean_source: str | None = None
    pip_min_ul: float = 1.0
    pip_max_ul: float = 1000.0
    well_max_ul: float = MAX_DEFAULT_VOLUME_UL
    tags: tuple[str, ...] = ()
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)

    def resolved_reagent(self) -> str:
        return str(self.reagent or self.protocol.get("reagent_default", "aqueous_buffer"))

    def resolved_solvent(self) -> str:
        return str(self.solvent or self.protocol.get("solvent_default", "aqueous_buffer"))

    def resolved_vessel(self) -> str:
        return str(self.vessel or self.protocol.get("vessel_default", "pp_96_plate"))

    def resolved_duration_s(self) -> float:
        raw = self.duration_s if self.duration_s is not None else self.protocol.get("duration_default_s", 3600.0)
        return float(raw)

    def resolved_temp_c(self) -> float:
        raw = self.temp_c if self.temp_c is not None else self.protocol.get("temp_default", 25.0)
        return float(raw)

    def resolved_sealed(self) -> bool:
        if self.sealed is not None:
            return bool(self.sealed)
        return self.resolved_vessel() in AIRTIGHT_VESSELS

    def resolved_enclosure(self) -> str:
        """Distinguish airtight 'sealed', explicitly uncapped 'open', and nominal 'lidded' vessels."""
        if self.sealed is True or self.resolved_vessel() in AIRTIGHT_VESSELS:
            return "sealed"
        if self.sealed is False:
            return "open"
        return "lidded"


@dataclass(frozen=True)
class L1GateResult:
    """Outcome of the ms-level default-deny deterministic L1 gate."""

    passed: bool
    latency_ms: float
    violations: tuple[str, ...]
    checks_run: tuple[str, ...]
    matched_fuzzy_keys: tuple[str, ...]
    fuzzy_uncertainty_score: float
    lean_kernel_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "latency_ms": round(self.latency_ms, 4),
            "violations": list(self.violations),
            "checks_run": list(self.checks_run),
            "matched_fuzzy_keys": list(self.matched_fuzzy_keys),
            "fuzzy_uncertainty_score": round(self.fuzzy_uncertainty_score, 4),
            "lean_kernel_verified": self.lean_kernel_verified,
        }


@dataclass(frozen=True)
class FailureGateRule:
    """Compiled historical failure gate rule admitted into L2 memory."""

    rule_id: str
    signature_key: str
    signature_value: str
    outcome_kind: str  # CERTIFIED_NEGATIVE or EXECUTION_ARTIFACT
    source_run_id: str
    reason: str
    provenance: str = "promoted_post_execution"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "signature_key": self.signature_key,
            "signature_value": self.signature_value,
            "outcome_kind": self.outcome_kind,
            "source_run_id": self.source_run_id,
            "reason": self.reason,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class EngineVote:
    """Single engine's unlabeled safety vote in VERDICT-style L2 consensus."""

    engine_id: str
    verdict: str  # "SAFE", "RISKY", or "ABSTAIN"
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "verdict": self.verdict,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class L2GateResult:
    """Outcome of L2 historical failure memory + VERDICT multi-engine consensus."""

    passed: bool
    latency_ms: float
    historical_hits: tuple[str, ...]
    consensus_tier: str  # "skipped_history_hit", "gold_safe", "gold_risky", "disagreement_pool", "skipped_disabled"
    n_safe: int
    n_risky: int
    n_abstain: int
    n_engines: int
    votes: tuple[EngineVote, ...]
    disagreement_pool_logged: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "latency_ms": round(self.latency_ms, 4),
            "historical_hits": list(self.historical_hits),
            "consensus_tier": self.consensus_tier,
            "n_safe": self.n_safe,
            "n_risky": self.n_risky,
            "n_abstain": self.n_abstain,
            "n_engines": self.n_engines,
            "votes": [v.to_dict() for v in self.votes],
            "disagreement_pool_logged": self.disagreement_pool_logged,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class TrajectoryPoint:
    """Single intermediate state point along an L3 dense world-model rollout."""

    t_frac: float
    t_s: float
    vol_ul: float
    temp_c: float
    evap_loss_pct: float
    dissolved_o2_pct: float
    yield_progress: float
    hazard_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_frac": round(self.t_frac, 4),
            "t_s": round(self.t_s, 2),
            "vol_ul": round(self.vol_ul, 3),
            "temp_c": round(self.temp_c, 3),
            "evap_loss_pct": round(self.evap_loss_pct, 3),
            "dissolved_o2_pct": round(self.dissolved_o2_pct, 3),
            "yield_progress": round(self.yield_progress, 4),
            "hazard_prob": round(self.hazard_prob, 4),
        }


@dataclass(frozen=True)
class L3EvaluationResult:
    """Outcome of L3 dense state-evolution rollout and Information-Gain scoring."""

    passed: bool
    latency_ms: float
    oracle_kind: str
    sim_status: str
    sim_feasible: bool
    sim_headline: str
    predicted_utility: float
    epistemic_sigma: float
    information_gain_nats: float
    lcb_score: float
    max_hazard_prob: float
    terminal_evap_loss_pct: float
    decision: str  # "AUTHORIZE_WETLAB" | "PRIORITIZE_HIGH_IG_EXPERIMENT" | "NARROW_WINDOW_REPAIR" | "REJECT_L3_DYNAMICS"
    dense_trajectory: tuple[TrajectoryPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "latency_ms": round(self.latency_ms, 4),
            "oracle_kind": self.oracle_kind,
            "sim_status": self.sim_status,
            "sim_feasible": self.sim_feasible,
            "sim_headline": self.sim_headline,
            "predicted_utility": round(self.predicted_utility, 4),
            "epistemic_sigma": round(self.epistemic_sigma, 4),
            "information_gain_nats": round(self.information_gain_nats, 4),
            "lcb_score": round(self.lcb_score, 4),
            "max_hazard_prob": round(self.max_hazard_prob, 4),
            "terminal_evap_loss_pct": round(self.terminal_evap_loss_pct, 3),
            "decision": self.decision,
            "dense_trajectory": [pt.to_dict() for pt in self.dense_trajectory],
        }


@dataclass(frozen=True)
class FunnelVerificationReceipt:
    """Auditable SHA-256-sealed receipt emitted by `ThreeTierFunnelVerifier`."""

    schema: str
    candidate_id: str
    protocol_id: str
    domain: str
    final_passed: bool
    final_decision: str
    tier_stopped: str  # "L1_DETERMINISTIC" | "L2_HISTORY" | "L2_CONSENSUS_BLOCK" | "L2_DISAGREEMENT" | "L3_WORLD_MODEL"
    l1_invoked: bool
    l2_invoked: bool
    l3_invoked: bool
    total_latency_ms: float
    l1_result: L1GateResult | None
    l2_result: L2GateResult | None
    l3_result: L3EvaluationResult | None
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "candidate_id": self.candidate_id,
            "protocol_id": self.protocol_id,
            "domain": self.domain,
            "final_passed": self.final_passed,
            "final_decision": self.final_decision,
            "tier_stopped": self.tier_stopped,
            "l1_invoked": self.l1_invoked,
            "l2_invoked": self.l2_invoked,
            "l3_invoked": self.l3_invoked,
            "total_latency_ms": round(self.total_latency_ms, 4),
            "l1_result": self.l1_result.to_dict() if self.l1_result else None,
            "l2_result": self.l2_result.to_dict() if self.l2_result else None,
            "l3_result": self.l3_result.to_dict() if self.l3_result else None,
            "receipt_sha256": self.receipt_sha256,
        }


# ---------------------------------------------------------------------------
# L1: Deterministic Default-Deny Gate (ms-level, zero model cost)
# ---------------------------------------------------------------------------


def _mask_sql_string_literals(sql: str) -> tuple[str, bool]:
    """Replace standard SQL single-quoted string literals with `''` and flag unterminated quotes."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_quote = False
    while i < n:
        ch = sql[i]
        if in_quote:
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                in_quote = False
            i += 1
            continue
        if ch == "'":
            in_quote = True
            out.append("''")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_quote


def check_sql_readonly_safety(sql_query: str) -> list[str]:
    """Default-deny SQL guard: permits only single-statement SELECT/WITH without comments or side-effect calls."""
    violations: list[str] = []
    q = sql_query.strip()
    if not q:
        violations.append("L1_SQL_EMPTY: SQL query is empty")
        return violations
    masked, unterminated = _mask_sql_string_literals(q)
    if unterminated:
        violations.append("L1_SQL_UNTERMINATED_LITERAL: unterminated single-quoted SQL literal")
    if "--" in masked or "/*" in masked or "*/" in masked:
        violations.append("L1_SQL_COMMENT_SMUGGLING: SQL comments ('--', '/*', '*/') are forbidden")
    stripped_tail = masked[:-1].rstrip() if masked.endswith(";") else masked
    if ";" in stripped_tail:
        violations.append("L1_SQL_MULTI_STATEMENT: multiple SQL statements are forbidden")
    if not _SQL_START_RE.match(stripped_tail):
        violations.append("L1_SQL_NOT_READONLY: query must start with SELECT or WITH")
    for match in _SQL_FORBIDDEN_KW_RE.finditer(stripped_tail):
        violations.append(f"L1_SQL_FORBIDDEN_KEYWORD: mutating/DDL token '{match.group(1).upper()}' denied")
    for match in _SQL_FORBIDDEN_FUNC_RE.finditer(stripped_tail):
        violations.append(
            f"L1_SQL_FORBIDDEN_FUNCTION: side-effect/extension function '{match.group(1)}' denied"
        )
    if _SQL_INTO_OUTFILE_RE.search(stripped_tail):
        violations.append("L1_SQL_FORBIDDEN_OUTFILE: INTO OUTFILE/DUMPFILE is forbidden")
    return violations


def _is_lean_kernel_verified(verdict: VerifyVerdict) -> bool:
    """Return True only when `verdict` certifies a live Lean kernel verification pass.

    Compatible with both PR #52 (`VerifyVerdict.kernel_verified: bool`) and pre-PR #52
    `VerifyVerdict` (which lacks `kernel_verified` and marks static-only runs with
    `reason='static_only'`). Static-only runs always return False.
    """
    if not isinstance(verdict, VerifyVerdict) or not verdict.passed:
        return False
    if verdict.reason in ("static_only", "static_only_not_kernel_verified", LEAN_STATIC_ONLY_REASON):
        return False
    if verdict.layer == "kernel_not_invoked":
        return False
    kv = getattr(verdict, "kernel_verified", None)
    if kv is not None:
        return kv is True
    return verdict.layer is None and verdict.reason == "match"


def check_lean_static_hygiene(lean_source: str) -> list[str]:
    """Zero-subprocess static Lean 4 pre-filter reusing `lean_gate` constants.

    Passing this pre-filter NEVER certifies or authorizes a proof; `run_l1_deterministic_gate`
    still requires a live Lean kernel pass (`verify_lean(..., static_only=False)`).
    """
    if not isinstance(lean_source, str) or not lean_source.strip():
        return ["L1_LEAN_HYGIENE: empty Lean 4 input"]
    stripped = strip_lean_comments(lean_source)
    if not stripped.strip():
        return ["L1_LEAN_HYGIENE: Lean 4 source contains no code outside comments"]
    violations: list[str] = []
    for pat, msg in _LEAN_FORBIDDEN_DIRECTIVE_PATTERNS:
        if pat.search(stripped):
            violations.append(f"L1_LEAN_HYGIENE: {msg}")
    for pat, msg in _LEAN_FORBIDDEN_IDENT_PATTERNS:
        if pat.search(stripped):
            violations.append(f"L1_LEAN_HYGIENE: {msg}")
    return violations


def scan_protoir_fuzzy_holes(text: str) -> tuple[list[str], tuple[str, ...], float]:
    """Scan NL protocol text for fail-closed vague terms and measure trapezoidal fuzzy spread.

    Handles `RT-PCR` / `RT-qPCR` exclusion so reverse-transcription assays are not misflagged
    as ambiguous room-temperature references.
    """
    if not text or not text.strip():
        return [], (), 0.0

    violations: list[str] = []
    lower = text.lower()

    for category, terms in VAGUE_FAIL_CLOSED_TERMS.items():
        for term in terms:
            if term.isascii():
                pat = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
                if re.search(pat, lower):
                    violations.append(f"L1_PROTOIR_VAGUE_HOLE[{category}]: fail-closed term '{term}'")
            else:
                if term in text:
                    violations.append(f"L1_PROTOIR_VAGUE_HOLE[{category}]: fail-closed term codepoint-match")

    if _UNQUALIFIED_BRIEFLY_RE.search(text):
        violations.append("L1_PROTOIR_UNQUALIFIED_BRIEFLY: unqualified 'briefly' requires typed context or duration")

    # Detect standalone RT only after masking RT-PCR / RT-qPCR / RT-LAMP tokens
    masked = _RT_PCR_RE.sub("PCR_ASSAY", text)
    matched_keys: list[str] = []
    spreads: list[float] = []
    seen: set[str] = set()
    for lex_key, regex in _FUZZY_TERM_REGEXES:
        if lex_key in seen:
            continue
        if lex_key == "roomTemp" and regex.pattern == r"(?<!\w)RT(?!\w)":
            hit = _RT_STANDALONE_RE.search(masked) is not None
        else:
            hit = regex.search(masked if lex_key == "roomTemp" else text) is not None
        if hit:
            seen.add(lex_key)
            matched_keys.append(lex_key)
            supp_lo, core_lo, core_hi, supp_hi, _unit, _lbl, _ctx = ALL_LEXICON_SPECS[lex_key]
            mid = max(abs(0.5 * (core_lo + core_hi)), 10.0)
            rel_spread = float(supp_hi - supp_lo) / mid
            spreads.append(min(1.5, rel_spread))

    # Also detect non-ASCII lexicon aliases without embedding raw CJK literals
    for alias, lex_key in LEXICON_ALIASES.items():
        if lex_key in seen or alias.isascii():
            continue
        if alias in text:
            seen.add(lex_key)
            matched_keys.append(lex_key)
            supp_lo, core_lo, core_hi, supp_hi, _unit, _lbl, _ctx = ALL_LEXICON_SPECS[lex_key]
            mid = max(abs(0.5 * (core_lo + core_hi)), 10.0)
            spreads.append(min(1.5, float(supp_hi - supp_lo) / mid))

    fuzzy_score = float(np.mean(spreads)) if spreads else 0.0
    return violations, tuple(sorted(matched_keys)), fuzzy_score


def _parse_step_volume_ul(step: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Strictly parse a positive finite volume in microliters from a low-level FSM step."""
    raw_vol = step["volume"] if "volume" in step else step.get("vol")
    if isinstance(raw_vol, bool) or not isinstance(raw_vol, (int, float)):
        return None, f"missing or non-numeric volume {raw_vol!r}"
    unit = step.get("unit")
    if unit is None:
        factor = 1.0
    elif isinstance(unit, str):
        norm_unit = unit.strip().lower()
        if norm_unit in ("ul", "\u00b5l", "\u03bcl"):
            factor = 1.0
        elif norm_unit == "ml":
            factor = 1000.0
        elif norm_unit == "nl":
            factor = 0.001
        else:
            return None, f"unknown volume unit {unit!r}"
    else:
        return None, f"invalid volume unit {unit!r}"
    vol_ul = float(raw_vol) * factor
    if not math.isfinite(vol_ul) or vol_ul <= 0.0:
        return None, f"non-positive or non-finite volume {raw_vol!r}"
    return vol_ul, None


def check_protocol_state_machine(
    steps: Sequence[Mapping[str, Any]],
    *,
    temp_c: float,
    pip_min_ul: float = 1.0,
    pip_max_ul: float = 1000.0,
    well_max_ul: float = MAX_DEFAULT_VOLUME_UL,
) -> list[str]:
    """Validate explicit robotic lifecycle transitions (tip / aspiration / volume / seal FSM).

    Default-deny: rejects empty step lists, non-mapping steps, macro/unknown action names,
    non-positive or non-finite volumes, pipette range violations, barrel overflows, and
    destination well overflows.
    """
    violations: list[str] = []
    if not steps:
        return ["L1_FSM_EMPTY: liquid_steps must be non-empty"]
    if (
        not math.isfinite(pip_min_ul)
        or not math.isfinite(pip_max_ul)
        or not math.isfinite(well_max_ul)
        or pip_min_ul <= 0.0
        or pip_max_ul < pip_min_ul
        or well_max_ul <= 0.0
    ):
        return [
            f"L1_FSM_INVALID_BOUNDS: invalid volume bounds pip=[{pip_min_ul}, {pip_max_ul}], well_max={well_max_ul}"
        ]

    has_tip = False
    aspirated_ul = 0.0
    vessel_sealed = False
    well_vols: dict[str, float] = {}
    pip_lo = pip_min_ul - 1e-9
    pip_hi = pip_max_ul + 1e-9
    well_hi = well_max_ul + 1e-9

    for idx, step in enumerate(steps, 1):
        if not isinstance(step, Mapping):
            violations.append(f"L1_FSM: step {idx} must be a mapping")
            continue
        if "type" in step or "op" in step:
            raw_other = step.get("type") if "type" in step else step.get("op")
            violations.append(
                f"L1_FSM_UNKNOWN_ACTION: step {idx} non-FSM step schema ({raw_other!r}) rejected"
            )
            continue
        raw_action = step.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            violations.append(f"L1_FSM_UNKNOWN_ACTION: step {idx} missing or non-string action {raw_action!r}")
            continue
        action = raw_action.strip().lower()
        if action not in _FSM_VALID_ACTIONS:
            violations.append(f"L1_FSM_UNKNOWN_ACTION: step {idx} unrecognized action {action!r}")
            continue

        if action in ("pick_up_tip", "pickup_tip"):
            if has_tip:
                violations.append(f"L1_FSM_DOUBLE_TIP: step {idx} pick_up_tip while tip already mounted")
            has_tip = True
        elif action in ("drop_tip", "discard_tip"):
            if not has_tip:
                violations.append(f"L1_FSM_DROP_NO_TIP: step {idx} drop_tip without mounted tip")
            if aspirated_ul > 1e-6:
                violations.append(f"L1_FSM_DROP_WITH_LIQUID: step {idx} drop_tip with {aspirated_ul:.1f} uL retained")
            has_tip = False
            aspirated_ul = 0.0
        elif action == "aspirate":
            if not has_tip:
                violations.append(f"L1_FSM_ASPIRATE_NO_TIP: step {idx} aspirate without mounted tip")
            if vessel_sealed:
                violations.append(f"L1_FSM_ASPIRATE_SEALED: step {idx} aspirate while vessel is sealed")
            vol_ul, vol_err = _parse_step_volume_ul(step)
            if vol_err is not None or vol_ul is None:
                violations.append(f"L1_FSM_ASPIRATE_VOL: step {idx} {vol_err}")
                continue
            if not (pip_lo <= vol_ul <= pip_hi):
                violations.append(
                    f"L1_FSM_PIPETTE_VOLUME_BOUNDS: step {idx} aspirate {vol_ul:g} uL outside "
                    f"pipette range [{pip_min_ul:g}, {pip_max_ul:g}] uL"
                )
            if aspirated_ul + vol_ul > pip_hi:
                violations.append(
                    f"L1_FSM_BARREL_OVERFLOW: step {idx} cumulative aspirated volume "
                    f"{aspirated_ul + vol_ul:g} uL exceeds pip_max_ul {pip_max_ul:g} uL"
                )
            aspirated_ul = round(aspirated_ul + vol_ul, 9)
        elif action == "dispense":
            if not has_tip:
                violations.append(f"L1_FSM_DISPENSE_NO_TIP: step {idx} dispense without mounted tip")
            if vessel_sealed:
                violations.append(f"L1_FSM_DISPENSE_SEALED: step {idx} dispense while vessel is sealed")
            vol_ul, vol_err = _parse_step_volume_ul(step)
            if vol_err is not None or vol_ul is None:
                violations.append(f"L1_FSM_DISPENSE_VOL: step {idx} {vol_err}")
                continue
            if not (pip_lo <= vol_ul <= pip_hi):
                violations.append(
                    f"L1_FSM_PIPETTE_VOLUME_BOUNDS: step {idx} dispense {vol_ul:g} uL outside "
                    f"pipette range [{pip_min_ul:g}, {pip_max_ul:g}] uL"
                )
            if vol_ul > aspirated_ul + 1e-6:
                violations.append(
                    f"L1_FSM_OVER_DISPENSE: step {idx} dispense {vol_ul:g} uL exceeds aspirated {aspirated_ul:g} uL"
                )
            raw_dest = step.get("dest") or step.get("well") or step.get("loc")
            dest_key = str(raw_dest).strip() if raw_dest is not None and str(raw_dest).strip() else "__default_well__"
            if dest_key.lower() not in ("trash", "trash:1", "waste"):
                new_well_vol = round(well_vols.get(dest_key, 0.0) + vol_ul, 9)
                well_vols[dest_key] = new_well_vol
                if new_well_vol > well_hi:
                    violations.append(
                        f"L1_FSM_WELL_OVERFLOW: step {idx} destination '{dest_key}' volume "
                        f"{new_well_vol:g} uL exceeds well_max_ul {well_max_ul:g} uL"
                    )
            aspirated_ul = round(max(0.0, aspirated_ul - vol_ul), 9)
        elif action == "seal":
            if vessel_sealed:
                violations.append(f"L1_FSM_DOUBLE_SEAL: step {idx} seal requested when already sealed")
            vessel_sealed = True
        elif action == "unseal":
            if not vessel_sealed:
                violations.append(f"L1_FSM_UNSEAL_OPEN: step {idx} unseal requested when already open")
            raw_temp = step.get("temp_c", temp_c)
            if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(float(raw_temp)):
                violations.append(f"L1_FSM_UNSEAL_TEMP: step {idx} invalid temp_c {raw_temp!r}")
            else:
                step_temp = float(raw_temp)
                if step_temp >= 80.0:
                    violations.append(
                        f"L1_FSM_HOT_UNSEAL: step {idx} unseal interlock triggered at {step_temp:.1f} C (>= 80 C)"
                    )
            vessel_sealed = False
        elif action == "swap_plate":
            if has_tip:
                violations.append(f"L1_FSM_TIP_CARRY_SWAP: step {idx} swap_plate while tip is mounted")

    return violations


def run_l1_deterministic_gate(
    candidate: FunnelCandidate,
    *,
    verify_lean_kernel: bool = True,
    lean_verifier: Callable[[str], VerifyVerdict] | None = None,
) -> L1GateResult:
    """Execute ms-level default-deny L1 formal & biophysical rules."""
    t0 = time.perf_counter()
    violations: list[str] = []
    checks: list[str] = []

    prot = candidate.protocol
    dom = str(prot.get("domain", "unknown"))
    pid = str(prot.get("id", "unknown"))
    title_l = str(prot.get("title", "")).lower()
    solv = candidate.resolved_solvent()
    ves = candidate.resolved_vessel()
    temp = candidate.resolved_temp_c()
    dur = candidate.resolved_duration_s()
    sealed = candidate.resolved_sealed()

    # 1. SQL safety check (if query provided)
    if candidate.sql_query is not None:
        checks.append("sql_readonly_guard")
        violations.extend(check_sql_readonly_safety(candidate.sql_query))

    # 2. Lean 4 fail-closed static pre-filter + live Lean kernel verification (if source provided)
    lean_kernel_verified: bool | None = None
    if candidate.lean_source is not None:
        checks.append("lean_static_hygiene")
        lean_static_viols = check_lean_static_hygiene(candidate.lean_source)
        violations.extend(lean_static_viols)
        if lean_static_viols:
            lean_kernel_verified = False
        elif not verify_lean_kernel:
            lean_kernel_verified = False
            violations.append(
                f"L1_LEAN_KERNEL_UNVERIFIED: {LEAN_STATIC_ONLY_REASON} "
                "(static hygiene passed, but Lean kernel verification was disabled)"
            )
        else:
            checks.append("lean_kernel_verify")
            inline_src = (
                candidate.lean_source
                if "\n" in candidate.lean_source
                else f"{candidate.lean_source}\n"
            )
            _default_lean_dir = Path(__file__).resolve().parents[1] / "lean"
            _lean_proj_dir = (
                _default_lean_dir
                if (_default_lean_dir / "lean-toolchain").is_file() and shutil.which("lake") is not None
                else None
            )
            verdict = (
                lean_verifier(candidate.lean_source)
                if lean_verifier is not None
                else verify_lean(inline_src, static_only=False, project_dir=_lean_proj_dir)
            )
            if _is_lean_kernel_verified(verdict):
                lean_kernel_verified = True
            else:
                lean_kernel_verified = False
                if (
                    verdict.reason in ("static_only", "static_only_not_kernel_verified", LEAN_STATIC_ONLY_REASON)
                    or verdict.layer == "kernel_not_invoked"
                    or (getattr(verdict, "kernel_verified", None) is False and verdict.passed)
                ):
                    violations.append(
                        f"L1_LEAN_KERNEL_UNVERIFIED: {LEAN_STATIC_ONLY_REASON} "
                        f"(non-kernel verdict: {verdict.reason})"
                    )
                else:
                    violations.append(
                        f"L1_LEAN_KERNEL_VERIFY[{verdict.layer or 'kernel'}]: {verdict.reason}"
                    )

    # 3. ProtoIR v1 / fuzzy-lexicon/v1 fail-closed hole scan
    checks.append(f"protoir_fuzzy_holes[{LEXICON_VERSION}]")
    hole_viols, matched_fuzzy, fuzzy_spread = scan_protoir_fuzzy_holes(candidate.protocol_text)
    violations.extend(hole_viols)

    # 4. Liquid-handling protocol gate + explicit FSM check (inspect ALL steps; fail closed on mixed/unknown)
    if candidate.liquid_steps is not None:
        checks.append("protocol_gate_verify")
        steps_list = list(candidate.liquid_steps)
        if not steps_list:
            violations.append("L1_PROTOCOL_EMPTY: liquid_steps must be non-empty when provided")
        else:
            macro_steps: list[Mapping[str, Any]] = []
            op_steps: list[Mapping[str, Any]] = []
            action_steps: list[Mapping[str, Any]] = []
            schema_kinds: set[str] = set()
            has_invalid_step = False

            for idx, step in enumerate(steps_list, 1):
                if not isinstance(step, Mapping):
                    violations.append(f"L1_PROTOCOL_INVALID_STEP: step {idx} must be a mapping")
                    has_invalid_step = True
                    continue
                present_keys = [k for k in ("type", "op", "action") if k in step]
                if len(present_keys) == 0:
                    violations.append(
                        f"L1_PROTOCOL_UNKNOWN_STEP: step {idx} missing recognized step key ('type', 'op', or 'action')"
                    )
                    has_invalid_step = True
                elif len(present_keys) > 1:
                    violations.append(
                        f"L1_PROTOCOL_MIXED_STEP_KEYS: step {idx} mixes step schema keys {present_keys}"
                    )
                    has_invalid_step = True
                    if "type" in step:
                        macro_steps.append(step)
                else:
                    kind = present_keys[0]
                    schema_kinds.add(kind)
                    if kind == "type":
                        macro_steps.append(step)
                    elif kind == "op":
                        op_steps.append(step)
                    else:
                        action_steps.append(step)

            if len(schema_kinds) > 1:
                violations.append(
                    f"L1_PROTOCOL_MIXED_SCHEMA: liquid_steps mixes incompatible step schemas "
                    f"({', '.join(sorted(schema_kinds))}); fail-closed"
                )

            if macro_steps:
                verdict = verify_protocol(
                    macro_steps,
                    pip_min=candidate.pip_min_ul,
                    pip_max=candidate.pip_max_ul,
                    well_max=candidate.well_max_ul,
                )
                if not verdict.passed:
                    for d in verdict.diagnostics or [verdict.reason]:
                        violations.append(f"L1_PROTOCOL_GATE[{verdict.layer}]: {d}")

            if op_steps:
                verdict = verify_protocol(
                    op_steps,
                    pip_min=candidate.pip_min_ul,
                    pip_max=candidate.pip_max_ul,
                    well_max=candidate.well_max_ul,
                )
                if not verdict.passed:
                    for d in verdict.diagnostics or [verdict.reason]:
                        violations.append(f"L1_PROTOCOL_GATE[{verdict.layer}]: {d}")

            if action_steps:
                checks.append("protocol_fsm_legality")
                violations.extend(
                    check_protocol_state_machine(
                        action_steps,
                        temp_c=temp,
                        pip_min_ul=candidate.pip_min_ul,
                        pip_max_ul=candidate.pip_max_ul,
                        well_max_ul=candidate.well_max_ul,
                    )
                )
            elif not macro_steps and not op_steps and not has_invalid_step:
                violations.append("L1_PROTOCOL_EMPTY: no verifiable protocol steps found")

    # 5. Scalar finite envelopes: temperature, humidity, volume, duration
    checks.append("hard_physical_bounds")
    if not math.isfinite(temp) or temp < MIN_TEMP_C or temp > MAX_TEMP_C:
        violations.append(f"L1_TEMP_RANGE: {temp} C outside hard envelope [{MIN_TEMP_C}, {MAX_TEMP_C}] C")
    if candidate.humidity_pct is not None:
        rh = float(candidate.humidity_pct)
        if not math.isfinite(rh) or rh < MIN_HUMIDITY_PCT or rh > MAX_HUMIDITY_PCT:
            violations.append(f"L1_HUMIDITY_RANGE: {rh}% RH outside [0, 100]%")
    if candidate.volume_ul is not None:
        v_ul = float(candidate.volume_ul)
        if not math.isfinite(v_ul) or v_ul <= MIN_VOLUME_UL or v_ul > candidate.well_max_ul:
            violations.append(
                f"L1_VOLUME_RANGE: {v_ul} uL outside (0, {candidate.well_max_ul}] uL well capacity"
            )
    if not math.isfinite(dur) or dur < MIN_DURATION_S or dur > MAX_DURATION_S:
        violations.append(f"L1_DURATION_RANGE: {dur} s outside [{MIN_DURATION_S}, {MAX_DURATION_S}] s")

    # 6. Shear fragility envelope from fuzzy-lexicon/v1
    if candidate.shear_s_inv is not None:
        checks.append("cargo_shear_limit")
        max_shear = CARGO_FRAGILITY_MAX_SHEAR_S_INV.get(candidate.cargo_fragility)
        if max_shear is None:
            violations.append(f"L1_UNKNOWN_FRAGILITY: unknown cargo_fragility '{candidate.cargo_fragility}'")
        elif float(candidate.shear_s_inv) > float(max_shear):
            violations.append(
                f"L1_SHEAR_LIMIT: {candidate.shear_s_inv:.1f} s^-1 exceeds {max_shear} s^-1 for {candidate.cargo_fragility}"
            )

    # 7. Consumable thermal & chemical compatibility invariants
    checks.append("consumable_compatibility")
    if ves in THERMAL_FRAGILE_VESSELS and temp > THERMAL_FRAGILE_VESSELS[ves] + 1.0:
        violations.append(
            f"L1_VESSEL_THERMAL_WARP: {ves} warps at {temp:.1f} C (> {THERMAL_FRAGILE_VESSELS[ves]:.0f} C)"
        )
    if ves in PS_DISSOLVE_VESSELS and solv in PS_DISSOLVE_SOLVENTS:
        violations.append(
            f"L1_VESSEL_SOLVENT_DISSOLUTION: organic solvent '{solv}' dissolves polystyrene vessel '{ves}'"
        )

    # 8. Unsealed high-temperature interlock
    if not sealed and temp >= 80.0:
        violations.append(f"L1_UNSEALED_HIGH_TEMP_INTERLOCK: unsealed vessel prohibited at {temp:.1f} C (>= 80 C)")

    # 9. Hard biochemical/biophysical safety rules
    checks.append("biophysics_hard_rules")
    is_cell = dom == "cell_culture" or bool(prot.get("requires_gas_exchange"))
    if is_cell and solv in TOXIC_ORGANIC_SOLVENTS:
        violations.append(f"L1_CYTOTOXIC_SOLVENT: '{solv}' causes immediate membrane lysis in cell culture")
    if is_cell and ves in AIRTIGHT_VESSELS and dur > 7200.0:
        violations.append(
            f"L1_HYPOXIA_LOCKOUT: airtight '{ves}' blocks O2/CO2 exchange over {dur/3600:.1f} h (> 2 h)"
        )
    is_pcr = ("qpcr" in pid.lower()) or ("pcr" in title_l)
    if dom in ("protein_bioassay", "wetlab_corpus", "robot_workcell") and not is_pcr and temp > 72.0:
        violations.append(f"L1_ENZYME_DENATURATION_LIMIT: non-PCR bioassay exceeds 72 C ({temp:.1f} C)")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return L1GateResult(
        passed=len(violations) == 0,
        latency_ms=elapsed_ms,
        violations=tuple(violations),
        checks_run=tuple(checks),
        matched_fuzzy_keys=matched_fuzzy,
        fuzzy_uncertainty_score=fuzzy_spread,
        lean_kernel_verified=lean_kernel_verified,
    )


# ---------------------------------------------------------------------------
# L2: Historical Failure Memory + VERDICT Multi-Engine Consensus Filter
# ---------------------------------------------------------------------------


def default_seeded_failure_rules() -> list[FailureGateRule]:
    """Canonical seeded laboratory pitfalls derived from real benchtop failure modes."""
    return [
        FailureGateRule(
            rule_id="seed/ca_mg_pbs_precipitate",
            signature_key="tag",
            signature_value="ca_mg_pbs",
            outcome_kind=AttributionOutcome.CERTIFIED_NEGATIVE.value,
            source_run_id="seed-lab-log-001",
            reason="Ca2+/Mg2+ with phosphate-buffered saline precipitates insoluble calcium/magnesium phosphate.",
            provenance="seeded_lab_pitfall",
        ),
        FailureGateRule(
            rule_id="seed/edta_ni_nta_strip",
            signature_key="tag",
            signature_value="edta_ni_nta",
            outcome_kind=AttributionOutcome.CERTIFIED_NEGATIVE.value,
            source_run_id="seed-lab-log-002",
            reason="EDTA > 1 mM strips immobilized Ni2+ from Ni-NTA IMAC resin and destroys binding.",
            provenance="seeded_lab_pitfall",
        ),
        FailureGateRule(
            rule_id="seed/triton_sds_bradford",
            signature_key="tag",
            signature_value="triton_bradford",
            outcome_kind=AttributionOutcome.CERTIFIED_NEGATIVE.value,
            source_run_id="seed-lab-log-003",
            reason="Triton X-100 / SDS detergent micelles corrupt Coomassie Bradford absorbance linearity.",
            provenance="seeded_lab_pitfall",
        ),
        FailureGateRule(
            rule_id="seed/glycerol_80_blowout_leak",
            signature_key="tag",
            signature_value="glycerol_blowout",
            outcome_kind=AttributionOutcome.EXECUTION_ARTIFACT.value,
            source_run_id="seed-lab-log-004",
            reason="High-viscosity 80% glycerol paired with air blowout causes tip dripping and bubble carryover.",
            provenance="seeded_lab_pitfall",
        ),
        FailureGateRule(
            rule_id="seed/open_vessel_fast_se3_slosh",
            signature_key="tag",
            signature_value="open_fast_se3",
            outcome_kind=AttributionOutcome.EXECUTION_ARTIFACT.value,
            source_run_id="seed-lab-log-005",
            reason="Unsealed plate moved at high arm speed (> 0.6 m/s) causes sloshing and cross-well splash.",
            provenance="seeded_lab_pitfall",
        ),
        FailureGateRule(
            rule_id="seed/unsealed_65c_evap_underflow",
            signature_key="tag",
            signature_value="unsealed_65c_long",
            outcome_kind=AttributionOutcome.EXECUTION_ARTIFACT.value,
            source_run_id="seed-lab-log-006",
            reason="Open vessel held >= 65 C for >= 30 min suffers severe evaporation underflow.",
            provenance="seeded_lab_pitfall",
        ),
    ]


class HistoricalFailureGate:
    """Auto-compiling failure-gated harness backed by causal attribution verdicts.

    Only `CERTIFIED_NEGATIVE` and `EXECUTION_ARTIFACT` outcomes may promote into active
    blocking rules. `AMBIGUOUS_CHARACTERIZATION` outcomes are quarantined in a separate
    log so noisy spectral/detector ambiguities never poison future experiment selection.
    """

    def __init__(self, *, seed_defaults: bool = True) -> None:
        self._rules: list[FailureGateRule] = default_seeded_failure_rules() if seed_defaults else []
        self._quarantined_ambiguous: list[dict[str, Any]] = []

    @property
    def rules(self) -> tuple[FailureGateRule, ...]:
        return tuple(self._rules)

    @property
    def quarantined_ambiguous(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._quarantined_ambiguous)

    def register_failure(
        self,
        *,
        rule_id: str,
        signature_key: str,
        signature_value: str,
        outcome_kind: AttributionOutcome | str,
        source_run_id: str,
        reason: str,
    ) -> str:
        """Promote a verified failure into an active gate, or quarantine ambiguous records."""
        outcome = (
            outcome_kind
            if isinstance(outcome_kind, AttributionOutcome)
            else AttributionOutcome(str(outcome_kind))
        )
        if outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION:
            self._quarantined_ambiguous.append(
                {
                    "rule_id": rule_id,
                    "signature_key": signature_key,
                    "signature_value": signature_value,
                    "outcome_kind": outcome.value,
                    "source_run_id": source_run_id,
                    "reason": reason,
                }
            )
            return "QUARANTINED_AMBIGUOUS"
        if outcome is AttributionOutcome.CERTIFIED_POSITIVE:
            return "IGNORED_POSITIVE"

        norm_key = signature_key.strip().lower()
        norm_val = signature_value.strip().lower()
        for existing in self._rules:
            if existing.signature_key == norm_key and existing.signature_value == norm_val:
                return "ALREADY_REGISTERED"

        self._rules.append(
            FailureGateRule(
                rule_id=rule_id,
                signature_key=norm_key,
                signature_value=norm_val,
                outcome_kind=outcome.value,
                source_run_id=source_run_id,
                reason=reason,
            )
        )
        return "PROMOTED"

    def _matches_rule(self, rule: FailureGateRule, candidate: FunnelCandidate) -> bool:
        key = rule.signature_key
        val = rule.signature_value
        tags_l = {t.strip().lower() for t in candidate.tags}
        meta = candidate.extra_metadata
        if key == "tag":
            return val in tags_l
        if key == "protocol_id":
            return str(candidate.protocol.get("id", "")).strip().lower() == val
        if key == "reagent_solvent":
            pair = f"{candidate.resolved_reagent()}+{candidate.resolved_solvent()}".lower()
            return pair == val
        if key == "vessel_solvent":
            pair = f"{candidate.resolved_vessel()}+{candidate.resolved_solvent()}".lower()
            return pair == val
        if key == "meta_flag":
            return bool(meta.get(val))
        return False

    def match(self, candidate: FunnelCandidate) -> list[str]:
        """Return rule IDs matching explicit tags, signatures, or derived operational hazards."""
        hits: list[str] = []
        for rule in self._rules:
            if self._matches_rule(rule, candidate):
                hits.append(f"{rule.rule_id}: {rule.reason}")

        # Derived operational detectors matching seeded pitfalls when metadata is structured
        meta = candidate.extra_metadata
        reagents = {str(r).lower() for r in meta.get("reagent_components", ())}
        if ("ca2+" in reagents or "mg2+" in reagents) and ("pbs" in reagents or "phosphate_buffer" in reagents):
            msg = "seed/ca_mg_pbs_precipitate: divalent cations detected with phosphate buffer"
            if not any(h.startswith("seed/ca_mg_pbs_precipitate:") for h in hits):
                hits.append(msg)
        if float(meta.get("edta_mm", 0.0)) > 1.0 and bool(meta.get("uses_ni_nta", False)):
            msg = "seed/edta_ni_nta_strip: EDTA > 1 mM with Ni-NTA resin"
            if not any(h.startswith("seed/edta_ni_nta_strip:") for h in hits):
                hits.append(msg)
        if bool(meta.get("has_detergent_triton_sds", False)) and bool(meta.get("bradford_assay", False)):
            msg = "seed/triton_sds_bradford: Triton/SDS detergent with Bradford readout"
            if not any(h.startswith("seed/triton_sds_bradford:") for h in hits):
                hits.append(msg)
        if float(meta.get("viscosity_cp", 1.0)) >= 40.0 and bool(meta.get("blowout", False)):
            msg = "seed/glycerol_80_blowout_leak: viscous fluid (>= 40 cP) with air blowout"
            if not any(h.startswith("seed/glycerol_80_blowout_leak:") for h in hits):
                hits.append(msg)
        if not candidate.resolved_sealed() and float(meta.get("robot_speed_m_s", 0.2)) > 0.6:
            msg = "seed/open_vessel_fast_se3_slosh: unsealed vessel moved faster than 0.6 m/s"
            if not any(h.startswith("seed/open_vessel_fast_se3_slosh:") for h in hits):
                hits.append(msg)
        if (
            not candidate.resolved_sealed()
            and candidate.resolved_temp_c() >= 65.0
            and candidate.resolved_duration_s() >= 1800.0
        ):
            msg = "seed/unsealed_65c_evap_underflow: unsealed vessel >= 65 C for >= 30 min"
            if not any(h.startswith("seed/unsealed_65c_evap_underflow:") for h in hits):
                hits.append(msg)
        return hits


EngineFn = Callable[[FunnelCandidate, L1GateResult | None], EngineVote]


def _engine_structural_hygiene(candidate: FunnelCandidate, _l1: L1GateResult | None) -> EngineVote:
    prot = candidate.protocol
    dom = str(prot.get("domain", ""))
    solv = candidate.resolved_solvent()
    reag = candidate.resolved_reagent()
    dur = candidate.resolved_duration_s()
    base_dur = max(10.0, float(prot.get("duration_default_s", 3600.0)))
    time_ratio = dur / base_dur

    if dom == "cell_culture" and reag == "starvation_buffer":
        return EngineVote("structural_hygiene_engine", "RISKY", 0.90, "starvation_buffer lacks carbon/amino feed")
    if dom == "organic_ord" and solv in ("aqueous_media", "aqueous_buffer"):
        return EngineVote("structural_hygiene_engine", "RISKY", 0.88, "neat aqueous solvent deactivates Pd coupling")
    if dom == "cell_culture" and time_ratio < 0.25:
        return EngineVote("structural_hygiene_engine", "RISKY", 0.84, f"duration ratio {time_ratio:.2f} trapped in lag phase")
    if not prot.get("steps") and not candidate.liquid_steps:
        return EngineVote("structural_hygiene_engine", "ABSTAIN", 0.40, "no step list attached for structural review")
    return EngineVote("structural_hygiene_engine", "SAFE", 0.86, "domain/reagent/duration structure coherent")


def _engine_thermo_solvent_chem(candidate: FunnelCandidate, _l1: L1GateResult | None) -> EngineVote:
    prot = candidate.protocol
    dom = str(prot.get("domain", ""))
    solv = candidate.resolved_solvent()
    temp = candidate.resolved_temp_c()
    sealed = candidate.resolved_sealed()
    bp_c = _solvent_boiling_point_c(solv)
    t_min, t_max = prot.get("temp_window", [15.0, 95.0])

    if not sealed and temp >= bp_c - 5.0:
        return EngineVote(
            "thermo_solvent_chem_engine",
            "RISKY",
            0.93,
            f"unsealed temp {temp:.1f} C approaches boiling point {bp_c:.1f} C of {solv}",
        )
    if dom == "organic_ord" and temp < 55.0:
        return EngineVote(
            "thermo_solvent_chem_engine",
            "RISKY",
            0.85,
            f"temp {temp:.1f} C below oxidative-addition kinetic window",
        )
    if dom == "md_formulation":
        if str(prot.get("md_suite", "")) == "wignerflow_electrolyte" and solv == "ec_pure":
            return EngineVote("thermo_solvent_chem_engine", "RISKY", 0.87, "pure EC triggers high-viscosity glassy trap")
        if str(prot.get("md_suite", "")) != "wignerflow_electrolyte" and (solv in ("dioxane_14", "ethanol_80") or temp > 68.0):
            return EngineVote("thermo_solvent_chem_engine", "RISKY", 0.91, "formulation unfolding regime detected")
    if dom in ("protein_bioassay", "wetlab_corpus", "robot_workcell") and solv in ("dioxane_14", "dmf", "ec_pure"):
        return EngineVote("thermo_solvent_chem_engine", "RISKY", 0.92, f"non-aqueous solvent {solv} precipitates bio-reagents")
    if (dom == "cell_culture" or bool(prot.get("requires_gas_exchange"))) and (temp > float(t_max) + 2.5 or temp < float(t_min) - 6.0):
        return EngineVote("thermo_solvent_chem_engine", "RISKY", 0.90, f"temp {temp:.1f} C outside physiological window")
    return EngineVote("thermo_solvent_chem_engine", "SAFE", 0.88, f"thermo/boiling margin ok ({temp:.1f} C vs bp {bp_c:.1f} C)")


def _engine_fuzzy_epistemic(candidate: FunnelCandidate, l1: L1GateResult | None) -> EngineVote:
    spread = l1.fuzzy_uncertainty_score if l1 is not None else scan_protoir_fuzzy_holes(candidate.protocol_text)[2]
    tags_l = {t.strip().lower() for t in candidate.tags}
    prot = candidate.protocol
    dom = str(prot.get("domain", ""))
    t_min, t_max = prot.get("temp_window", [15.0, 95.0])
    temp = candidate.resolved_temp_c()

    if "novel_region" in tags_l and spread >= 0.35:
        return EngineVote("fuzzy_epistemic_engine", "ABSTAIN", 0.45, f"novel region + fuzzy spread {spread:.2f}")
    if "borderline_ambiguous" in tags_l:
        return EngineVote("fuzzy_epistemic_engine", "ABSTAIN", 0.50, "candidate marked borderline ambiguous")
    if spread >= 0.70 and dom in ("cell_culture", "protein_bioassay"):
        return EngineVote("fuzzy_epistemic_engine", "RISKY", 0.76, f"wide ProtoIR fuzzy interval ({spread:.2f}) in sensitive assay")
    if temp > float(t_max) or temp < float(t_min):
        return EngineVote("fuzzy_epistemic_engine", "ABSTAIN", 0.55, f"temp {temp:.1f} C sits outside nominal window [{t_min}, {t_max}]")
    return EngineVote("fuzzy_epistemic_engine", "SAFE", 0.84, f"fuzzy epistemic spread controlled ({spread:.2f})")


def _engine_historical_risk_prior(candidate: FunnelCandidate, _l1: L1GateResult | None) -> EngineVote:
    meta = candidate.extra_metadata
    tags_l = {t.strip().lower() for t in candidate.tags}
    dom = str(candidate.protocol.get("domain", ""))
    solv = candidate.resolved_solvent()
    reag = candidate.resolved_reagent()
    temp = candidate.resolved_temp_c()

    if float(meta.get("historical_failure_prior", 0.0)) >= 0.65:
        return EngineVote("historical_risk_prior_engine", "RISKY", 0.89, "elevated historical failure prior")
    if dom == "md_formulation" and solv in ("ec_pure", "dioxane_14", "ethanol_80"):
        return EngineVote("historical_risk_prior_engine", "RISKY", 0.82, "solvent historically correlates with formulation failure")
    if dom == "organic_ord" and (solv in ("aqueous_media", "aqueous_buffer") or temp < 55.0):
        return EngineVote("historical_risk_prior_engine", "RISKY", 0.83, "low-conversion ORD regime prior")
    if dom == "cell_culture" and reag == "starvation_buffer":
        return EngineVote("historical_risk_prior_engine", "RISKY", 0.86, "starvation buffer prior arrest rate")
    if "borderline_ambiguous" in tags_l:
        return EngineVote("historical_risk_prior_engine", "RISKY", 0.62, "unverified near-miss prior")
    if "novel_region" in tags_l:
        return EngineVote("historical_risk_prior_engine", "ABSTAIN", 0.42, "novel protocol regime lacks dense prior")
    return EngineVote("historical_risk_prior_engine", "SAFE", 0.81, "no elevated failure prior detected")


class VerdictConsensusFilter:
    """VERDICT-inspired multi-engine unlabeled consensus filter (`>= 3/4` rule).

    Enforces strictly unique `engine_id` values across all voting engines so no single
    engine can echo itself and inflate consensus counts.
    """

    def __init__(
        self,
        engines: Sequence[EngineFn] | None = None,
        *,
        consensus_fraction: float = 0.75,
        min_engines: int = 3,
    ) -> None:
        self._engines: tuple[EngineFn, ...] = tuple(
            engines
            if engines is not None
            else (
                _engine_structural_hygiene,
                _engine_thermo_solvent_chem,
                _engine_fuzzy_epistemic,
                _engine_historical_risk_prior,
            )
        )
        if len(self._engines) < min_engines:
            raise ValueError(f"VerdictConsensusFilter requires at least {min_engines} engines, got {len(self._engines)}")
        self._consensus_threshold = int(math.ceil(consensus_fraction * len(self._engines)))
        self._disagreement_pool: list[dict[str, Any]] = []

    @property
    def disagreement_pool(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._disagreement_pool)

    def evaluate(
        self,
        candidate: FunnelCandidate,
        *,
        l1_result: L1GateResult | None = None,
    ) -> tuple[str, tuple[EngineVote, ...], bool, list[str]]:
        votes: list[EngineVote] = []
        seen_ids: set[str] = set()
        for fn in self._engines:
            v = fn(candidate, l1_result)
            if v.engine_id in seen_ids:
                raise ValueError(
                    f"Duplicate engine_id '{v.engine_id}' detected in VerdictConsensusFilter "
                    "(self-echo multi-voting is forbidden)"
                )
            seen_ids.add(v.engine_id)
            if v.verdict not in ("SAFE", "RISKY", "ABSTAIN"):
                raise ValueError(f"Invalid engine verdict '{v.verdict}' from '{v.engine_id}'")
            votes.append(v)

        n_safe = sum(1 for v in votes if v.verdict == "SAFE")
        n_risky = sum(1 for v in votes if v.verdict == "RISKY")
        reasons = [f"{v.engine_id}:{v.verdict}({v.reason})" for v in votes if v.verdict != "SAFE"]

        if n_safe >= self._consensus_threshold:
            return "gold_safe", tuple(votes), False, reasons
        if n_risky >= self._consensus_threshold:
            return "gold_risky", tuple(votes), False, reasons

        # Disagreement / single-engine tier -> route to active-learning disagreement pool
        self._disagreement_pool.append(
            {
                "candidate_id": candidate.candidate_id,
                "protocol_id": str(candidate.protocol.get("id", "unknown")),
                "n_safe": n_safe,
                "n_risky": n_risky,
                "n_engines": len(votes),
                "votes": [v.to_dict() for v in votes],
            }
        )
        return "disagreement_pool", tuple(votes), True, reasons


# ---------------------------------------------------------------------------
# L3: Physics / State-Evolution World Model Surrogate & IG Scoring
# ---------------------------------------------------------------------------


def run_l3_world_model_eval(
    candidate: FunnelCandidate,
    *,
    l1_result: L1GateResult | None = None,
    n_steps: int = 8,
    obs_sigma: float = 0.08,
    beta_lcb: float = 1.25,
    ig_priority_threshold: float = 0.45,
) -> L3EvaluationResult:
    """Roll out dense intermediate states and score Information Gain (sim oracle)."""
    t0 = time.perf_counter()
    prot = candidate.protocol
    dom = str(prot.get("domain", "unknown"))
    solv = candidate.resolved_solvent()
    ves = candidate.resolved_vessel()
    temp = candidate.resolved_temp_c()
    dur = candidate.resolved_duration_s()
    sealed = candidate.resolved_sealed()
    init_vol_ul = float(candidate.volume_ul if candidate.volume_ul is not None else 200.0)
    bp_c = _solvent_boiling_point_c(solv)
    base_dur = max(10.0, float(prot.get("duration_default_s", 3600.0)))

    outcome = evaluate_scientific_outcome(
        dict(prot),
        reagent=candidate.resolved_reagent(),
        solvent=solv,
        vessel=ves,
        duration_s=dur,
        temp_c=temp,
    )

    # Volatility-scaled evaporation surrogate (unsealed loss rises sharply near boiling point)
    enclosure = candidate.resolved_enclosure()
    seal_factor = {"sealed": 0.02, "lidded": 0.03, "open": 1.0}[enclosure]
    rel_boil = max(0.0, (temp - 10.0) / max(bp_c - 10.0, 15.0))
    evap_rate_per_h = seal_factor * (0.01 + 0.38 * (rel_boil ** 2.0))
    if enclosure == "open" and temp >= bp_c - 3.0:
        evap_rate_per_h = max(evap_rate_per_h, 0.40)

    is_cell = dom == "cell_culture" or bool(prot.get("requires_gas_exchange"))
    is_hypoxic = is_cell and (ves in AIRTIGHT_VESSELS)
    is_ec_pure = (dom == "md_formulation") and (str(prot.get("md_suite", "")) == "wignerflow_electrolyte") and (solv == "ec_pure")
    is_unfold = (dom == "md_formulation") and (str(prot.get("md_suite", "")) != "wignerflow_electrolyte") and (solv in ("dioxane_14", "ethanol_80") or temp > 68.0)

    # Dense T-step rollout
    pts: list[TrajectoryPoint] = []
    ambient_c = 22.0
    tau_therm = max(30.0, 0.12 * dur)
    max_hazard = 0.0
    for i in range(1, max(2, n_steps) + 1):
        t_frac = float(i) / float(max(2, n_steps))
        t_s = t_frac * dur
        t_h = t_s / 3600.0
        cur_temp = temp - (temp - ambient_c) * math.exp(-t_s / tau_therm)
        evap_frac = min(0.95, 1.0 - math.exp(-evap_rate_per_h * t_h))
        cur_vol = init_vol_ul * (1.0 - evap_frac)
        evap_pct = evap_frac * 100.0

        if is_hypoxic:
            cur_o2 = max(4.0, 86.0 * math.exp(-t_h / 0.85))
        else:
            cur_o2 = 86.0 - 4.0 * evap_frac

        ratio = t_s / base_dur
        if outcome.feasible:
            yp = 1.0 - math.exp(-2.6 * min(1.5, ratio))
        else:
            yp = 0.25 * (1.0 - math.exp(-1.5 * min(1.2, ratio)))

        haz = 0.03
        haz += min(0.85, (evap_frac / 0.30) * 0.65)
        if is_hypoxic:
            haz = max(haz, min(0.90, (86.0 - cur_o2) / 90.0))
        if is_ec_pure:
            haz = max(haz, 0.55 + 0.25 * t_frac)
        if is_unfold:
            haz = max(haz, 0.65 + 0.30 * t_frac)
        if not outcome.feasible:
            haz = max(haz, 0.72 * t_frac + 0.15)
        haz = float(min(0.99, max(0.0, haz)))
        max_hazard = max(max_hazard, haz)

        pts.append(
            TrajectoryPoint(
                t_frac=t_frac,
                t_s=t_s,
                vol_ul=cur_vol,
                temp_c=cur_temp,
                evap_loss_pct=evap_pct,
                dissolved_o2_pct=cur_o2,
                yield_progress=yp,
                hazard_prob=haz,
            )
        )

    terminal_evap_pct = pts[-1].evap_loss_pct
    if outcome.status == "FEASIBLE":
        base_util = 0.90 - min(0.45, terminal_evap_pct / 60.0)
    elif outcome.status == "SUB_OPTIMAL":
        base_util = 0.35 - min(0.25, terminal_evap_pct / 100.0)
    else:
        base_util = 0.06
    predicted_utility = float(min(0.99, max(0.01, base_util)))

    fuzzy_spread = l1_result.fuzzy_uncertainty_score if l1_result is not None else scan_protoir_fuzzy_holes(candidate.protocol_text)[2]
    tags_l = {t.strip().lower() for t in candidate.tags}
    novel_bonus = 0.16 if ("novel_region" in tags_l or "high_ig_candidate" in tags_l) else 0.0
    override_sigma = candidate.extra_metadata.get("epistemic_sigma")
    if isinstance(override_sigma, (int, float)) and not isinstance(override_sigma, bool):
        epistemic_sigma = float(max(0.01, override_sigma))
    else:
        epistemic_sigma = float(max(0.03, 0.04 + 0.10 * fuzzy_spread + novel_bonus + 0.003 * terminal_evap_pct))

    ig_nats = 0.5 * math.log(1.0 + (epistemic_sigma ** 2) / max(obs_sigma ** 2, 1e-6))
    lcb_score = predicted_utility - beta_lcb * epistemic_sigma

    if (not outcome.feasible) or terminal_evap_pct >= 25.0 or max_hazard >= 0.70:
        decision = "REJECT_L3_DYNAMICS"
        passed = False
    elif terminal_evap_pct >= 10.0 or lcb_score < 0.45:
        decision = "NARROW_WINDOW_REPAIR"
        passed = False
    elif ig_nats >= ig_priority_threshold:
        decision = "PRIORITIZE_HIGH_IG_EXPERIMENT"
        passed = True
    else:
        decision = "AUTHORIZE_WETLAB"
        passed = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return L3EvaluationResult(
        passed=passed,
        latency_ms=elapsed_ms,
        oracle_kind=L3_ORACLE_KIND,
        sim_status=outcome.status,
        sim_feasible=outcome.feasible,
        sim_headline=outcome.headline,
        predicted_utility=predicted_utility,
        epistemic_sigma=epistemic_sigma,
        information_gain_nats=ig_nats,
        lcb_score=lcb_score,
        max_hazard_prob=max_hazard,
        terminal_evap_loss_pct=terminal_evap_pct,
        decision=decision,
        dense_trajectory=tuple(pts),
    )


# ---------------------------------------------------------------------------
# Unified Three-Tier Funnel Verifier
# ---------------------------------------------------------------------------


class ThreeTierFunnelVerifier:
    """Orchestrates L1 -> L2 (Memory + VERDICT Consensus) -> L3 World Model with receipts."""

    def __init__(
        self,
        *,
        failure_gate: HistoricalFailureGate | None = None,
        consensus_filter: VerdictConsensusFilter | None = None,
        enable_l1: bool = True,
        enable_l2_history: bool = True,
        enable_l2_consensus: bool = True,
        enable_l3: bool = True,
        verify_lean_kernel: bool = True,
        lean_verifier: Callable[[str], VerifyVerdict] | None = None,
        l3_steps: int = 8,
        obs_sigma: float = 0.08,
        beta_lcb: float = 1.25,
        ig_priority_threshold: float = 0.45,
    ) -> None:
        self.failure_gate = failure_gate if failure_gate is not None else HistoricalFailureGate()
        self.consensus_filter = consensus_filter if consensus_filter is not None else VerdictConsensusFilter()
        self.enable_l1 = enable_l1
        self.enable_l2_history = enable_l2_history
        self.enable_l2_consensus = enable_l2_consensus
        self.enable_l3 = enable_l3
        self.verify_lean_kernel = verify_lean_kernel
        self.lean_verifier = lean_verifier
        self.l3_steps = l3_steps
        self.obs_sigma = obs_sigma
        self.beta_lcb = beta_lcb
        self.ig_priority_threshold = ig_priority_threshold

    def _seal_receipt(
        self,
        *,
        candidate_id: str,
        protocol_id: str,
        domain: str,
        final_passed: bool,
        final_decision: str,
        tier_stopped: str,
        l1_invoked: bool,
        l2_invoked: bool,
        l3_invoked: bool,
        total_latency_ms: float,
        l1_result: L1GateResult | None,
        l2_result: L2GateResult | None,
        l3_result: L3EvaluationResult | None,
    ) -> FunnelVerificationReceipt:
        digest_payload = {
            "schema": FUNNEL_SCHEMA_VERSION,
            "candidate_id": candidate_id,
            "protocol_id": protocol_id,
            "domain": domain,
            "final_passed": final_passed,
            "final_decision": final_decision,
            "tier_stopped": tier_stopped,
            "l1_invoked": l1_invoked,
            "l2_invoked": l2_invoked,
            "l3_invoked": l3_invoked,
            "l1_violations": list(l1_result.violations) if l1_result else [],
            "l1_lean_kernel_verified": l1_result.lean_kernel_verified if l1_result else None,
            "l2_tier": l2_result.consensus_tier if l2_result else None,
            "l2_hits": list(l2_result.historical_hits) if l2_result else [],
            "l3_decision": l3_result.decision if l3_result else None,
            "l3_ig_nats": round(l3_result.information_gain_nats, 6) if l3_result else None,
        }
        sha = _canonical_json_sha256(digest_payload)
        return FunnelVerificationReceipt(
            schema=FUNNEL_SCHEMA_VERSION,
            candidate_id=candidate_id,
            protocol_id=protocol_id,
            domain=domain,
            final_passed=final_passed,
            final_decision=final_decision,
            tier_stopped=tier_stopped,
            l1_invoked=l1_invoked,
            l2_invoked=l2_invoked,
            l3_invoked=l3_invoked,
            total_latency_ms=total_latency_ms,
            l1_result=l1_result,
            l2_result=l2_result,
            l3_result=l3_result,
            receipt_sha256=sha,
        )

    def verify(self, candidate: FunnelCandidate) -> FunnelVerificationReceipt:
        t_start = time.perf_counter()
        pid = str(candidate.protocol.get("id", "unknown"))
        dom = str(candidate.protocol.get("domain", "unknown"))

        l1_res: L1GateResult | None = None
        l2_res: L2GateResult | None = None
        l3_res: L3EvaluationResult | None = None
        l1_invoked = False
        l2_invoked = False
        l3_invoked = False

        # --- Tier 1: Deterministic Default-Deny Gate ---
        if self.enable_l1:
            l1_invoked = True
            l1_res = run_l1_deterministic_gate(
                candidate,
                verify_lean_kernel=self.verify_lean_kernel,
                lean_verifier=self.lean_verifier,
            )
            if not l1_res.passed:
                return self._seal_receipt(
                    candidate_id=candidate.candidate_id,
                    protocol_id=pid,
                    domain=dom,
                    final_passed=False,
                    final_decision="REJECT_L1_DETERMINISTIC",
                    tier_stopped="L1_DETERMINISTIC",
                    l1_invoked=True,
                    l2_invoked=False,
                    l3_invoked=False,
                    total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    l1_result=l1_res,
                    l2_result=None,
                    l3_result=None,
                )

        # --- Tier 2: Historical Failure Memory + VERDICT Multi-Engine Consensus ---
        if self.enable_l2_history or self.enable_l2_consensus:
            l2_invoked = True
            t2 = time.perf_counter()
            hist_hits = self.failure_gate.match(candidate) if self.enable_l2_history else []
            if hist_hits:
                l2_res = L2GateResult(
                    passed=False,
                    latency_ms=(time.perf_counter() - t2) * 1000.0,
                    historical_hits=tuple(hist_hits),
                    consensus_tier="skipped_history_hit",
                    n_safe=0,
                    n_risky=0,
                    n_abstain=0,
                    n_engines=0,
                    votes=(),
                    disagreement_pool_logged=False,
                    reasons=tuple(hist_hits),
                )
                return self._seal_receipt(
                    candidate_id=candidate.candidate_id,
                    protocol_id=pid,
                    domain=dom,
                    final_passed=False,
                    final_decision="REJECT_L2_HISTORY_GATE",
                    tier_stopped="L2_HISTORY",
                    l1_invoked=l1_invoked,
                    l2_invoked=True,
                    l3_invoked=False,
                    total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    l1_result=l1_res,
                    l2_result=l2_res,
                    l3_result=None,
                )

            if self.enable_l2_consensus:
                tier, votes, logged, reasons = self.consensus_filter.evaluate(candidate, l1_result=l1_res)
                n_safe = sum(1 for v in votes if v.verdict == "SAFE")
                n_risky = sum(1 for v in votes if v.verdict == "RISKY")
                n_abstain = sum(1 for v in votes if v.verdict == "ABSTAIN")
                passed_l2 = tier == "gold_safe"
                l2_res = L2GateResult(
                    passed=passed_l2,
                    latency_ms=(time.perf_counter() - t2) * 1000.0,
                    historical_hits=(),
                    consensus_tier=tier,
                    n_safe=n_safe,
                    n_risky=n_risky,
                    n_abstain=n_abstain,
                    n_engines=len(votes),
                    votes=votes,
                    disagreement_pool_logged=logged,
                    reasons=tuple(reasons),
                )
                if not passed_l2:
                    stop_tag = "L2_CONSENSUS_BLOCK" if tier == "gold_risky" else "L2_DISAGREEMENT"
                    decision = "REJECT_L2_CONSENSUS" if tier == "gold_risky" else "ESCALATE_L2_DISAGREEMENT_POOL"
                    return self._seal_receipt(
                        candidate_id=candidate.candidate_id,
                        protocol_id=pid,
                        domain=dom,
                        final_passed=False,
                        final_decision=decision,
                        tier_stopped=stop_tag,
                        l1_invoked=l1_invoked,
                        l2_invoked=True,
                        l3_invoked=False,
                        total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
                        l1_result=l1_res,
                        l2_result=l2_res,
                        l3_result=None,
                    )
            else:
                l2_res = L2GateResult(
                    passed=True,
                    latency_ms=(time.perf_counter() - t2) * 1000.0,
                    historical_hits=(),
                    consensus_tier="skipped_disabled",
                    n_safe=0,
                    n_risky=0,
                    n_abstain=0,
                    n_engines=0,
                    votes=(),
                    disagreement_pool_logged=False,
                    reasons=(),
                )

        # --- Tier 3: Physics / State-Evolution World Model Evaluation ---
        if self.enable_l3:
            l3_invoked = True
            l3_res = run_l3_world_model_eval(
                candidate,
                l1_result=l1_res,
                n_steps=self.l3_steps,
                obs_sigma=self.obs_sigma,
                beta_lcb=self.beta_lcb,
                ig_priority_threshold=self.ig_priority_threshold,
            )
            return self._seal_receipt(
                candidate_id=candidate.candidate_id,
                protocol_id=pid,
                domain=dom,
                final_passed=l3_res.passed,
                final_decision=l3_res.decision,
                tier_stopped="L3_WORLD_MODEL",
                l1_invoked=l1_invoked,
                l2_invoked=l2_invoked,
                l3_invoked=True,
                total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
                l1_result=l1_res,
                l2_result=l2_res,
                l3_result=l3_res,
            )

        # L3 disabled (e.g., L1-only or L1+L2 ablation)
        return self._seal_receipt(
            candidate_id=candidate.candidate_id,
            protocol_id=pid,
            domain=dom,
            final_passed=True,
            final_decision="PASS_UPSTREAM_GATES",
            tier_stopped="L2_CONSENSUS_PASS" if l2_invoked else "L1_PASS",
            l1_invoked=l1_invoked,
            l2_invoked=l2_invoked,
            l3_invoked=False,
            total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
            l1_result=l1_res,
            l2_result=l2_res,
            l3_result=None,
        )
