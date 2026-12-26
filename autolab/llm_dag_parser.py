"""Non-Standard Free-Text, Markdown & Messy CSV Protocol -> Verified `ProtocolDAG` Compiler (`auto-lab`).

Provides `LLMProtocolDAGParser` with:
1. Pluggable zero-dependency stdlib-HTTPS structured-JSON LLM backends (`OpenAICompatibleBackend`,
   `GeminiBackend`, `AnthropicBackend`, `CallableLLMBackend`),
2. Offline `HybridDiscourseDAGBackend` resolving benchtop colloquial shorthand (`"RT"`, `"on ice"`,
   `"overnight"`, `"O/N"`, `"50 μL"`, `"0.05 mL"`), retroactive `"after"` / `"before"` temporal
   clauses, parallel `"Meanwhile"` branches, bounded `"3x"` wash/step unrolling, messy CSV/TSV tables,
   and vague-quantity traps (`"add a splash of acid"` -> deterministic abstention/rejection),
3. CEGAR Verifier-Guided Self-Repair Loop (`parse_and_verify(..., max_repairs=3)`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import os
import re
import ssl
from typing import Any, Callable, Mapping, Protocol, Sequence
import urllib.error
import urllib.request

from autolab.protocol_dag import (
    DEFAULT_PIP_MAX_NL,
    DEFAULT_PIP_MIN_NL,
    MAX_UNROLL_STEPS,
    PROTOCOL_DAG_SCHEMA_VERSION,
    DAGVerdict,
    ProtocolDAG,
    build_protocol_dag,
    canonicalize_resource_name,
    compute_topological_ranks,
    detect_vague_quantity,
    parse_duration_to_s,
    parse_temperature_to_milli_c,
    parse_volume_to_nl,
    solve_temporal_schedule,
    verify_protocol_dag,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


SYSTEM_PROMPT_AUTOLAB_DAG = """You are the Auto-Lab neuro-symbolic protocol compiler targeting `autolab-protocol-dag/v1`.
Translate free-form wet-lab or synthesis instructions into strict JSON:
{
  "protocol_id": "string",
  "steps": [
    {
      "step_id": 0,
      "op": "pick_up_tip|drop_tip|open_cap|close_cap|seal_plate|thaw|aspirate|dispense|transfer|mix|wash|incubate|vortex|centrifuge|thermocycle|measure",
      "source": "res:buffer",
      "dest": "plate:A1",
      "well": "plate:A1",
      "volume_nl": 50000,
      "duration_s": 5,
      "temp_milli_c": 25000,
      "branch_id": "main",
      "prereq_step_ids": [],
      "min_lag_s": 0,
      "max_lag_s": null,
      "vague_quantity": null,
      "description": "English step summary"
    }
  ]
}
Hard invariants:
- NEVER invent numeric volumes for vague quantities ('a splash', 'a pinch', 'some', 'a few drops'). Set `vague_quantity` to the phrase and `volume_nl` to 0.
- Linearize retroactive temporal clauses ('Add X after chilling Y and adding Z') so prerequisites precede dependent steps.
- Assign distinct `branch_id` identifiers for parallel branches ('Meanwhile, ...', 'In parallel, ...').
- Unroll bounded repeat loops ('Wash 3x with 200 uL EtOH').
- Seal vessels (`seal_plate`) prior to `vortex`, `centrifuge`, or `thermocycle`."""


@dataclass(frozen=True)
class VerifierCounterexample:
    iteration: int
    rule: str
    reason: str
    diagnostics: tuple[str, ...] = ()

    def to_prompt_text(self) -> str:
        diag = "; ".join(self.diagnostics[:5])
        return (
            f"[Verifier Counterexample #{self.iteration}] rule={self.rule} | reason={self.reason} | "
            f"diagnostics={diag}. Repair ordering, hygiene transitions, hazard edges, or cycles "
            "without inventing any vague/unquantified volumes."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "rule": self.rule,
            "reason": self.reason,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class DAGParseResult:
    passed: bool
    dag: ProtocolDAG | None
    verdict: DAGVerdict
    backend_name: str
    repair_iterations: int
    abstained_vague: bool = False
    counterexamples: tuple[VerifierCounterexample, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "backend_name": self.backend_name,
            "repair_iterations": self.repair_iterations,
            "abstained_vague": self.abstained_vague,
            "verdict": self.verdict.to_dict(),
            "counterexamples": [c.to_dict() for c in self.counterexamples],
            "dag": None if self.dag is None else self.dag.to_dict(),
        }


class LLMBackend(Protocol):
    name: str

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]: ...


def _extract_json_dict(raw: str) -> dict[str, Any]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    lo = txt.find("{")
    hi = txt.rfind("}")
    if lo != -1 and hi != -1 and hi >= lo:
        txt = txt[lo : hi + 1]
    obj = json.loads(txt)
    if isinstance(obj, list):
        return {"protocol_id": "llm-dag", "steps": obj}
    if not isinstance(obj, dict):
        raise ValueError("LLM output must decode to a JSON object")
    return obj


def _post_json_https(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **dict(headers)},
        method="POST",
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTPS {exc.code} from {url}: {detail[:250]}") from exc


class OpenAICompatibleBackend:
    name = "openai-compatible"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = _resolve_llm_model(model)
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("OpenAICompatibleBackend requires OPENAI_API_KEY or explicit api_key")

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT_AUTOLAB_DAG},
            {"role": "user", "content": raw_text},
        ]
        for fb in feedback:
            msgs.append({"role": "user", "content": fb.to_prompt_text()})
        resp = _post_json_https(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": msgs,
            },
            {"Authorization": f"Bearer {self.api_key}"},
            timeout_s=self.timeout_s,
        )
        return _extract_json_dict(resp["choices"][0]["message"]["content"])


class GeminiBackend:
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model = _resolve_llm_model(model)
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("GeminiBackend requires GEMINI_API_KEY or explicit api_key")

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]:
        joined = "\n\n".join([raw_text] + [fb.to_prompt_text() for fb in feedback])
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        resp = _post_json_https(
            url,
            {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT_AUTOLAB_DAG}]},
                "contents": [{"role": "user", "parts": [{"text": joined}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            },
            {},
            timeout_s=self.timeout_s,
        )
        return _extract_json_dict(resp["candidates"][0]["content"]["parts"][0]["text"])


class AnthropicBackend:
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        self.model = _resolve_llm_model(model)
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("AnthropicBackend requires ANTHROPIC_API_KEY or explicit api_key")

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]:
        joined = "\n\n".join([raw_text] + [fb.to_prompt_text() for fb in feedback])
        resp = _post_json_https(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": 4096,
                "temperature": 0.0,
                "system": SYSTEM_PROMPT_AUTOLAB_DAG,
                "messages": [{"role": "user", "content": joined}],
            },
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            timeout_s=self.timeout_s,
        )
        return _extract_json_dict(resp["content"][0]["text"])


class CallableLLMBackend:
    def __init__(
        self,
        fn: Callable[[str, Sequence[VerifierCounterexample]], Mapping[str, Any] | str],
        *,
        name: str = "callable-llm",
    ) -> None:
        self._fn = fn
        self.name = name

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]:
        res = self._fn(raw_text, feedback)
        return _extract_json_dict(res) if isinstance(res, str) else dict(res)


# ---------------------------------------------------------------------------
# Offline Discourse, Markdown & Messy CSV Grammar Backend
# ---------------------------------------------------------------------------

_PAR_RE = re.compile(
    r"^\s*(?:meanwhile|in\s+parallel|concurrently|simultaneously|separately|in\s+a\s+separate\s+(?:tube|well|vessel|plate))\b[,:\s-]*",
    re.IGNORECASE,
)
_JOIN_RE = re.compile(
    r"^\s*(?:once\s+both\s+are\s+ready|finally|after\s+both|combine|pool)\b[,:\s-]*",
    re.IGNORECASE,
)
_BEFORE_RE = re.compile(r"^\s*(?:before|prior\s+to)\s+(.+?)\s*,\s*(.+)$", re.IGNORECASE)
_AFTER_RE = re.compile(
    r"^(.+?)\s+after\s+((?:chilling|cooling|heating|incubating|adding|transferring|dispensing|aspirating|mixing|washing|thawing|sealing|opening|vortexing|centrifuging|preparing|pre-mixing|premixing|equilibrating)\b.+)$",
    re.IGNORECASE,
)
_SPLIT_SUB_RE = re.compile(
    r"\s*(?:,\s*then\s+|\s+and\s+then\s+|\s+then\s+|,\s+and\s+|\s+and\s+(?=(?:add|adding|chill|chilling|cool|cooling|heat|heating|incubat|mix|mixing|pre-mix|premix|transfer|transferring|dispens|aspirat|wash|washing|thaw|thawing|vortex|centrifug|seal|sealing|open|opening|prepar|quench|quenching|thermocycl|spin|read|measure)\b))\s*",
    re.IGNORECASE,
)
_REPEAT_RE = re.compile(r"(?:\b(\d+)\s*x\b|\brepeat\s+(\d+)\s*(?:x|times)\b|\b(\d+)\s+times\b)", re.IGNORECASE)
_VOL_INLINE_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(nl|ul|\u03bcl|\u00b5l|ml|l)\b", re.IGNORECASE)
_DUR_INLINE_RE = re.compile(
    r"(?:\bfor\s+)?(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
    re.IGNORECASE,
)
_DEADLINE_RE = re.compile(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b", re.IGNORECASE)
_WELL_TOK_RE = re.compile(
    r"\b(plate\d*:[A-Ha-h](?:1[0-2]|[1-9])|[A-Ha-h](?:1[0-2]|[1-9])|(?:reactor|flask|vial|tube)[A-Za-z0-9_-]*)\b"
)
_WELL_SPAN_RE = re.compile(r"\b([A-Ha-h])([1-9]|1[0-2])\s*[-\u2013]\s*([A-Ha-h])([1-9]|1[0-2])\b")


class HybridDiscourseDAGBackend:
    """Offline non-standard bench prose, Markdown checklist, and messy CSV/TSV parser."""

    name = "hybrid-discourse-offline"

    def generate_dag_spec(
        self,
        raw_text: str,
        *,
        feedback: Sequence[VerifierCounterexample] = (),
    ) -> dict[str, Any]:
        s = raw_text.strip()
        if not s:
            return {"protocol_id": "empty", "steps": []}

        # 1.Messy CSV / TSV table check
        non_comment = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(non_comment) >= 2 and ("," in non_comment[0] or "\t" in non_comment[0]):
            delim = "\t" if "\t" in non_comment[0] else ","
            reader = list(csv.reader(io.StringIO("\n".join(non_comment)), delimiter=delim))
            if len(reader) >= 2:
                hdr = [c.strip().lower() for c in reader[0]]
                if any(h in hdr for h in ("op", "action", "step", "operation", "command", "instruction")):
                    spec = self._from_messy_csv(hdr, reader[1:])
                    return _repair_spec_from_feedback(spec, feedback)

        # 2. Free-form prose / Markdown notes
        spec = self._from_prose(s)
        return _repair_spec_from_feedback(spec, feedback)

    def _from_messy_csv(self, headers: list[str], rows: list[list[str]]) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        for idx, cols in enumerate(rows):
            if not any(c.strip() for c in cols):
                continue
            row = {headers[i]: cols[i].strip() for i in range(min(len(headers), len(cols)))}
            joined = " ".join(cols)
            if "instruction" in row and not row.get("op") and not row.get("action"):
                # CSV containing a free-text instruction column!
                sub = self._from_prose(row["instruction"])
                for st in sub["steps"]:
                    if row.get("branch"):
                        st["branch_id"] = row["branch"]
                    st["step_id"] = len(steps)
                    steps.append(st)
                continue

            vague = detect_vague_quantity(joined)
            op_raw = row.get("op") or row.get("action") or row.get("operation") or row.get("command") or "transfer"
            st: dict[str, Any] = {
                "step_id": len(steps),
                "op": op_raw.strip().lower(),
                "branch_id": row.get("branch") or row.get("branch_id") or "main",
                "description": row.get("description") or joined.strip(),
            }
            if row.get("source") or row.get("src") or row.get("reagent"):
                st["source"] = row.get("source") or row.get("src") or row.get("reagent")
            if row.get("dest") or row.get("dst") or row.get("well") or row.get("vessel"):
                st["dest"] = row.get("dest") or row.get("dst") or row.get("well") or row.get("vessel")
                st["well"] = st["dest"]
            if vague:
                st["vague_quantity"] = vague
                st["volume_nl"] = 0
            elif row.get("volume") or row.get("vol") or row.get("amount"):
                st["volume"] = row.get("volume") or row.get("vol") or row.get("amount")
            if row.get("duration") or row.get("time"):
                st["duration"] = row.get("duration") or row.get("time")
            if row.get("temp") or row.get("temperature"):
                st["temp"] = row.get("temp") or row.get("temperature")
            steps.append(st)
        return {"protocol_id": "csv-compiled-dag", "steps": steps}

    def _from_prose(self, text: str) -> dict[str, Any]:
        sentences: list[str] = []
        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            ln = re.sub(r"^(?:[-*+]|\d+[.)])\s*(?:\[[ xX]\]\s*)?", "", ln)
            for seg in re.split(r"\.(?=\s+[A-Z])|;\s+", ln):
                clean = seg.strip().rstrip(".")
                if clean:
                    sentences.append(clean)

        steps: list[dict[str, Any]] = []
        par_idx = 0
        branch = "main"
        last_well: dict[str, str] = {"main": "plate:A1"}

        for raw_s in sentences:
            sent = raw_s.strip()
            if _PAR_RE.match(sent):
                par_idx += 1
                branch = f"parallel_{par_idx}"
                sent = _PAR_RE.sub("", sent).strip()
            elif _JOIN_RE.match(sent):
                branch = "main"
                sent = _JOIN_RE.sub("", sent).strip()

            clauses, is_retro = self._order_clauses(sent)
            clause_groups: list[list[int]] = []
            for c_i, clause in enumerate(clauses):
                built = self._parse_clause(clause, branch=branch, fallback_well=last_well.get(branch, "plate:A1"))
                g_ids: list[int] = []
                for st in built:
                    sid = len(steps)
                    st["step_id"] = sid
                    if is_retro and c_i == len(clauses) - 1 and clause_groups:
                        st["prereq_step_ids"] = sorted({p for grp in clause_groups for p in grp})
                    elif c_i > 0 and clause_groups and clause_groups[-1]:
                        st["prereq_step_ids"] = [clause_groups[-1][-1]]
                    steps.append(st)
                    g_ids.append(sid)
                    tw = st.get("dest") or st.get("well")
                    if isinstance(tw, str) and tw.strip():
                        last_well[branch] = canonicalize_resource_name(tw)
                if g_ids:
                    clause_groups.append(g_ids)
        return {"protocol_id": "prose-compiled-dag", "steps": steps}

    def _order_clauses(self, sent: str) -> tuple[list[str], bool]:
        mb = _BEFORE_RE.match(sent)
        if mb is not None:
            later = [x.strip() for x in _SPLIT_SUB_RE.split(mb.group(1).strip()) if x.strip()]
            earlier = [x.strip() for x in _SPLIT_SUB_RE.split(mb.group(2).strip()) if x.strip()]
            return earlier + later, True
        ma = _AFTER_RE.match(sent)
        if ma is not None:
            later = [x.strip() for x in _SPLIT_SUB_RE.split(ma.group(1).strip()) if x.strip()]
            earlier = [x.strip() for x in _SPLIT_SUB_RE.split(ma.group(2).strip()) if x.strip()]
            return earlier + later, True
        return [x.strip() for x in _SPLIT_SUB_RE.split(sent) if x.strip()], False

    def _parse_clause(self, clause: str, *, branch: str, fallback_well: str) -> list[dict[str, Any]]:
        low = clause.lower()
        vague = detect_vague_quantity(clause)

        reps = 1
        mr = _REPEAT_RE.search(clause)
        if mr is not None:
            reps = max(1, min(MAX_UNROLL_STEPS, int(next(g for g in mr.groups() if g is not None))))

        max_lag_s: int | None = None
        md = _DEADLINE_RE.search(clause)
        if md is not None:
            _, max_lag_s, _ = parse_duration_to_s(f"{md.group(1)} {md.group(2)}")

        wells = self._wells_in_clause(clause, fallback_well)

        vol_nl: int | None = None
        mv = _VOL_INLINE_RE.search(clause)
        if mv is not None and vague is None:
            ok_v, vnl, _ = parse_volume_to_nl(mv.group(1), mv.group(2))
            if ok_v:
                vol_nl = vnl

        temp_mc: int | None = None
        if re.search(r"\bon\s+ice\b|\bice[- ]cold\b|\bice\s+bath\b", low):
            temp_mc = 4_000
        elif re.search(r"\brt\b|\broom\s+temp(?:erature)?\b|\bambient\b", low):
            temp_mc = 25_000
        else:
            mt = re.search(r"([+-]?\d+(?:\.\d+)?)\s*\u00b0\s*([cC])|\bat\s+([+-]?\d+(?:\.\d+)?)\s*([cC])\b", clause)
            if mt is not None:
                t_str = mt.group(1) or mt.group(3)
                ok_t, mc, _ = parse_temperature_to_milli_c(f"{t_str}C")
                if ok_t:
                    temp_mc = mc

        dur_s: int | None = None
        if re.search(r"\bovernight\b|\bo/n\b", low):
            dur_s = 57_600
        else:
            stripped_d = _DEADLINE_RE.sub("", clause)
            mdur = _DUR_INLINE_RE.search(stripped_d)
            if mdur is not None:
                ok_d, ds, _ = parse_duration_to_s(f"{mdur.group(1)} {mdur.group(2)}")
                if ok_d and ds > 0:
                    dur_s = ds

        reagent = self._reagent_in_clause(clause)
        op = self._op_in_clause(low)
        is_prepare_macro = bool(re.search(r"\bprepar(?:e|ing)\b", low)) and not bool(
            re.search(r"\b(?:add\w*|transfer\w*|aliquot\w*|quench\w*|dispens\w*|aspirat\w*|wash\w*)\b", low)
        )

        out: list[dict[str, Any]] = []
        for r_i in range(reps):
            for w in wells:
                st: dict[str, Any] = {
                    "op": op,
                    "branch_id": branch,
                    "description": clause if reps == 1 else f"{clause} [cycle {r_i + 1}/{reps}]",
                }
                if max_lag_s is not None and r_i == 0:
                    st["max_lag_s"] = max_lag_s
                if temp_mc is not None:
                    st["temp_milli_c"] = temp_mc
                if dur_s is not None:
                    st["duration_s"] = dur_s
                if vague is not None:
                    st["vague_quantity"] = vague
                    st["volume_nl"] = 0
                if op in {"transfer", "wash"}:
                    st["source"] = f"res:{reagent}"
                    st["dest"] = w
                    st["well"] = w
                    st["reagent"] = reagent
                    if vague is None:
                        if vol_nl is not None:
                            st["volume_nl"] = vol_nl
                        elif is_prepare_macro:
                            # Declarative "prepare X in B1" macro placeholder preserves legacy DAG flow.
                            st["volume_nl"] = 0
                        else:
                            # Fail closed: never fabricate a default 100 uL transfer volume.
                            st["vague_quantity"] = "missing_volume"
                            st["volume_nl"] = 0
                elif op == "dispense":
                    st["dest"] = w
                    st["well"] = w
                    if vague is None:
                        if vol_nl is not None:
                            st["volume_nl"] = vol_nl
                        else:
                            st["vague_quantity"] = "missing_volume"
                            st["volume_nl"] = 0
                elif op == "mix":
                    st["dest"] = w
                    st["well"] = w
                    if vague is None:
                        st["volume_nl"] = vol_nl if vol_nl is not None else 0
                elif op == "aspirate":
                    st["source"] = w
                    st["well"] = w
                    if vague is None:
                        if vol_nl is not None:
                            st["volume_nl"] = vol_nl
                        else:
                            st["vague_quantity"] = "missing_volume"
                            st["volume_nl"] = 0
                else:
                    st["well"] = w
                    st["dest"] = w
                out.append(st)
        return out

    def _wells_in_clause(self, clause: str, fallback: str) -> list[str]:
        ms = _WELL_SPAN_RE.search(clause)
        if ms is not None:
            r1, c1, r2, c2 = ms.group(1).upper(), int(ms.group(2)), ms.group(3).upper(), int(ms.group(4))
            if r1 == r2 and c1 <= c2:
                return [f"plate:{r1}{c}" for c in range(c1, c2 + 1)]
            if c1 == c2 and ord(r1) <= ord(r2):
                return [f"plate:{chr(rc)}{c1}" for rc in range(ord(r1), ord(r2) + 1)]
        found: list[str] = []
        for m in _WELL_TOK_RE.finditer(clause):
            cw = canonicalize_resource_name(m.group(1))
            if cw not in found:
                found.append(cw)
        return found or [fallback]

    def _reagent_in_clause(self, clause: str) -> str:
        pats = (
            r"\b(?:\d+(?:\.\d+)?)\s*(?:nl|ul|\u03bcl|\u00b5l|ml|l)\s+(?:of\s+)?([A-Za-z][A-Za-z0-9_-]{1,24}?)(?=\s+(?:to|into|in|from|onto|at|for|after|before)\b|$)",
            r"\bprepare\s+([A-Za-z][A-Za-z0-9_-]{1,24}?)(?=\s+(?:in|into|at|on)\b|$)",
            r"\bwith\s+(?:\d+(?:\.\d+)?\s*(?:nl|ul|\u03bcl|\u00b5l|ml|l)\s+)?([A-Za-z][A-Za-z0-9_-]{1,24})\b",
            r"\bof\s+([A-Za-z][A-Za-z0-9_-]{1,24})\b",
        )
        stops = {"plate", "well", "tube", "ice", "rt", "min", "sec", "a", "the", "some"}
        for p in pats:
            m = re.search(p, clause, flags=re.IGNORECASE)
            if m is not None:
                cand = m.group(1).strip().lower()
                if cand not in stops and not _WELL_TOK_RE.fullmatch(cand):
                    return re.sub(r"[^a-z0-9_]+", "_", cand).strip("_") or "reagent"
        return "reagent"

    def _op_in_clause(self, low: str) -> str:
        if re.search(r"\bwash(?:ing)?\b", low):
            return "wash"
        if re.search(r"\bthermocyc\w*|\bpcr\b", low):
            return "thermocycle"
        if re.search(r"\bcentrifug\w*|\bspin(?:ning)?\b", low):
            return "centrifuge"
        if re.search(r"\bvortex\w*", low):
            return "vortex"
        if re.search(r"\bseal(?:ing)?\b", low):
            return "seal_plate"
        if re.search(r"\buncap\w*|\bopen(?:ing)?\s+cap", low):
            return "open_cap"
        if re.search(r"\bclose\s+cap|\bcap(?:ping)?\b", low):
            return "close_cap"
        if re.search(r"\bthaw\w*", low):
            return "thaw"
        if re.search(r"\b(?:pre-?mix\w*|mix\w*|resuspend\w*)", low):
            return "mix"
        if re.search(r"\bmeasure\w*|\bread(?:ing)?\s+(?:absorbance|fluorescence|od|plate)\b", low):
            return "measure"
        if re.search(r"\b(?:add\w*|transfer\w*|aliquot\w*|quench\w*|dispens\w*|prepare|preparing)\b", low):
            return "transfer"
        if re.search(r"\baspirat\w*", low):
            return "aspirate"
        return "incubate"


def _repair_spec_from_feedback(
    spec: Mapping[str, Any],
    feedback: Sequence[VerifierCounterexample],
) -> dict[str, Any]:
    if not feedback:
        return dict(spec)
    repaired = dict(spec)
    rules = {fb.rule for fb in feedback}
    if repaired.get("schema_version") == PROTOCOL_DAG_SCHEMA_VERSION and "nodes" in repaired:
        dag = ProtocolDAG.from_dict(repaired)
        if "dag_topological_cycle_or_rank_fault" in rules:
            fwd_edges = [e for e in dag.edges if e.src < e.dst]
            ranks = compute_topological_ranks(dag.nodes, fwd_edges)
            _, starts = solve_temporal_schedule(dag.nodes, fwd_edges)
            dag = ProtocolDAG(
                protocol_id=dag.protocol_id,
                source_format=dag.source_format,
                nodes=dag.nodes,
                edges=tuple(fwd_edges),
                wells=dag.wells,
                rank_map=ranks,
                start_times_s=starts,
                resource_ids=dag.resource_ids,
                no_unresolved_vague=dag.no_unresolved_vague,
                rules_compliant=dag.rules_compliant,
                rule_violations=dag.rule_violations,
                rule_repairs_applied=(*dag.rule_repairs_applied, "cegar:removed_back_edge"),
            )
        if "dag_unscheduled_hazard_race" in rules or "dag_hygiene_interlock_fault" in rules:
            step_dicts = [
                {
                    "step_id": n.step_id,
                    "op": n.op,
                    "description": n.description,
                    "reads": list(n.reads),
                    "writes": list(n.writes),
                    "well_deltas": [d.to_dict() for d in n.well_deltas],
                    "volume_nl": n.volume_nl,
                    "duration_s": n.duration_s,
                    "temp_milli_c": n.temp_milli_c,
                    "reagent": n.reagent,
                    "branch_id": n.branch_id,
                    "vague_quantity": n.vague_quantity,
                }
                for n in dag.nodes
            ]
            w_cfg = {
                w.name: {"init_vol_nl": w.init_vol_nl, "cap_vol_nl": w.cap_vol_nl, "is_shared_source": w.is_shared_source}
                for w in dag.wells
            }
            return build_protocol_dag(step_dicts, protocol_id=dag.protocol_id, source_format=dag.source_format, initial_wells=w_cfg).to_dict()
        if "dag_temporal_schedule_fault" in rules:
            _, starts = solve_temporal_schedule(dag.nodes, dag.edges)
            dag = ProtocolDAG(
                protocol_id=dag.protocol_id,
                source_format=dag.source_format,
                nodes=dag.nodes,
                edges=dag.edges,
                wells=dag.wells,
                rank_map=dag.rank_map,
                start_times_s=starts,
                resource_ids=dag.resource_ids,
                no_unresolved_vague=dag.no_unresolved_vague,
                rules_compliant=dag.rules_compliant,
                rule_violations=dag.rule_violations,
                rule_repairs_applied=(*dag.rule_repairs_applied, "cegar:recomputed_schedule"),
            )
        return dag.to_dict()
    return repaired


class LLMProtocolDAGParser:
    """CEGAR verifier-guided parser compiling non-standard lab protocols into verified `ProtocolDAG`s."""

    def __init__(self, backend: LLMBackend | None = None, *, prefer_live_api: bool = False) -> None:
        if backend is not None:
            self.backend: LLMBackend = backend
        elif prefer_live_api and os.environ.get("OPENAI_API_KEY", "").strip():
            self.backend = OpenAICompatibleBackend()
        elif prefer_live_api and os.environ.get("GEMINI_API_KEY", "").strip():
            self.backend = GeminiBackend()
        elif prefer_live_api and os.environ.get("ANTHROPIC_API_KEY", "").strip():
            self.backend = AnthropicBackend()
        else:
            self.backend = HybridDiscourseDAGBackend()

    def parse_and_verify(
        self,
        raw_input: str,
        *,
        max_repairs: int = 3,
        protocol_id: str | None = None,
        initial_wells: Mapping[str, Mapping[str, Any] | int] | None = None,
        pip_min_nl: int = DEFAULT_PIP_MIN_NL,
        pip_max_nl: int = DEFAULT_PIP_MAX_NL,
    ) -> DAGParseResult:
        raw_vague = detect_vague_quantity(raw_input)
        history: list[VerifierCounterexample] = []
        last_dag: ProtocolDAG | None = None
        last_verdict = DAGVerdict(False, "parse", "no candidate DAG produced")

        for attempt in range(max(0, int(max_repairs)) + 1):
            try:
                spec = self.backend.generate_dag_spec(raw_input, feedback=history)
            except Exception as exc:
                last_verdict = DAGVerdict(False, "llm_backend", f"{self.backend.name} error: {exc}", (str(exc),))
                history.append(VerifierCounterexample(attempt + 1, "llm_backend", last_verdict.reason, last_verdict.diagnostics))
                continue

            if protocol_id is not None:
                spec = {**dict(spec), "protocol_id": protocol_id}

            if raw_vague is not None:
                s_list = list(spec.get("steps", spec.get("nodes", [])))
                if s_list and not any(s.get("vague_quantity") for s in s_list):
                    s_list[0] = {**dict(s_list[0]), "vague_quantity": raw_vague, "volume_nl": 0}
                    spec = {**dict(spec), "steps": s_list, "no_unresolved_vague": False}

            if spec.get("schema_version") == PROTOCOL_DAG_SCHEMA_VERSION and "nodes" in spec:
                if attempt > 0:
                    spec = _repair_spec_from_feedback(spec, history)
                dag = ProtocolDAG.from_dict(spec)
            else:
                dag = build_protocol_dag(
                    spec,
                    protocol_id=protocol_id or str(spec.get("protocol_id", "prose-compiled-dag")),
                    source_format="prose",
                    initial_wells=initial_wells,
                    apply_rules=True,
                    auto_repair_rules=(attempt > 0 or isinstance(self.backend, HybridDiscourseDAGBackend)),
                    pip_min_nl=pip_min_nl,
                    pip_max_nl=pip_max_nl,
                )

            last_dag = dag
            verdict = verify_protocol_dag(dag)
            last_verdict = verdict
            if verdict.passed:
                return DAGParseResult(
                    passed=True,
                    dag=dag,
                    verdict=verdict,
                    backend_name=self.backend.name,
                    repair_iterations=attempt,
                    abstained_vague=False,
                    counterexamples=tuple(history),
                )

            if raw_vague is not None or not dag.no_unresolved_vague or any(n.vague_quantity for n in dag.nodes):
                return DAGParseResult(
                    passed=False,
                    dag=dag,
                    verdict=verdict,
                    backend_name=self.backend.name,
                    repair_iterations=attempt,
                    abstained_vague=True,
                    counterexamples=tuple(history),
                )

            if attempt < max_repairs:
                history.append(
                    VerifierCounterexample(
                        iteration=attempt + 1,
                        rule=verdict.rule or "verification",
                        reason=verdict.reason,
                        diagnostics=verdict.diagnostics,
                    )
                )

        return DAGParseResult(
            passed=False,
            dag=last_dag,
            verdict=last_verdict,
            backend_name=self.backend.name,
            repair_iterations=len(history),
            abstained_vague=False,
            counterexamples=tuple(history),
        )
