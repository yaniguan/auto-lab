"""Identity erasure, class abstraction, numeric coarsening, and residual-identifier scanning.

This is the scrubbing pipeline behind promotion-gate clause G9. It turns a partition-scoped
Tier 2 reflection candidate into a Tier 3 *semantic invariant*: a class-level function
(governing law, causal mechanism, parameter scaling, validity envelope) that says nothing about
which specific compounds, samples, lots, operators, files, or instruments produced it.

Pipeline:

1. **Identity erasure** by allowlist projection: only the invariant fields below are copied;
   everything else in the candidate (sample ids, SMILES, lots, operator ids, raw events, paths,
   serials, timestamps) is dropped. Identity values found in the candidate are also collected
   so they can be searched for in the free-text fields that do survive.
2. **Class abstraction**: every occurrence of a reagent identity in free text is replaced by its
   reagent class term.
3. **Numeric coarsening**: validity envelopes are widened outward to physically meaningful bins
   and parameter scalings are rounded to two significant figures.
4. **Residual scan** over the canonical JSON of the produced invariant: regexes for SMILES-like
   tokens, InChI/InChIKey, CAS numbers, UUIDs, file paths, lot numbers, serials, internal codes,
   sub-day timestamps, e-mail addresses, plus the identity strings registered by the source
   partition. Any hit fails G9.

k-anonymity and the re-identification probe live in :mod:`autolab.cross_memory.gate` because
they need cross-partition evidence; the helpers they use are defined here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from autolab.cross_memory._canonical import canonical_json, json_copy

INVARIANT_SCHEMA = "autolab-memory/v2/semantic-invariant"

VOCAB_RE = re.compile(r"\A[a-z][a-z0-9_]{2,63}\Z")
"""Controlled-vocabulary term: concept ids, reagent/labware classes, tags, scaling keys."""

INVARIANT_FIELDS = (
    "schema",
    "concept_id",
    "statement",
    "governing_law",
    "causal_mechanism",
    "parameter_scaling",
    "validity_envelope",
    "reagent_classes",
    "labware_classes",
    "mechanism_tags",
)

# Candidate keys whose values are identities (collected for the residual scan, never copied).
IDENTITY_KEYS = frozenset(
    {
        "identity",
        "sample_id",
        "sample_ids",
        "smiles",
        "inchi",
        "inchikey",
        "cas",
        "cas_number",
        "lot",
        "lot_number",
        "lot_numbers",
        "internal_code",
        "internal_codes",
        "operator_id",
        "operator_ids",
        "file_path",
        "file_paths",
        "instrument_serial",
        "instrument_serials",
        "compound_id",
        "compound_ids",
        "reagent_name",
        "reagent_names",
        "assay_name",
    }
)

# Envelope bins: ("linear", step) widens to multiples of step; ("log10",) widens to decades.
ENVELOPE_BINS: dict[str, tuple[Any, ...]] = {
    "temp_c": ("linear", 10.0),
    "ph": ("linear", 1.0),
    "vapor_kpa": ("linear", 1.0),
    "duration_h": ("linear", 4.0),
    "viscosity_cp": ("log10",),
    "volume_ul": ("log10",),
}

SIGNIFICANT_FIGURES = 2

# --- residual identifier patterns -----------------------------------------------------------

IDENTIFIER_PATTERNS: dict[str, re.Pattern[str]] = {
    "inchi": re.compile(r"InChI=1S?/\S+"),
    "inchikey": re.compile(r"\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b"),
    "cas_number": re.compile(r"\b\d{2,7}-\d{2}-\d\b"),
    "uuid": re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    "file_path": re.compile(r"(?:\b[A-Za-z]:\\|\\\\|~/|(?<![\w.])/)(?:[\w.\-]+[/\\])+[\w.\-]*"),
    "file_name": re.compile(
        r"\b[\w\-]+\.(?:csv|tsv|json|jsonl|xlsx?|raw|mzml|mzxml|cdf|fid|txt|log|parquet|h5|hdf5|spc|jdx|sdf|mol2?)\b",
        re.IGNORECASE,
    ),
    "lot_number": re.compile(r"\b(?:lot|batch)\s*(?:no\.?|number|#|:|-)?\s*(?=[A-Za-z\-]*\d)[A-Za-z0-9\-]{3,}", re.IGNORECASE),
    "instrument_serial": re.compile(
        r"\b(?:s/n|sn|serial(?:\s*(?:no\.?|number))?)\s*[:#-]?\s*(?=[A-Za-z\-]*\d)[A-Za-z0-9\-]{4,}", re.IGNORECASE
    ),
    "sample_id": re.compile(r"\bsample[\s_:#-]*(?:id)?[\s_:#-]*(?=[A-Za-z\-]*\d)[A-Za-z0-9\-]+", re.IGNORECASE),
    "operator_id": re.compile(
        r"\b(?:operator|analyst|user)[\s_:#-]*(?:id)?[\s_:#-]*(?=[A-Za-z\-]*\d)[A-Za-z0-9\-]+", re.IGNORECASE
    ),
    "internal_code": re.compile(r"\b[A-Z]{2,6}[-_]?\d{3,}\b"),
    "fine_timestamp": re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\b\d{1,2}:\d{2}(?::\d{2})?\b|\b1[5-9]\d{8}\b"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # Measured values with more than two decimals are raw readouts, not coarsened conditions.
    "precise_numeric": re.compile(r"(?<![\w.])\d+\.\d{3,}(?![\w.])"),
}

_SMILES_CHARSET = re.compile(r"\A[A-Za-z0-9@+\-\[\]()=#$/\\%.:*]+\Z")
_SMILES_ATOM = re.compile(r"Cl|Br|[BCNOPSFIH]|[bcnops]")
_SMILES_BRACKET = re.compile(r"\[[^\[\]]{1,12}\]")


def looks_like_smiles(token: str) -> bool:
    """Heuristic SMILES detector for a single whitespace-delimited token.

    Flags tokens made only of SMILES characters whose letters all parse as organic-subset atoms
    and that show SMILES structure: bonds/branches/brackets/chirality (``= # ( ) [ ] @``), a
    paired ring-closure digit, or a chain of at least four atoms with two or more carbons.
    Short bare strings such as ``CCO`` escape the heuristic; registered identity strings are
    the primary defense for those.
    """
    tok = token.strip(".,;:'\"")
    while len(tok) >= 2 and tok[0] == "(" and tok[-1] == ")":
        tok = tok[1:-1]
    if len(tok) < 3 or not _SMILES_CHARSET.fullmatch(tok):
        return False
    bare = _SMILES_BRACKET.sub("*", tok)
    letters = re.sub(r"[^A-Za-z]", "", bare)
    if letters and _SMILES_ATOM.sub("", letters):
        return False  # a letter that is not an organic-subset atom: ordinary word
    atoms = len(_SMILES_ATOM.findall(letters)) + bare.count("*")
    if atoms < 2:
        return False
    if any(ch in tok for ch in "=#()[]@"):
        return True
    digits = [ch for ch in bare if ch.isdigit()]
    if "%" in bare or any(digits.count(d) >= 2 for d in set(digits)):
        return True
    return len(tok) >= 4 and atoms >= 4 and letters.upper().count("C") >= 2


@dataclass(frozen=True)
class ResidualFinding:
    """One residual identifier hit. Carries the kind and JSON location, never the excerpt."""

    kind: str
    location: str


def _walk_strings(obj: Any, path: str = "$") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            yield f"{path}.<key>", str(key)
            yield from _walk_strings(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _walk_strings(value, f"{path}[{i}]")


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def known_identity_hits(text: str, identities: Iterable[str]) -> bool:
    """True if any registered identity string occurs in ``text`` (token or normalized match)."""
    norm_text = _normalize(text)
    for ident in identities:
        if not isinstance(ident, str) or not ident.strip():
            continue
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(ident) + r"(?![A-Za-z0-9])", text, re.IGNORECASE):
            return True
        norm = _normalize(ident)
        if len(norm) >= 6 and norm in norm_text:
            return True
    return False


def scan_residual_identifiers(obj: Any, known_identities: Iterable[str] = ()) -> tuple[ResidualFinding, ...]:
    """Scan every string (keys included) in ``obj`` for residual identifiers."""
    identities = tuple(i for i in known_identities if isinstance(i, str))
    findings: list[ResidualFinding] = []
    for path, text in _walk_strings(obj):
        for kind, pattern in IDENTIFIER_PATTERNS.items():
            if pattern.search(text):
                findings.append(ResidualFinding(kind, path))
        if any(looks_like_smiles(tok) for tok in re.split(r"[\s,;]+", text)):
            findings.append(ResidualFinding("smiles_like", path))
        if identities and known_identity_hits(text, identities):
            findings.append(ResidualFinding("registered_identity", path))
    return tuple(findings)


# --- numeric coarsening ---------------------------------------------------------------------


def round_significant(value: float, figures: int = SIGNIFICANT_FIGURES) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("non-finite or non-numeric value")
    if value == 0:
        return 0.0
    return float(f"{value:.{figures}g}")


def coarsen_range(key: str, low: float, high: float) -> list[float]:
    """Widen ``[low, high]`` outward to the bin grid for ``key``."""
    spec = ENVELOPE_BINS[key]
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, (int, float))
        or not isinstance(high, (int, float))
    ):
        raise ValueError(f"invalid range for {key}")
    low, high = float(low), float(high)
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise ValueError(f"invalid range for {key}")
    if spec[0] == "linear":
        step = spec[1]
        return [math.floor(low / step) * step, math.ceil(high / step) * step]
    if low <= 0:
        raise ValueError(f"{key} requires a positive lower bound for decade binning")
    return [10.0 ** math.floor(math.log10(low)), 10.0 ** math.ceil(math.log10(high))]


def is_on_bin_grid(key: str, value: float) -> bool:
    spec = ENVELOPE_BINS.get(key)
    if spec is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    if spec[0] == "linear":
        q = value / spec[1]
        return abs(q - round(q)) < 1e-9
    if value <= 0:
        return False
    e = math.log10(value)
    return abs(e - round(e)) < 1e-9


def is_coarse_scalar(value: float) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and round_significant(value) == value
    )


# --- scrub ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScrubResult:
    invariant: dict[str, Any]
    identifiers_removed: int
    dropped_fields: tuple[str, ...]
    residual_findings: tuple[ResidualFinding, ...]
    reagent_class_map_size: int
    abstraction_level: str = "CLASS"
    errors: tuple[str, ...] = field(default=())

    @property
    def clean(self) -> bool:
        return not self.residual_findings and not self.errors

    def summary(self) -> dict[str, Any]:
        """Identity-free summary suitable for the gate evaluation record."""
        return {
            "identifiers_removed": self.identifiers_removed,
            "dropped_fields": list(self.dropped_fields),
            "residual_findings": [{"kind": f.kind, "location": f.location} for f in self.residual_findings],
            "abstraction_level": self.abstraction_level,
            "errors": list(self.errors),
        }


def collect_identities(candidate: Mapping[str, Any]) -> set[str]:
    """Collect identity strings from identity-bearing keys anywhere in the candidate."""
    found: set[str] = set()

    def visit(obj: Any, key: str | None) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                visit(v, str(k))
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                visit(v, key)
        elif isinstance(obj, str) and key in IDENTITY_KEYS and obj.strip():
            found.add(obj)

    visit(candidate, None)
    return found


def _replace_identities(text: str, mapping: Mapping[str, str]) -> tuple[str, int]:
    count = 0
    for ident in sorted(mapping, key=len, reverse=True):
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(ident) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        text, n = pattern.subn(mapping[ident], text)
        count += n
    return text, count


def _vocab_list(values: Any, name: str, errors: list[str]) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        errors.append(f"{name} must be a list")
        return []
    out = []
    for v in values:
        if isinstance(v, str) and VOCAB_RE.fullmatch(v):
            out.append(v)
        else:
            errors.append(f"{name} contains a non-vocabulary term")
    return sorted(set(out))


def scrub_candidate(candidate: Mapping[str, Any], registered_identities: Iterable[str] = ()) -> ScrubResult:
    """Project a Tier 2 reflection candidate onto the Tier 3 invariant schema.

    Never raises for malformed content: problems are reported in ``errors`` and make the
    result unclean, which fails G9 (fail closed).
    """
    errors: list[str] = []
    try:
        cand = json_copy(dict(candidate))
    except Exception:
        return ScrubResult({}, 0, (), (), 0, errors=("candidate is not canonical JSON",))

    identities = collect_identities(cand) | {i for i in registered_identities if isinstance(i, str) and i.strip()}
    class_map: dict[str, str] = {}
    raw_reagents = cand.get("reagents")
    if raw_reagents is None:
        raw_reagents = []
    elif not isinstance(raw_reagents, (list, tuple)):
        errors.append("reagents must be a list")
        raw_reagents = []
    for reagent in raw_reagents:
        if not isinstance(reagent, Mapping):
            errors.append("reagent entries must be mappings")
            continue
        ident, cls = reagent.get("identity"), reagent.get("reagent_class")
        if not (isinstance(cls, str) and VOCAB_RE.fullmatch(cls)):
            errors.append("reagent_class must be a controlled-vocabulary term")
            continue
        if isinstance(ident, str) and ident.strip():
            if _normalize(ident) and _normalize(ident) in _normalize(cls):
                errors.append("reagent_class embeds the reagent identity")
            class_map[ident] = cls
        else:
            errors.append("reagent entry must include a non-empty identity")

    removed = 0
    for key, value in cand.items():
        if key in IDENTITY_KEYS or key in ("reagents", "raw_events"):
            removed += len(value) if isinstance(value, (list, tuple)) else 1

    def text_field(name: str) -> str:
        nonlocal removed
        value = cand.get(name)
        if value is None:
            return ""
        if not isinstance(value, str):
            errors.append(f"{name} must be a string")
            return ""
        out, n = _replace_identities(value, class_map)
        removed += n
        return out.strip()

    concept_id = cand.get("concept_id")
    if not (isinstance(concept_id, str) and VOCAB_RE.fullmatch(concept_id)):
        errors.append("concept_id must be a controlled-vocabulary term")
        concept_id = ""

    scaling: dict[str, float] = {}
    raw_scaling = cand.get("parameter_scaling") or {}
    if not isinstance(raw_scaling, Mapping):
        errors.append("parameter_scaling must be a mapping")
        raw_scaling = {}
    for k, v in raw_scaling.items():
        if not (isinstance(k, str) and VOCAB_RE.fullmatch(k)):
            errors.append("parameter_scaling key is not a vocabulary term")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append("parameter_scaling value must be a finite number")
            continue
        scaling[k] = round_significant(float(v))

    envelope: dict[str, list[float]] = {}
    dropped: list[str] = []
    raw_env = cand.get("envelope") or {}
    if not isinstance(raw_env, Mapping):
        errors.append("envelope must be a mapping")
        raw_env = {}
    for k, v in raw_env.items():
        if k not in ENVELOPE_BINS:
            dropped.append(f"envelope.{k}")
            continue
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            errors.append(f"envelope.{k} must be a finite [low, high] range")
            continue
        try:
            lo, hi = v
            envelope[k] = coarsen_range(k, lo, hi)
        except Exception:
            errors.append(f"envelope.{k} must be a finite [low, high] range")

    invariant = {
        "schema": INVARIANT_SCHEMA,
        "concept_id": concept_id,
        "statement": text_field("statement"),
        "governing_law": text_field("first_principle_law"),
        "causal_mechanism": text_field("causal_chain"),
        "parameter_scaling": scaling,
        "validity_envelope": envelope,
        "reagent_classes": sorted(set(class_map.values())),
        "labware_classes": _vocab_list(cand.get("labware_classes"), "labware_classes", errors),
        "mechanism_tags": _vocab_list(cand.get("mechanism_tags"), "mechanism_tags", errors),
    }
    copied = {"concept_id", "statement", "first_principle_law", "causal_chain", "parameter_scaling", "envelope",
              "reagents", "labware_classes", "mechanism_tags"}
    dropped.extend(sorted(k for k in cand if k not in copied))
    errors.extend(validate_invariant_shape(invariant))
    findings = scan_residual_identifiers(invariant, identities)
    return ScrubResult(
        invariant=invariant,
        identifiers_removed=removed,
        dropped_fields=tuple(dropped),
        residual_findings=findings,
        reagent_class_map_size=len(class_map),
        errors=tuple(errors),
    )


def validate_invariant_shape(invariant: Any) -> list[str]:
    """Structural check that a Tier 3 payload is a class-level function, not a fact about a molecule.

    Returns a list of problems (empty means valid). Used by the scrubber and, as defense in
    depth, by the store's Tier 3 write path.
    """
    problems: list[str] = []
    if not isinstance(invariant, Mapping):
        return ["invariant must be a mapping"]
    if set(invariant) != set(INVARIANT_FIELDS):
        problems.append("invariant fields must be exactly the Tier 3 schema fields")
    if invariant.get("schema") != INVARIANT_SCHEMA:
        problems.append("wrong invariant schema tag")
    if not (isinstance(invariant.get("concept_id"), str) and VOCAB_RE.fullmatch(invariant.get("concept_id") or "")):
        problems.append("concept_id must be a vocabulary term")
    for name in ("statement", "governing_law", "causal_mechanism"):
        if not isinstance(invariant.get(name), str):
            problems.append(f"{name} must be a string")
        elif len(invariant[name]) > 600:
            problems.append(f"{name} exceeds 600 characters (raw traces do not belong in Tier 3)")
    scaling = invariant.get("parameter_scaling")
    envelope = invariant.get("validity_envelope")
    if not isinstance(scaling, Mapping) or not isinstance(envelope, Mapping):
        problems.append("parameter_scaling and validity_envelope must be mappings")
        return problems
    if not scaling and not envelope:
        problems.append("an invariant needs a parameter scaling or a validity envelope")
    for k, v in scaling.items():
        if not (isinstance(k, str) and VOCAB_RE.fullmatch(k)) or not is_coarse_scalar(v):
            problems.append("parameter_scaling must map vocabulary terms to coarsened scalars")
    for k, v in envelope.items():
        if k not in ENVELOPE_BINS or not isinstance(v, (list, tuple)) or len(v) != 2:
            problems.append("validity_envelope must use known binned ranges")
        elif not all(is_on_bin_grid(k, x) for x in v) or v[0] > v[1]:
            problems.append(f"validity_envelope.{k} is not coarsened to its bin grid")
    for name in ("reagent_classes", "labware_classes", "mechanism_tags"):
        values = invariant.get(name)
        if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) and VOCAB_RE.fullmatch(v) for v in values):
            problems.append(f"{name} must be a list of vocabulary terms")
    try:
        canonical_json(invariant)
    except Exception:
        problems.append("invariant is not canonical JSON")
    return problems


ReidentificationProbe = Callable[[Mapping[str, Any], frozenset[str]], bool]
"""Hook ``(invariant, source_identities) -> reidentified``. Raising counts as re-identified."""


def default_reidentification_probe(invariant: Mapping[str, Any], identities: frozenset[str]) -> bool:
    """Baseline red-team probe: any registered identity recoverable from the invariant text."""
    text = canonical_json(invariant)
    return known_identity_hits(text, identities)
