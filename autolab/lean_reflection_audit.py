"""Deep epistemic reflection audit across Auto-Lab's 15 Lean 4 packages & protocol partitioner.

Evaluates Auto-Lab's 15 formalizations (`L6 -> L0`, covering both the unified hub
modules in ``lean/AutoLabLean/*.lean`` and the 15 dedicated per-repository Lean 4.36.0
packages pinned in ``catalog/workspace.manifest.json``) against Google DeepMind's
``formal-papers`` quality standards (``SKILL.md`` section 3):

1. **15-Package Lean 4 Reflection Audit (``audit_autolab_15_lean_packages``)**:
   Measures exact counts of:
     - genuine algebraic, inductive, conservation, order-statistic, bit-vector, graph/poset,
       and lattice theorems vs biconditional spec equivalences vs shallow boolean-flag
       projection lemmas;
     - ``structure`` ``: Bool`` fields partitioned into internal state-machine bits,
       external mechanical/cryptographic certificates, and high-illusion-risk semantic or
       biological boolean-oracle stand-ins;
     - numeric totalization points (``Nat`` ``/`` floor division and ``Nat`` ``-`` saturating
       subtraction), isolating unguarded division-by-zero / sub-quantum dilution truncation
       points (such as ``AutoLabLean/L4_TwinAndGate.lean:95``);
     - compile-time ``#guard`` and explicit non-vacuity witnesses; and
     - per-package tacit physical assumptions and unformalizable wet-lab biological /
       continuum boundaries.

2. **Step-by-Step Protocol Epistemic Partitioner (``EpistemicProtocolPartitioner``)**:
   Decomposes any wet-lab biological or chemical protocol into:
     - ``formal_lean_obligations`` (discrete fixed-point volumes, tip lifecycle automaton,
       DAG acyclicity & Bernstein hazard confluence, SI units, heavy-atom conservation),
     - ``explicit_tacit_assumptions`` (e.g., homogeneous mixing after ``>= 3`` strokes,
       room temperature ``22 +- 3 C``, dilute ideal-solution volume additivity, vapor-tight
       high-temp seals, gravity-dominated ``Bo >= 5`` meniscus), and
     - ``unformalizable_empirical_oracles`` (e.g., HEK293 lysis & cell viability, ambient
       RNase degradation, enzyme folding & catalytic activity yield, ``80%`` glycerol tip
       wicking, capillary ``Bo < 5`` microplate meniscus pinning — routed to wet-lab
       controls and sensors rather than hallucinated boolean flags).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .catalog import CORE_REPO_NAMES, REPO_ROOT

DEFAULT_AUDIT_OUTPUT = REPO_ROOT / "results" / "autolab_15repo_lean_reflection_audit.json"

# Theorem classification labels
THM_GENUINE_DEDUCTIVE = "GENUINE_ALGEBRAIC_OR_INDUCTIVE"
THM_BICONDITIONAL_SPEC = "BICONDITIONAL_GATE_SPEC_EQUIVALENCE"
THM_SHALLOW_BOOL_PROJECTION = "SHALLOW_BOOLEAN_GATE_PROJECTION"
THM_WITNESS_OR_COUNTEREXAMPLE = "NONVACUITY_OR_COUNTEREXAMPLE_WITNESS"

# Boolean structure-field tiers
BOOL_INTERNAL_STATE_BIT = "INTERNAL_STATE_MACHINE_MODE_BIT"
BOOL_MECHANICAL_CERT_BIT = "MECHANICAL_OR_CRYPTO_EXTERNAL_CERTIFICATE"
BOOL_HIGH_ILLUSION_ORACLE = "HIGH_ILLUSION_RISK_BIO_OR_SEMANTIC_ORACLE"

# Totalization categories
TOT_UNGUARDED_DIV_ZERO = "UNGUARDED_DIV_BY_ZERO"
TOT_FLOOR_TRUNCATION = "FLOOR_DIVISION_TRUNCATION_RISK"
TOT_GUARDED_EXACT_OR_CEIL_DIV = "GUARDED_EXACT_OR_CEILING_DIVISION"
TOT_UNGUARDED_NAT_SUB = "UNGUARDED_NAT_SUBTRACTION"
TOT_GUARDED_NAT_SUB = "GUARDED_NAT_SUBTRACTION"

_INTERNAL_STATE_BOOL_NAMES: frozenset[str] = frozenset(
    {
        "frozen",
        "sealed",
        "hasbuffer",
        "hassample",
        "touchedbuffer",
        "touchedsample",
        "piphasbuf",
        "piphassamp",
        "touchbuf",
        "touchsamp",
        "airdispense",
        "iswaste",
        "isreagentstock",
        "rawaudiosaved",
        "fortraining",
        "commercial",
        "commercialmode",
        "isdirectbuy",
        "seenbefore",
        "isfrontierexception",
        "usedaspointprediction",
        "allowwetdrop",
        "tipattached",
        "requiresnight",
        "humanattended",
        "humanwatchpoint",
        "prewetted",
    }
)

_MECHANICAL_CERT_BOOL_NAMES: frozenset[str] = frozenset(
    {
        "hmacauthentic",
        "noncefresh",
        "kernelverified",
        "hassorryoradmit",
        "hasunsafeoraxiom",
        "hasvacuoustruethm",
        "leanproofvalid",
        "parsednonempty",
        "astreadonly",
        "authorizerreadonly",
        "usessystemtables",
        "hasimplicitcrossjoin",
        "httpsonly",
        "noprivateip",
        "spdxknown",
        "inputsfinite",
        "axescalibrated",
        "tipdroppedsensor",
        "sqlandmcpok",
        "humansupervisorsign",
        "oraclefieldstripped",
        "costcomplete",
        "isusdpergram",
        "allleavesinstock",
        "hashchainvalid",
        "canaryclean",
    }
)

_HIGH_ILLUSION_PATTERNS: tuple[str, ...] = (
    "sterile",
    "viable",
    "viability",
    "folded",
    "enzyme",
    "lysis",
    "rnase",
    "emulsion",
    "meniscus",
    "wicking",
    "homogeneous",
    "firstprinciple",
    "causalmechanism",
    "corescientificverified",
    "poscontrolpassed",
    "negcontrolblankclean",
    "signalaboveactivity",
    "tactileseated",
    "acousticnormal",
    "scorecalibok",
    "hasdiscriminatingexperiment",
    "bottomtracereviewed",
    "analogbottomtraceloaded",
    "microrehearsalpass",
    "toolspecsqueried",
    "twindryruncertified",
    "attributioncertified",
    "contradictedbynewer",
    "schedulewindowsrespected",
    "pregatecertified",
    "bondisacyclic",
    "matchescounterexdbs",
    "matchesgoldresult",
    "runtimepropshold",
    "orthogonalconfirmed",
)

# Domain-specific epistemic boundaries for all 15 Auto-Lab packages
PACKAGE_EPISTEMIC_METADATA: Mapping[str, Mapping[str, Any]] = {
    "lab-ask-why": {
        "hub_file": "lean/AutoLabLean/L6_Epistemic.lean",
        "hub_section_marker": "`lab-ask-why`",
        "deductive_scope": "Symmetric NOINFO retrieval-score threshold abstention and mandatory discriminating-experiment flag when support > 0 and contradict > 0.",
        "tacit_assumptions": [
            "Retrieved literature snippets faithfully reflect experimental ground truth without publication bias",
            "Claim-evidence NLI / lexical similarity scores remain calibrated on unseen biomedical jargon",
        ],
        "unformalizable_wetlab_boundaries": [
            "Biological causal truth of contested literature mechanisms (e.g., off-target drug pathway in primary cells)",
            "Whether a proposed `hasDiscriminatingExperiment = true` flag actually isolates the hidden biological confounder on the bench",
        ],
    },
    "lab-decide": {
        "hub_file": "lean/AutoLabLean/L6_Epistemic.lean",
        "hub_section_marker": "`lab-decide`",
        "deductive_scope": "Exact integer ceiling split-conformal order-statistic rank `ceil((n+1)*(1-alpha))`, undersized-calibration abstention (`k > n`), kNN trust-radius gating, and annular frontier shell bounds.",
        "tacit_assumptions": [
            "Statistical exchangeability between calibration molecules and query candidates within the Tanimoto/Morgan kNN radius `tau`",
            "Thermodynamic equilibrium reached at the assay temperature assumed by the solubility dataset",
        ],
        "unformalizable_wetlab_boundaries": [
            "Kinetic supersaturation, crystal polymorph precipitation, and buffer-specific pKa / salt-out shifts in real aqueous solubility assays",
            "Activity cliffs where a 1-atom substituent flip alters logS or binding affinity discontinuously inside `tau`",
        ],
    },
    "buy-or-make": {
        "hub_file": "lean/AutoLabLean/L5_Executive.lean",
        "hub_section_marker": "`buy-or-make`",
        "deductive_scope": "Element-exact heavy-atom stoichiometric vector conservation (`sum(reactantAtoms) = targetAtoms + leavingDelta`), strict-null `Option Nat` USD/g budget gating, Pareto dominance, and SPDX license filtering.",
        "tacit_assumptions": [
            "Vendor catalog `in_stock` feed reflects shippable chemical purity without stabilizer/hydrate mass mismatch",
            "Template SMARTS `!@` acyclic tag accurately reflects regioselective bond disconnection",
        ],
        "unformalizable_wetlab_boundaries": [
            "Real synthetic reaction yield, chemoselectivity side-products, steric hindrance failure, and catalyst poisoning during bench execution",
            "Impurity profile and moisture degradation of shipped commercial building blocks",
        ],
    },
    "labshift": {
        "hub_file": "lean/AutoLabLean/L5_Executive.lean",
        "hub_section_marker": "`labshift`",
        "deductive_scope": "Pairwise instrument mutual exclusion, departure-first sweep-line pool capacity equivalence, release/deadline windows, and integer `[min_wait, max_wait]` biological holding bounds.",
        "tacit_assumptions": [
            "Deterministic instrument cycle durations with zero unmodeled thermal ramp lag or centrifuge rotor spin-down variance",
            "Room-temperature holding queues remain within `22 +- 3 C` during scheduled inter-step waits",
        ],
        "unformalizable_wetlab_boundaries": [
            "Continuous biological decay kinetics (cell apoptosis, enzyme autolysis, trypsin over-digestion) inside permitted `[min_wait, max_wait]` windows",
            "Stochastic mechanical jams, barcode misreads, or human walk-up contention in shared wet-lab rooms",
        ],
    },
    "lab-automation-atlas": {
        "hub_file": "lean/AutoLabLean/L5_Executive.lean",
        "hub_section_marker": "`lab-automation-atlas`",
        "deductive_scope": "Bounded distributive SPDX license lattice (`conj`/`disj`), transitive derivation-DAG `evalOnly` taint propagation, HTTPS/non-private-IP policy gates, and typed capability-card range checks.",
        "tacit_assumptions": [
            "Upstream repository SPDX metadata and benchmark canary manifests are complete and unaltered",
            "DNS resolution at runtime does not rebind validated hostnames to internal loopback/link-local addresses",
        ],
        "unformalizable_wetlab_boundaries": [
            "Physical firmware drift between an instrument's published capability card and actual worn syringe seals or drifted heater thermocouples",
        ],
    },
    "lab-rehearsal": {
        "hub_file": "lean/AutoLabLean/L4_TwinAndGate.lean",
        "hub_section_marker": "`lab-rehearsal`",
        "deductive_scope": "Inductive multi-step total liquid volume conservation, universal well-capacity non-overflow, dead-volume bounds, finite-state tip mount lifecycle, and cross-multiplied concentration monotonicity.",
        "tacit_assumptions": [
            "Homogeneous well mixing achieved after `>= 3` mix strokes with zero vertical density stratification",
            "Ideal dilute-solution volume additivity (`dV_mix = 0`, breaking down for concentrated alcohol-water mixtures)",
            "Vapor-tight seal integrity preventing evaporative volume loss during `>= 80 C` incubations",
        ],
        "unformalizable_wetlab_boundaries": [
            "Sub-quantum `Nat` floor-division solute loss unless pre-scaled picomole units (`ExactRationalWell`) are enforced",
            "Droplet satellite formation, static-charge aerosol carry-over, protein surface adsorption to polypropylene walls, and foaming during `mix`",
        ],
    },
    "lab-verify": {
        "hub_file": "lean/AutoLabLean/L4_TwinAndGate.lean",
        "hub_section_marker": "`lab-verify`",
        "deductive_scope": "4-layer default-deny SQL gate policy, Lean kernel/axiom gate policy, stateful `lean-mcp/v1` epoch/nonce/TTL replay firewall, and permille hardware interlock state machine (`ALLOW` / `SAFE_HOLD` / `BLOCK`).",
        "tacit_assumptions": [
            "Cryptographic HMAC-SHA256 tags, SQLite authorizer callbacks, and `lean` kernel exit statuses are computed by trusted deterministic host code before populating Lean `Bool` fields",
            "Hardware sensor heartbeats accurately reflect real physical actuator current, pressure, and optical tip presence",
        ],
        "unformalizable_wetlab_boundaries": [
            "Runaway exothermic kinetics of novel uncatalogued chemical mixtures outside the finite reactivity bitmask",
            "Open-world biological sterility, cell viability, and enzyme folding (proved unformalizable without `EmpiricalReadoutCertificate` in `EpistemicBoundary.lean`)",
        ],
    },
    "lab-attrib": {
        "hub_file": "lean/AutoLabLean/NovelDirections.lean",
        "hub_section_marker": "Direction 1: Causal Blame Calculus",
        "deductive_scope": "4-way mutually exclusive & exhaustive causal blame partition (`.executionArtifact`, `.ambiguousCharacterization`, `.certifiedPositive`, `.certifiedNegative`) blocking memory poisoning on control faults or precursor peak overlap.",
        "tacit_assumptions": [
            "Reference precursor diffraction/spectral basis library covers all unreacted starting materials and known polymorphs",
            "On-plate positive and negative blank controls experience identical thermal/evaporative micro-environments as sample wells",
        ],
        "unformalizable_wetlab_boundaries": [
            "Amorphous non-crystalline side-phases invisible to Bragg XRD peaks, ion-suppression matrix effects in ESI-LC-MS, and cryptic fluorescence quenching",
        ],
    },
    "labbench-posttrain": {
        "hub_file": "lean/AutoLabLean/L3_PostTrain.lean",
        "hub_section_marker": "`labbench-posttrain`",
        "deductive_scope": "Pairwise `SplitGuard` scaffold/DOI/canary set disjointness, multiplicative zero-reward anti-hacking gate on unverified rollouts, and GDPO simplex weight / group-standardized advantage sum conservation.",
        "tacit_assumptions": [
            "Murcko scaffold / DOI group identifiers capture true semantic & structural near-duplicates across benchmarks",
            "Verifiable reward checker (`coreScientificVerified`) cannot be bypassed by degenerate boundary inputs",
        ],
        "unformalizable_wetlab_boundaries": [
            "Whether high offline RLVR protocol benchmark accuracy transfers to unmodeled wet-lab reagent lot variability and tactile anomalies",
        ],
    },
    "twinstep": {
        "hub_file": "lean/AutoLabLean/L3_PostTrain.lean",
        "hub_section_marker": "`twinstep`",
        "deductive_scope": "Bijective step-permutation verification, causal dependency DAG topological ordering (`pos[u] < pos[v]`), and stateful saboteur mutation rejection.",
        "tacit_assumptions": [
            "Extracted RAW/WAR/WAW dependency edges capture all implicit chemical order-of-addition sensitivities (e.g., acid-into-water vs water-into-acid)",
        ],
        "unformalizable_wetlab_boundaries": [
            "Order-of-addition precipitation shocks, local pH denaturation micro-plumes upon bolus reagent addition, and irreversible micelle trapping",
        ],
    },
    "labfill": {
        "hub_file": "lean/AutoLabLean/L3_PostTrain.lean",
        "hub_section_marker": "`labfill`",
        "deductive_scope": "Pairwise packed-slice interval disjointness, exact real-token sum conservation (`sumSliceLens = expectedRealTokens`), BFD bin capacity bounds, and causal block-diagonal attention mask non-leakage.",
        "tacit_assumptions": [
            "Underlying CUDA/Triton FlashAttention varlen kernel faithfully implements the logical block-diagonal `cu_seqlens` mask without FP16 accumulation overflow",
        ],
        "unformalizable_wetlab_boundaries": [
            "Downstream scientific calibration quality of packed-sequence fine-tuned weights on out-of-distribution wet-lab assays",
        ],
    },
    "lab-ears": {
        "hub_file": "lean/AutoLabLean/L2_L1_L0_Embodied.lean",
        "hub_section_marker": "`lab-ears`",
        "deductive_scope": "Zero raw-audio persistence invariant, Nyquist sampling bound (`2 * hiHz <= sampleRateHz`), outward mel-band frequency rounding, and finite-window Hann-skirt `[300, 3400] Hz` human speech band exclusion.",
        "tacit_assumptions": [
            "Finite STFT sidelobe roll-off outside `windowSkirtHz` is below the acoustic SNR floor required for speech intelligibility reconstruction",
            "Stationary background HVAC/chiller noise remains matched to the held-out normal calibration epoch",
        ],
        "unformalizable_wetlab_boundaries": [
            "Non-linear two-phase acoustic cavitation bubble collapse spectra and ambiguous multi-machine acoustic interference in crowded labs",
        ],
    },
    "stepbot": {
        "hub_file": "lean/AutoLabLean/L2_L1_L0_Embodied.lean",
        "hub_section_marker": "`stepbot`",
        "deductive_scope": "OT-2 deck slot `1..11` uniqueness, `min(pipette, tiprack)` effective volume cap, multi-chunk `distribute` disposal-volume conservation, and inductive multi-rack tip depletion conservation.",
        "tacit_assumptions": [
            "Opentrons air-displacement piston seals maintain nominal uL/mm calibration at ambient barometric pressure",
            "Liquid-class dwell and flow-rate lookup tables match the actual temperature-dependent viscosity of the solution",
        ],
        "unformalizable_wetlab_boundaries": [
            "Viscous `80%` glycerol exterior tip-wall wicking, volatile ethanol vapor-pressure dripping despite pre-wetting, and submerged air-bubble aspiration",
        ],
    },
    "lab-hands": {
        "hub_file": "lean/AutoLabLean/L2_L1_L0_Embodied.lean",
        "hub_section_marker": "`lab-hands`",
        "deductive_scope": "Kinematic Jacobian Lipschitz swept-segment subdivision soundness (`>= 5 mm` continuous clearance over `[0, 1]`), elbow self-collision bound, and integer flat-surface linear pendulum-slosh surrogate bound.",
        "tacit_assumptions": [
            "Rigid link kinematics with zero belt stretch, backlash, or unmodeled cable-harness protrusion beyond CAD AABB margins",
            "Gravity-dominated open-vessel fluid regime (`Bond number Bo >= 5`) with linear small-angle inviscid free-surface oscillations",
        ],
        "unformalizable_wetlab_boundaries": [
            "Capillary-dominated meniscus pinning, corner creeping, and contact-angle hysteresis in 384/1536-well microplates (`Bo < 5`, explicitly noted in `LabHandsLean.lean:15-16`)",
            "Non-Newtonian viscoelastic thread breakup and compliant gripper slip on condensation-wet glass vials",
        ],
    },
    "lab-feet": {
        "hub_file": "lean/AutoLabLean/L2_L1_L0_Embodied.lean",
        "hub_section_marker": "`lab-feet`",
        "deductive_scope": "Bit-exact two's-complement `int4` `UInt8` nibble pack/unpack round-trip (`[-8, 7]`), `int32` MAC non-overflow bound, `|roundHalfUp - roundTiesToEven| <= 1`, SRAM byte budget, and 5-gate OOD `safeHold` trigger.",
        "tacit_assumptions": [
            "MCU SRAM bit integrity (zero single-event upset / DMA buffer corruption) and calibrated ADC analog front-end gain",
        ],
        "unformalizable_wetlab_boundaries": [
            "Sensor drift from chemical vapor corrosion, condensation on edge optical/current transducers, and novel fault modes inside the Mahalanobis inlier ellipsoid",
        ],
    },
}


# ---------------------------------------------------------------------------
# Self-contained Lean 4 source analyzer (stdlib-only for `autolab-hub`)
# ---------------------------------------------------------------------------


def strip_lean_comments(source: str) -> str:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                out.append(" ")
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_string = True
            out.append('""')
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


_TOP_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|scoped|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|inductive|example|#guard|#print)\b"
    r"(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?"
)
_BOOL_FIELD_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_']*)\s*:\s*Bool(?:\s*:=\s*(?:true|false))?\s*$"
)
_INT_FIELD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_']*)\s*:\s*Int\b")


@dataclass
class _LeanBlock:
    kind: str
    name: str
    start_line: int
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _parse_blocks(clean_lines: Sequence[str]) -> list[_LeanBlock]:
    blocks: list[_LeanBlock] = []
    cur: _LeanBlock | None = None
    non_empty_indents = [len(ln) - len(ln.lstrip(" ")) for ln in clean_lines if ln.strip()]
    base_indent = min(non_empty_indents) if non_empty_indents else 0

    for idx, line in enumerate(clean_lines, start=1):
        s = line.strip()
        if not s:
            if cur is not None:
                cur.lines.append(line)
            continue
        if s.startswith(("namespace ", "section", "end", "open ", "import ")):
            if cur is not None:
                blocks.append(cur)
                cur = None
            continue
        m = _TOP_DECL_RE.match(line)
        indent = len(line) - len(line.lstrip(" "))
        if m is not None and indent <= base_indent + 2:
            if cur is not None:
                blocks.append(cur)
            cur = _LeanBlock(
                kind=m.group(1),
                name=m.group(2) or f"<{m.group(1)}@L{idx}>",
                start_line=idx,
                lines=[line],
            )
        elif cur is not None:
            cur.lines.append(line)
    if cur is not None:
        blocks.append(cur)
    return blocks


def _split_sig_proof(block_text: str) -> tuple[str, str]:
    by_m = re.search(r":=\s*by\b", block_text)
    if by_m is not None:
        return block_text[: by_m.start()], block_text[by_m.start() + 2 :]
    depth = 0
    for i in range(len(block_text) - 1):
        ch = block_text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and block_text[i : i + 2] == ":=":
            prefix_ln = block_text[:i].rsplit("\n", 1)[-1]
            if not re.search(r"\blet\b", prefix_ln):
                return block_text[:i], block_text[i + 2 :]
    idx = block_text.rfind(":=")
    return (block_text[:idx], block_text[idx + 2 :]) if idx != -1 else (block_text, "")


def _split_header_type(sig: str) -> tuple[str, str]:
    depth = 0
    for i, ch in enumerate(sig):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":" and (i + 1 >= len(sig) or sig[i + 1] != "="):
            return sig[:i], sig[i + 1 :]
    return sig, ""


def analyze_lean_corpus(file_map: Mapping[str, str]) -> dict[str, Any]:
    """Analyze a map of `{relative_path: lean_source}` and return exact reflection counts."""
    theorems: list[dict[str, Any]] = []
    bool_fields: list[dict[str, Any]] = []
    totalizations: list[dict[str, Any]] = []
    guard_count = 0
    structure_count = 0
    def_count = 0
    total_lines = 0

    for rel_path, raw_source in file_map.items():
        total_lines += len(raw_source.splitlines())
        clean_lines = strip_lean_comments(raw_source).splitlines()
        blocks = _parse_blocks(clean_lines)
        int_fields = {
            m.group(1)
            for b in blocks
            for m in _INT_FIELD_RE.finditer(b.text)
        }
        def_corpus = "\n".join(b.text for b in blocks if b.kind in {"def", "abbrev"})

        for blk in blocks:
            if blk.kind == "#guard":
                guard_count += 1
            elif blk.kind in {"def", "abbrev"}:
                def_count += 1
                sig, _ = _split_sig_proof(blk.text)
                has_pos_proof = bool(
                    re.search(r"0\s*<\s*[A-Za-z0-9_.']+", sig)
                    or re.search(r"[A-Za-z0-9_.']+\s*≠\s*0", sig)
                )
                has_le_proof = bool(
                    re.search(
                        r"[A-Za-z0-9_.']+\s*(?:\+\s*[A-Za-z0-9_.']+\s*)?[≤<]\s*[A-Za-z0-9_.']+",
                        sig,
                    )
                )
                tracks_mod = "%" in blk.text

                for off, line in enumerate(blk.lines):
                    lno = blk.start_line + off
                    st = line.strip()
                    if not st:
                        continue
                    for dm in re.finditer(r"(?<![/-])/\s*(?=[A-Za-z0-9_(])", line):
                        rhs = line[dm.end() :].strip()
                        rtok_m = re.match(r"\(?([A-Za-z0-9_.']+)", rhs)
                        rtok = rtok_m.group(1) if rtok_m else ""
                        const_pos = rtok.isdigit() and int(rtok) > 0
                        zero_branch = bool(re.search(r"\bif\b[^:\n]*(?:==\s*0|=\s*0)\b", blk.text))
                        ceil_form = bool(
                            re.search(r"\+\s*(?:\d+|2\s*\*\s*\w+|\w+)\s*(?:-\s*1)?\s*\)\s*/", line)
                        )
                        if const_pos:
                            cat = (
                                TOT_GUARDED_EXACT_OR_CEIL_DIV
                                if ceil_form
                                else TOT_FLOOR_TRUNCATION
                            )
                            risk = False
                        elif has_pos_proof:
                            cat = TOT_GUARDED_EXACT_OR_CEIL_DIV
                            risk = not (tracks_mod or ceil_form)
                        elif zero_branch:
                            cat = (
                                TOT_GUARDED_EXACT_OR_CEIL_DIV
                                if ceil_form
                                else TOT_FLOOR_TRUNCATION
                            )
                            risk = not ceil_form
                        else:
                            cat = TOT_UNGUARDED_DIV_ZERO
                            risk = True
                        totalizations.append(
                            {
                                "file": rel_path,
                                "line": lno,
                                "decl": blk.name,
                                "operator": "/",
                                "category": cat,
                                "is_risk": risk,
                                "snippet": st,
                            }
                        )

                    for sm in re.finditer(r"([A-Za-z0-9_.)']+)\s+-\s+([A-Za-z0-9_.(']+)", line):
                        lhs = sm.group(1).strip("()").split(".")[-1]
                        rhs = sm.group(2).strip("()").split(".")[-1]
                        if lhs in int_fields or rhs in int_fields or ": Int" in blk.text:
                            continue
                        local_guard = bool(
                            re.search(
                                rf"\b(?:if\b[^\n]*(?:≤|<=|<|>)|{re.escape(rhs)}\s*≤\s*{re.escape(lhs)})",
                                blk.text,
                            )
                        )
                        guarded = has_le_proof or local_guard
                        totalizations.append(
                            {
                                "file": rel_path,
                                "line": lno,
                                "decl": blk.name,
                                "operator": "Nat.sub (-)",
                                "category": TOT_GUARDED_NAT_SUB if guarded else TOT_UNGUARDED_NAT_SUB,
                                "is_risk": not guarded,
                                "snippet": st,
                            }
                        )

            elif blk.kind == "structure":
                structure_count += 1
                for off, line in enumerate(blk.lines):
                    fm = _BOOL_FIELD_RE.match(line)
                    if fm is None:
                        continue
                    fname = fm.group(1)
                    norm = fname.lower()
                    if norm in _INTERNAL_STATE_BOOL_NAMES:
                        tier = BOOL_INTERNAL_STATE_BIT
                    elif any(p in norm for p in _HIGH_ILLUSION_PATTERNS):
                        tier = BOOL_HIGH_ILLUSION_ORACLE
                    elif norm in _MECHANICAL_CERT_BOOL_NAMES:
                        tier = BOOL_MECHANICAL_CERT_BIT
                    else:
                        tier = BOOL_HIGH_ILLUSION_ORACLE
                    in_gate = bool(re.search(rf"\.\s*{re.escape(fname)}\b", def_corpus))
                    bool_fields.append(
                        {
                            "file": rel_path,
                            "line": blk.start_line + off,
                            "structure": blk.name,
                            "field": fname,
                            "tier": tier,
                            "used_in_gate": in_gate,
                        }
                    )

            elif blk.kind in {"theorem", "lemma"}:
                sig, body = _split_sig_proof(blk.text)
                hdr, concl = _split_header_type(sig)
                lname = blk.name.lower()
                has_params = bool(re.search(r"[\(\{][^)\}]*:\s*[^)\}]*[\)\}]", hdr))
                ground_decide = (
                    not has_params
                    and re.fullmatch(r"\s*(?:by\s+)?(?:decide|rfl)\s*", body) is not None
                )
                is_witness = (
                    "nonvacuous" in lname
                    or "witness" in lname
                    or "counterexample" in lname
                    or (not has_params and re.search(r"^\s*(?:let\s+[^∃]+)?∃\b", concl) is not None)
                    or ground_decide
                )
                uses_ind = bool(
                    re.search(r"\binduction\b", body)
                    or (blk.name and re.search(rf"\b{re.escape(blk.name)}\b", body))
                )
                uses_alg = bool(
                    re.search(
                        r"\b(omega|Nat\.div_add_mod|Nat\.mod_lt|Nat\.mul_|Nat\.div_|Int\.mul_|"
                        r"UInt8|shiftRight|shiftLeft|&&&|\|\|\||sumAtoms|totalWellsVol|"
                        r"totalWellsSolute|conformalRank|halfStepSweepUM|nearestGridIndex|"
                        r"distributeTotalAspirated|packIntoContext|sumSliceLens|sumMemoryTokens|"
                        r"dagEdgeSatisfied|pairDisjointOK|allPairsDisjoint|slicesDisjoint|"
                        r"listsDisjoint|splitGuard|bandOutsideSpeech|slotsValidAndDistinct|"
                        r"LicenseClass\.conj|LicenseClass\.disj|effectiveLicense|sweepLine|"
                        r"allowBlockDiagAttn|findWell_update_ne|mem_updateWell)\b",
                        blk.text,
                    )
                )
                has_num_rel = bool(
                    re.search(r"(<|≤|≥|>|\+|\*)", concl.replace("→", " ").replace("↔", " "))
                    and not re.search(r"=\s*(true|false)\b", concl)
                )
                is_iff = ("↔" in concl) and ("_iff" in lname or "soundness" in lname or "equiv" in lname)

                if is_witness:
                    cls = THM_WITNESS_OR_COUNTEREXAMPLE
                elif uses_ind or uses_alg or has_num_rel:
                    cls = THM_GENUINE_DEDUCTIVE
                elif is_iff:
                    cls = THM_BICONDITIONAL_SPEC
                elif re.search(r"\bcases\b", body) and "firstViolation" not in blk.text:
                    cls = THM_GENUINE_DEDUCTIVE
                else:
                    cls = THM_SHALLOW_BOOL_PROJECTION

                theorems.append(
                    {
                        "file": rel_path,
                        "line": blk.start_line,
                        "name": blk.name,
                        "classification": cls,
                        "uses_induction": uses_ind,
                    }
                )

    return {
        "file_count": len(file_map),
        "line_count": total_lines,
        "def_count": def_count,
        "structure_count": structure_count,
        "theorem_count": len(theorems),
        "genuine_algebraic_or_inductive_theorems": sum(
            1 for t in theorems if t["classification"] == THM_GENUINE_DEDUCTIVE
        ),
        "inductive_multi_step_theorems": sum(1 for t in theorems if t["uses_induction"]),
        "biconditional_spec_theorems": sum(
            1 for t in theorems if t["classification"] == THM_BICONDITIONAL_SPEC
        ),
        "shallow_boolean_projection_theorems": sum(
            1 for t in theorems if t["classification"] == THM_SHALLOW_BOOL_PROJECTION
        ),
        "witness_or_counterexample_theorems": sum(
            1 for t in theorems if t["classification"] == THM_WITNESS_OR_COUNTEREXAMPLE
        ),
        "guard_witness_count": guard_count,
        "bool_oracle_field_total": len(bool_fields),
        "high_illusion_bool_oracle_fields": sum(
            1 for b in bool_fields if b["tier"] == BOOL_HIGH_ILLUSION_ORACLE
        ),
        "mechanical_cert_bool_fields": sum(
            1 for b in bool_fields if b["tier"] == BOOL_MECHANICAL_CERT_BIT
        ),
        "internal_state_bool_fields": sum(
            1 for b in bool_fields if b["tier"] == BOOL_INTERNAL_STATE_BIT
        ),
        "numeric_totalization_points": len(totalizations),
        "unguarded_or_truncating_totalization_risks": sum(
            1 for t in totalizations if t["is_risk"]
        ),
        "theorem_names_by_class": {
            cls: [t["name"] for t in theorems if t["classification"] == cls]
            for cls in (
                THM_GENUINE_DEDUCTIVE,
                THM_BICONDITIONAL_SPEC,
                THM_SHALLOW_BOOL_PROJECTION,
                THM_WITNESS_OR_COUNTEREXAMPLE,
            )
        },
        "high_illusion_bool_fields_detail": [
            f"{b['structure']}.{b['field']}"
            for b in bool_fields
            if b["tier"] == BOOL_HIGH_ILLUSION_ORACLE
        ],
        "totalization_risks_detail": [t for t in totalizations if t["is_risk"]],
    }


def _slice_hub_section_for_repo(repo_name: str) -> dict[str, str]:
    """Extract the `AutoLabLean` section corresponding to `repo_name` inside `auto-lab`."""
    meta = PACKAGE_EPISTEMIC_METADATA[repo_name]
    rel_file = str(meta["hub_file"])
    marker = str(meta["hub_section_marker"])
    full_text = (REPO_ROOT / rel_file).read_text(encoding="utf-8")
    lines = full_text.splitlines()

    start_idx: int | None = None
    end_idx = len(lines)
    for idx, ln in enumerate(lines):
        if "/-! ## " in ln and marker in ln:
            start_idx = idx
            continue
        if start_idx is not None and idx > start_idx and ln.strip().startswith("/-! ## "):
            end_idx = idx
            break

    if start_idx is None:
        return {rel_file: full_text}

    # Include matching `#guard` lines from Examples.lean / NovelDirections.lean referencing repo_name
    examples_txt = (REPO_ROOT / "lean" / "AutoLabLean" / "Examples.lean").read_text(
        encoding="utf-8"
    )
    matching_guards: list[str] = []
    ex_lines = examples_txt.splitlines()
    for i, ln in enumerate(ex_lines):
        if f"`{repo_name}`" in ln:
            j = i + 1
            while j < len(ex_lines) and not ex_lines[j].strip().startswith("-- "):
                matching_guards.append(ex_lines[j])
                j += 1

    sliced = "\n".join(lines[start_idx:end_idx])
    if matching_guards:
        sliced = sliced + "\n" + "\n".join(matching_guards)
    return {f"{rel_file}#{repo_name}": sliced}


def _load_pinned_sibling_lean_files(
    repo_name: str,
    pinned_sha: str,
    workspace_root: Path,
) -> dict[str, str] | None:
    """Read `.lean` files from sibling `../<repo>` strictly at `pinned_sha` via `git show` (read-only)."""
    repo_dir = workspace_root / repo_name
    if not (repo_dir / ".git").exists():
        return None
    try:
        ls_proc = subprocess.run(
            ["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", pinned_sha, "lean"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if ls_proc.returncode != 0:
            return None
        lean_paths = sorted(
            p.strip()
            for p in ls_proc.stdout.splitlines()
            if p.strip().endswith(".lean") and ".lake" not in p
        )
        if not lean_paths:
            return None
        loaded: dict[str, str] = {}
        for lp in lean_paths:
            show_proc = subprocess.run(
                ["git", "-C", str(repo_dir), "show", f"{pinned_sha}:{lp}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15.0,
                check=False,
            )
            if show_proc.returncode != 0:
                return None
            loaded[f"../{repo_name}/{lp}"] = show_proc.stdout
        return loaded
    except OSError:
        return None


def audit_autolab_15_lean_packages(
    *,
    workspace_root: Path | None = None,
    fallback_recorded_path: Path | None = DEFAULT_AUDIT_OUTPUT,
) -> dict[str, Any]:
    """Run the full 15-package Lean 4 formalization audit across Auto-Lab.

    Always audits `auto-lab/lean/AutoLabLean/*.lean` live. When all 15 sibling git
    repositories are available at `workspace_root` (default `REPO_ROOT.parent`), also
    audits their dedicated `<repo>/lean/*.lean` packages read-only at the exact commit
    SHAs pinned in `catalog/workspace.manifest.json`. When running in hub-only CI without
    sibling clones, preserves the pinned standalone snapshot from `fallback_recorded_path`
    if available.
    """
    ws_root = workspace_root if workspace_root is not None else REPO_ROOT.parent
    manifest_path = REPO_ROOT / "catalog" / "workspace.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_entries = manifest["repositories"]

    # 1. Whole-hub AutoLabLean audit (all .lean files in auto-lab/lean/)
    hub_files = sorted(
        f for f in (REPO_ROOT / "lean").rglob("*.lean") if ".lake" not in f.parts and "ProtoIRInstances" not in f.parts
    )
    hub_file_map = {
        str(f.relative_to(REPO_ROOT)).replace("\\", "/"): f.read_text(encoding="utf-8")
        for f in hub_files
    }
    hub_total_summary = analyze_lean_corpus(hub_file_map)

    # 2. Load fallback recorded standalone per-repo audit if siblings aren't cloned (e.g. pytest-cpu CI)
    recorded_standalone_by_repo: dict[str, dict[str, Any]] = {}
    if fallback_recorded_path is not None and fallback_recorded_path.is_file():
        try:
            prev = json.loads(fallback_recorded_path.read_text(encoding="utf-8"))
            for pkg in prev.get("packages", []):
                if pkg.get("standalone_pinned_audit") is not None:
                    recorded_standalone_by_repo[str(pkg["repo"])] = pkg[
                        "standalone_pinned_audit"
                    ]
        except (OSError, json.JSONDecodeError):
            recorded_standalone_by_repo = {}

    packages_out: list[dict[str, Any]] = []
    live_siblings_audited = 0

    for entry in manifest_entries:
        repo = str(entry["repo"])
        layer = str(entry["layer"])
        pinned_sha = str(entry["head_sha"])
        meta = PACKAGE_EPISTEMIC_METADATA[repo]

        hub_slice_audit = analyze_lean_corpus(_slice_hub_section_for_repo(repo))

        sib_files = _load_pinned_sibling_lean_files(repo, pinned_sha, ws_root)
        if sib_files is not None:
            standalone_audit: dict[str, Any] | None = analyze_lean_corpus(sib_files)
            live_siblings_audited += 1
            standalone_source = "live_git_pinned_sha"
        elif repo in recorded_standalone_by_repo:
            standalone_audit = recorded_standalone_by_repo[repo]
            standalone_source = "committed_pinned_sha_snapshot"
        else:
            standalone_audit = None
            standalone_source = "unavailable"

        packages_out.append(
            {
                "repo": repo,
                "layer": layer,
                "pinned_head_sha": pinned_sha,
                "deductive_scope": meta["deductive_scope"],
                "hub_section_audit": hub_slice_audit,
                "standalone_pinned_source": standalone_source,
                "standalone_pinned_audit": standalone_audit,
                "explicit_tacit_assumptions": list(meta["tacit_assumptions"]),
                "unformalizable_wetlab_boundaries": list(
                    meta["unformalizable_wetlab_boundaries"]
                ),
            }
        )

    all_standalone_present = all(
        p["standalone_pinned_audit"] is not None for p in packages_out
    )
    standalone_totals: dict[str, Any] | None = None
    if all_standalone_present:
        st_audits = [p["standalone_pinned_audit"] for p in packages_out if p["standalone_pinned_audit"] is not None]
        standalone_totals = {
            "package_count": len(st_audits),
            "live_git_siblings_audited": live_siblings_audited,
            "total_lean_files": sum(a["file_count"] for a in st_audits),
            "total_lean_lines": sum(a["line_count"] for a in st_audits),
            "total_theorems": sum(a["theorem_count"] for a in st_audits),
            "genuine_algebraic_or_inductive_theorems": sum(
                a["genuine_algebraic_or_inductive_theorems"] for a in st_audits
            ),
            "inductive_multi_step_theorems": sum(
                a["inductive_multi_step_theorems"] for a in st_audits
            ),
            "biconditional_spec_theorems": sum(
                a["biconditional_spec_theorems"] for a in st_audits
            ),
            "shallow_boolean_projection_theorems": sum(
                a["shallow_boolean_projection_theorems"] for a in st_audits
            ),
            "witness_or_counterexample_theorems": sum(
                a["witness_or_counterexample_theorems"] for a in st_audits
            ),
            "total_guard_witnesses": sum(a["guard_witness_count"] for a in st_audits),
            "bool_oracle_field_total": sum(
                a["bool_oracle_field_total"] for a in st_audits
            ),
            "high_illusion_bool_oracle_fields": sum(
                a["high_illusion_bool_oracle_fields"] for a in st_audits
            ),
            "mechanical_cert_bool_fields": sum(
                a["mechanical_cert_bool_fields"] for a in st_audits
            ),
            "internal_state_bool_fields": sum(
                a["internal_state_bool_fields"] for a in st_audits
            ),
            "numeric_totalization_points": sum(
                a["numeric_totalization_points"] for a in st_audits
            ),
            "unguarded_or_truncating_totalization_risks": sum(
                a["unguarded_or_truncating_totalization_risks"] for a in st_audits
            ),
        }

    total_tacit = sum(len(p["explicit_tacit_assumptions"]) for p in packages_out)
    total_unformalizable = sum(
        len(p["unformalizable_wetlab_boundaries"]) for p in packages_out
    )

    return {
        "schema_version": "autolab-lean-reflection-audit/v1",
        "standard_reference": "Google DeepMind formal-papers SKILL.md section 3 (totalization guards, non-vacuity witnesses, epistemic formalizability boundary)",
        "audited_package_count": len(packages_out),
        "core_repo_order": list(CORE_REPO_NAMES),
        "hub_unified_lean_summary": hub_total_summary,
        "standalone_15repo_pinned_summary": standalone_totals,
        "epistemic_boundary_totals": {
            "surfaced_tacit_physical_assumptions": total_tacit,
            "documented_unformalizable_wetlab_boundaries": total_unformalizable,
        },
        "packages": packages_out,
    }


# ---------------------------------------------------------------------------
# Step-by-Step Wet-Lab EpistemicProtocolPartitioner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FormalLeanObligation:
    obligation_id: str
    category: str
    target_repo: str
    lean_invariant: str
    verifiable_pre_execution: bool = True


@dataclass(frozen=True)
class ExplicitTacitAssumption:
    assumption_id: str
    statement: str
    violation_failure_mode: str


@dataclass(frozen=True)
class UnformalizableEmpiricalOracle:
    oracle_id: str
    phenomenon: str
    why_unformalizable_in_lean: str
    required_wetlab_control_or_sensor: str


@dataclass
class StepEpistemicDecomposition:
    step_index: int
    step_id: str
    raw_step: str
    formal_lean_obligations: list[FormalLeanObligation] = field(default_factory=list)
    explicit_tacit_assumptions: list[ExplicitTacitAssumption] = field(default_factory=list)
    unformalizable_empirical_oracles: list[UnformalizableEmpiricalOracle] = field(
        default_factory=list
    )


@dataclass
class ProtocolEpistemicPartition:
    protocol_title: str
    step_count: int
    steps: list[StepEpistemicDecomposition]
    total_formal_lean_obligations: int
    total_explicit_tacit_assumptions: int
    total_unformalizable_empirical_oracles: int
    unique_tacit_assumptions: list[str]
    unique_empirical_oracles: list[str]
    deductive_only_badge_would_mislead: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpistemicProtocolPartitioner:
    """Decomposes wet-lab biological & chemical protocols into the 3 honest epistemic layers.

    Given natural-language SOP steps, a list of step dictionaries, or an
    ``autolab-protocol-dag/v1`` graph, extracts per-step:
      1. ``formal_lean_obligations`` (closed-world discrete volumes, tip lifecycle,
         DAG acyclicity & Bernstein confluence, SI unit scaling, heavy-atom conservation),
      2. ``explicit_tacit_assumptions`` (mixing homogeneity strokes, ambient ``22 +- 3 C``,
         ideal-solution volume additivity, vapor-tight seal integrity, ``Bo >= 5`` gravity regime),
      3. ``unformalizable_empirical_oracles`` (cell viability/lysis, RNase degradation,
         protein folding/activity yield, viscous glycerol tip wicking, capillary ``Bo < 5``
         spill physics, multiphase emulsions, solid-state XRD phase purity).
    """

    def _normalize_steps(
        self,
        protocol: str | Sequence[str | Mapping[str, Any]] | Mapping[str, Any],
    ) -> tuple[str, list[tuple[str, str]]]:
        if isinstance(protocol, Mapping):
            title = str(protocol.get("title") or protocol.get("protocol_id") or "protocol_dag")
            nodes = protocol.get("nodes") or protocol.get("steps") or []
            edges = protocol.get("edges") or []
            norm: list[tuple[str, str]] = []
            for idx, node in enumerate(nodes):
                if isinstance(node, Mapping):
                    sid = str(node.get("id") or node.get("step_id") or f"step_{idx + 1}")
                    op = str(node.get("op") or node.get("action") or "")
                    desc = str(node.get("text") or node.get("description") or "")
                    params = " ".join(
                        f"{k}={v}"
                        for k, v in node.items()
                        if k not in {"id", "step_id", "op", "action", "text", "description"}
                    )
                    edge_note = " DAG_EDGES" if edges else ""
                    norm.append((sid, f"{op} {desc} {params}{edge_note}".strip()))
                else:
                    norm.append((f"step_{idx + 1}", str(node).strip()))
            return title, [item for item in norm if item[1]]

        if isinstance(protocol, str):
            raw_lines = [
                re.sub(r"^\s*(?:step\s*\d+[:.)-]|\d+[:.)-]|\*|-)\s*", "", ln, flags=re.IGNORECASE).strip()
                for ln in protocol.splitlines()
            ]
            clean_lines = [ln for ln in raw_lines if ln]
            return "wetlab_text_protocol", [
                (f"step_{i + 1}", ln) for i, ln in enumerate(clean_lines)
            ]

        out: list[tuple[str, str]] = []
        for idx, item in enumerate(protocol):
            if isinstance(item, Mapping):
                sid = str(item.get("step_id") or item.get("id") or f"step_{idx + 1}")
                txt = " ".join(
                    str(v)
                    for k, v in item.items()
                    if k not in {"step_id", "id"} and v is not None
                ).strip()
                out.append((sid, txt))
            else:
                txt = str(item).strip()
                if txt:
                    out.append((f"step_{idx + 1}", txt))
        return "structured_step_protocol", out

    def partition_step(
        self,
        step_index: int,
        step_id: str,
        step_text: str,
        *,
        has_dag_context: bool = False,
    ) -> StepEpistemicDecomposition:
        obligations: list[FormalLeanObligation] = []
        assumptions: list[ExplicitTacitAssumption] = []
        oracles: list[UnformalizableEmpiricalOracle] = []

        low = step_text.lower()

        # --- 1. Formal Lean Obligations (Deductive Closed-World Invariants) ---
        if has_dag_context or any(
            w in low
            for w in (
                "dag",
                "meanwhile",
                "parallel",
                "after ",
                "prior to",
                "before ",
                "join",
                "pool ",
                "combine",
            )
        ):
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_dag_bernstein_confluence",
                    category="dag_acyclicity_and_confluence",
                    target_repo="twinstep",
                    lean_invariant=(
                        "Topological rank tau(u) < tau(v) across precedence edges and Bernstein "
                        "RAW/WAR/WAW vessel-access disjointness across parallel branches"
                    ),
                )
            )

        has_liquid_op = bool(
            re.search(
                r"\b(transfer|aspirat\w*|dispens\w*|pipet\w*|aliquot\w*|dilut\w*|add\b|resuspend\w*|wash\w*|\bmix\b)\b",
                low,
            )
        )
        has_volume_unit = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:ul|μl|ml|nl)\b", low))

        if has_liquid_op or has_volume_unit:
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_exact_volume_and_solute_conservation",
                    category="discrete_volume_and_scaled_solute",
                    target_repo="lab-rehearsal",
                    lean_invariant=(
                        "Totalization-guarded volume & scaled-picomole conservation "
                        "(0 < src.vol, src.deadVol + v <= src.vol, dst.vol + v <= dst.cap)"
                    ),
                )
            )
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_tip_lifecycle_automaton",
                    category="tip_lifecycle",
                    target_repo="stepbot",
                    lean_invariant=(
                        "Mounted clean/compatible tip precondition, min(pipette, tiprack) cap, "
                        "rack tip-depletion conservation, and terminal drop_tip"
                    ),
                )
            )

        if re.search(
            r"\b(\d+(?:\.\d+)?\s*(?:ul|μl|ml|nl|mg|ug|μg|mmol|um|μm|nm|mm|rpm|xg|×g|hz|min|sec|s|h|c\b|°c))",
            low,
        ):
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_si_unit_dimensional_consistency",
                    category="si_units_and_bounds",
                    target_repo="lab-ears",
                    lean_invariant=(
                        "Fixed-point SI unit scaling (0.1 uL, signed TenthC, integer seconds, "
                        "gram mass vs centrifugal x g disambiguation)"
                    ),
                )
            )

        if re.search(
            r"\b(synthesi\w*|coupl\w*|suzuki|amide|ester\w*|cleav\w*|reactant\w*|stoichiometr\w*|equiv\w*|molar)\b",
            low,
        ):
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_elemental_stoichiometry_and_hazard_mask",
                    category="elemental_conservation",
                    target_repo="buy-or-make",
                    lean_invariant=(
                        "13-channel heavy-atom vector balance sum(reactantAtoms) = targetAtoms + leavingDelta "
                        "and incompatible chemical hazard bitmask exclusion"
                    ),
                )
            )

        if re.search(r"\b(incubat\w*|thermocyc\w*|heat\w*|chill\w*|centrifug\w*|shak\w*|wait\b)\b", low):
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_temporal_window_schedule",
                    category="temporal_precedence_window",
                    target_repo="labshift",
                    lean_invariant=(
                        "Instrument mutual exclusion and Bellman-Ford [min_wait, max_wait] holding window feasibility"
                    ),
                )
            )

        if re.search(r"\b(move\b|transport\w*|gantry|arm\b|gripper|plate\s+transfer)\b", low):
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_swept_obstacle_clearance",
                    category="kinematic_clearance",
                    target_repo="lab-hands",
                    lean_invariant="Jacobian Lipschitz swept-segment continuous clearance >= 5 mm",
                )
            )

        if not obligations:
            obligations.append(
                FormalLeanObligation(
                    obligation_id=f"{step_id}_step_order_barrier",
                    category="dag_acyclicity_and_confluence",
                    target_repo="twinstep",
                    lean_invariant="Causal step-ordering barrier preservation within protocol sequence",
                )
            )

        # --- 2. Explicit Tacit Assumptions (Bridging Discrete Math to Physical Reality) ---
        if has_liquid_op:
            mix_m = re.search(r"(\d+)\s*(?:x\s*)?(?:mix|strokes?|reps?|cycles?)", low)
            if mix_m is not None and int(mix_m.group(1)) < 3:
                assumptions.append(
                    ExplicitTacitAssumption(
                        assumption_id=f"{step_id}_under_mixed_homogeneity_warning",
                        statement=(
                            f"Step specifies only {mix_m.group(1)} mix stroke(s); concentration conservation "
                            "tacitly assumes instantaneous diffusion (typically requires >= 3 mix strokes)"
                        ),
                        violation_failure_mode="Vertical concentration stratification causes downstream aliquot bias",
                    )
                )
            else:
                assumptions.append(
                    ExplicitTacitAssumption(
                        assumption_id=f"{step_id}_homogeneous_mixing_and_volume_additivity",
                        statement=(
                            "Homogeneous solute distribution achieved after >= 3 mix strokes and dilute "
                            "ideal-solution volume additivity (dV_mix approx 0)"
                        ),
                        violation_failure_mode=(
                            "Incomplete mixing or alcohol-water molar volume contraction invalidates c1*V1 = c2*V2"
                        ),
                    )
                )

        if re.search(r"\b(rt\b|room\s+temp\w*|ambient)\b", low) or (
            has_liquid_op and not re.search(r"\b\d+\s*°?c\b", low) and "ice" not in low
        ):
            assumptions.append(
                ExplicitTacitAssumption(
                    assumption_id=f"{step_id}_ambient_room_temperature_band",
                    statement="Ambient room temperature remains within 22 +- 3 C and relative humidity >= 35%",
                    violation_failure_mode="Uncontrolled HVAC thermal drift alters reaction rate and micro-volume evaporation",
                )
            )

        if re.search(r"\b(seal\w*|[89]\d\s*°?c|9[58]\s*°?c|pcr|thermocyc\w*|boil\w*)\b", low):
            assumptions.append(
                ExplicitTacitAssumption(
                    assumption_id=f"{step_id}_vapor_tight_seal_integrity",
                    statement="Plate/tube thermal seal forms a uniform vapor-tight barrier across all perimeter & corner wells",
                    violation_failure_mode="Edge-well pinhole evaporation concentrates buffer salts and shifts volume conservation",
                )
            )

        if re.search(r"\b(slosh|transport\w*|gantry|arm\b|shak\w*|96[- ]well)\b", low) and not re.search(
            r"\b(384[- ]well|1536[- ]well|bo\s*<\s*5)\b", low
        ):
            assumptions.append(
                ExplicitTacitAssumption(
                    assumption_id=f"{step_id}_macro_bond_gravity_meniscus",
                    statement="Macro-well gravity-dominated meniscus regime (Bond number Bo >= 5) with clean hydrophilic/polypropylene contact angle",
                    violation_failure_mode="Surfactant lowers surface tension into capillary-creeping regime not bounded by pendulum slosh",
                )
            )

        # --- 3. Unformalizable Empirical Wet-Lab Oracles (Open-World Bio / Continua) ---
        if re.search(
            r"\b(hek\d*|cell\w*|cho\b|hela|jurkat|lysis|lyse\b|transfect\w*|viab\w*|trypsin\w*|culture|pellet)\b",
            low,
        ):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_cell_viability_and_lysis_oracle",
                    phenomenon="Mammalian/cellular membrane lysis efficiency & live-cell physiological viability",
                    why_unformalizable_in_lean=(
                        "Depends on passage-dependent membrane lipid composition, confluence, shear stress, "
                        "and stochastic intracellular signaling lacking closed-form deductive axioms"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Trypan-blue / Calcein-AM live-dead count + detergent positive-lysis control & untreated vehicle blank (>= 2 biological replicates)"
                    ),
                )
            )

        if re.search(r"\b(rna\b|rnase|mrna|trna|cdna|rt[- ]qpcr|trizol|extraction|nuclease)\b", low):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_rnase_degradation_oracle",
                    phenomenon="Ambient RNase enzymatic RNA cleavage & nucleic-acid integrity",
                    why_unformalizable_in_lean=(
                        "Trace picogram RNase contamination on consumables or aerosols degrades RNA continuously "
                        "invisibly to discrete volume/tip state machines"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Bioanalyzer / TapeStation RNA Integrity Number (RIN >= 8.0) + exogenous spike-in RNA & no-template negative control"
                    ),
                )
            )

        if re.search(
            r"\b(enzyme|polymerase|ligase|endonuclease|cas9|crispr|protease|kinase|protein|fold\w*|activity|digest\w*)\b",
            low,
        ):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_protein_folding_and_activity_oracle",
                    phenomenon="Enzyme tertiary folding stability & specific catalytic activity yield",
                    why_unformalizable_in_lean=(
                        "Conformational denaturation at air-liquid interfaces and cofactor/lot activity decay "
                        "cannot be deduced from stoichiometric transfer counts"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Fluorometric or spectrophotometric positive-substrate turnover control + heat-denatured enzyme negative control"
                    ),
                )
            )

        if re.search(r"\b(glycerol|viscous|peg\b|master[- ]?mix|triton|tween|dmso|surfactant)\b", low):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_viscous_rheology_wicking_oracle",
                    phenomenon="Non-Newtonian / viscous glycerol droplet tip-exterior wicking & film retention",
                    why_unformalizable_in_lean=(
                        "3D Navier-Stokes wetting film thickness and capillary breakup at the pipette orifice "
                        "deviate from nominal piston displacement even with dwell-time rules"
                    ),
                    required_wetlab_control_or_sensor=(
                        "In-line aspiration pressure-curve diagnostic + gravimetric microbalance or ratiometric dye volume verification"
                    ),
                )
            )

        if re.search(
            r"\b(384[- ]well|1536[- ]well|bo\s*<\s*5|nanoliter|\dnl\b|capillary|meniscus\s+pin\w*|acoustic\s+dispens\w*)\b",
            low,
        ):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_low_bond_capillary_meniscus_oracle",
                    phenomenon="Capillary-dominated meniscus pinning, corner creeping & spill physics (Bo < 5)",
                    why_unformalizable_in_lean=(
                        "At Bond number Bo = rho*g*R^2/gamma < 5, contact-line hysteresis dominates gravity, "
                        "invalidating flat-surface linear pendulum-slosh theorems"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Capacitive/optical meniscus height check + air-bubble centrifugation spin-down verification"
                    ),
                )
            )

        if re.search(
            r"\b(emulsion|biphasic|phase\s+separat\w*|chloroform|ethyl\s+acetate|aqueous[- ]organic|vortex\w*)\b",
            low,
        ):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_multiphase_emulsion_oracle",
                    phenomenon="Multiphase emulsion coalescence & liquid-liquid interface aspiration boundary",
                    why_unformalizable_in_lean=(
                        "Droplet coalescence timescales and rag-layer formation at liquid-liquid interfaces "
                        "cannot be predicted from single-phase volume accounting"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Optical phase-boundary camera / conductivity liquid-class sensor before Z-height aspiration"
                    ),
                )
            )

        if re.search(r"\b(xrd|lc[- ]?ms|nmr|precipitat\w*|crystalliz\w*|yield|synthesi\w*|suzuki)\b", low):
            oracles.append(
                UnformalizableEmpiricalOracle(
                    oracle_id=f"{step_id}_orthogonal_product_characterization_oracle",
                    phenomenon="Chemical conversion yield, polymorph identity & unreacted precursor ghost-peak separation",
                    why_unformalizable_in_lean=(
                        "Balanced heavy-atom stoichiometry proves mass conservation of a hypothetical equation, "
                        "not thermodynamic conversion or absence of unreacted precursor peaks"
                    ),
                    required_wetlab_control_or_sensor=(
                        "Orthogonal analytical readout (LC-MS / 1H-NMR / Raman) passing precursor-overlap identifiability (`EmpiricalReadoutCertificate`)"
                    ),
                )
            )

        return StepEpistemicDecomposition(
            step_index=step_index,
            step_id=step_id,
            raw_step=step_text,
            formal_lean_obligations=obligations,
            explicit_tacit_assumptions=assumptions,
            unformalizable_empirical_oracles=oracles,
        )

    def partition(
        self,
        protocol: str | Sequence[str | Mapping[str, Any]] | Mapping[str, Any],
    ) -> ProtocolEpistemicPartition:
        """Partition an entire wet-lab protocol step-by-step across the 3 epistemic layers."""
        title, norm_steps = self._normalize_steps(protocol)
        if not norm_steps:
            raise ValueError("Protocol contains zero parseable steps")

        has_dag = isinstance(protocol, Mapping) and bool(protocol.get("edges"))
        step_decomps = [
            self.partition_step(idx, sid, txt, has_dag_context=has_dag)
            for idx, (sid, txt) in enumerate(norm_steps)
        ]

        n_ob = sum(len(s.formal_lean_obligations) for s in step_decomps)
        n_tac = sum(len(s.explicit_tacit_assumptions) for s in step_decomps)
        n_ora = sum(len(s.unformalizable_empirical_oracles) for s in step_decomps)

        uniq_tacit: list[str] = []
        for s in step_decomps:
            for a in s.explicit_tacit_assumptions:
                if a.statement not in uniq_tacit:
                    uniq_tacit.append(a.statement)

        uniq_oracles: list[str] = []
        for s in step_decomps:
            for o in s.unformalizable_empirical_oracles:
                if o.phenomenon not in uniq_oracles:
                    uniq_oracles.append(o.phenomenon)

        return ProtocolEpistemicPartition(
            protocol_title=title,
            step_count=len(step_decomps),
            steps=step_decomps,
            total_formal_lean_obligations=n_ob,
            total_explicit_tacit_assumptions=n_tac,
            total_unformalizable_empirical_oracles=n_ora,
            unique_tacit_assumptions=uniq_tacit,
            unique_empirical_oracles=uniq_oracles,
            deductive_only_badge_would_mislead=(n_tac > 0 or n_ora > 0),
        )


DEMO_BIOLOGICAL_PROTOCOL = """
1. Thaw HEK293T cell pellet on ice and resuspend in 200 uL RNase-free lysis buffer at RT with 3 mix strokes.
2. Pipette 20 uL of 80% glycerol restriction-enzyme master mix into 384-well microplate (Bo < 5) and mix 2 strokes.
3. Meanwhile in a separate reservoir, prepare 8-point 1:10 serial dilution of plasmid DNA control (100 uL per well, 5 mix strokes).
4. Seal plate and incubate at 85 C for 15 min to heat-inactivate enzyme, then transport plate via robotic arm to fluorometer.
"""


# ---------------------------------------------------------------------------
# CLI Entrypoint (`python -m autolab.lean_reflection_audit`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autolab.lean_reflection_audit",
        description=(
            "Run the DeepMind formal-papers-aligned epistemic audit across Auto-Lab's "
            "15 Lean 4 packages and partition wet-lab protocols into deductive obligations, "
            "tacit physical assumptions, and unformalizable empirical oracles."
        ),
    )
    parser.add_argument(
        "--write-json",
        type=Path,
        default=None,
        help="Optional path to write the full 15-repo audit + demo protocol partition JSON.",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default=None,
        help="Protocol text (or path to a text/JSON protocol file) to partition.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON payload to stdout.",
    )
    args = parser.parse_args(argv)

    audit_payload = audit_autolab_15_lean_packages()
    partitioner = EpistemicProtocolPartitioner()

    if args.protocol:
        cand_path = Path(args.protocol)
        if cand_path.is_file():
            raw_txt = cand_path.read_text(encoding="utf-8")
            proto_input: Any = (
                json.loads(raw_txt) if cand_path.suffix.lower() == ".json" else raw_txt
            )
        else:
            proto_input = args.protocol
    else:
        proto_input = DEMO_BIOLOGICAL_PROTOCOL

    demo_partition = partitioner.partition(proto_input).to_dict()
    combined = {
        **audit_payload,
        "demo_protocol_epistemic_partition": demo_partition,
    }

    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(
            json.dumps(combined, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    if args.json:
        print(json.dumps(combined, indent=2))
    else:
        hub = audit_payload["hub_unified_lean_summary"]
        st = audit_payload["standalone_15repo_pinned_summary"]
        print("=== Auto-Lab 15-Package Lean 4 Epistemic Reflection Audit ===")
        print(
            f"Unified Hub (`lean/AutoLabLean`, {hub['file_count']} files, {hub['line_count']} lines):"
        )
        print(
            f"  Theorems: {hub['theorem_count']} "
            f"(genuine_deductive={hub['genuine_algebraic_or_inductive_theorems']}, "
            f"inductive={hub['inductive_multi_step_theorems']}, "
            f"biconditional_spec={hub['biconditional_spec_theorems']}, "
            f"shallow_bool_proj={hub['shallow_boolean_projection_theorems']}, "
            f"witness={hub['witness_or_counterexample_theorems']})"
        )
        print(
            f"  `: Bool` Struct Fields: {hub['bool_oracle_field_total']} "
            f"(high_illusion_oracle={hub['high_illusion_bool_oracle_fields']}, "
            f"mechanical_cert={hub['mechanical_cert_bool_fields']}, "
            f"state_machine_bit={hub['internal_state_bool_fields']})"
        )
        print(
            f"  Totalization Points: {hub['numeric_totalization_points']} "
            f"(unguarded_or_floor_risk={hub['unguarded_or_truncating_totalization_risks']}) | "
            f"`#guard` Witnesses: {hub['guard_witness_count']}"
        )
        if st is not None:
            print(
                f"\nStandalone 15-Repo Pinned Packages ({st['package_count']} repos, "
                f"{st['total_lean_files']} files, {st['total_lean_lines']} lines):"
            )
            print(
                f"  Theorems: {st['total_theorems']} "
                f"(genuine_deductive={st['genuine_algebraic_or_inductive_theorems']}, "
                f"inductive={st['inductive_multi_step_theorems']}, "
                f"biconditional_spec={st['biconditional_spec_theorems']}, "
                f"shallow_bool_proj={st['shallow_boolean_projection_theorems']}, "
                f"witness={st['witness_or_counterexample_theorems']})"
            )
            print(
                f"  `: Bool` Struct Fields: {st['bool_oracle_field_total']} "
                f"(high_illusion_oracle={st['high_illusion_bool_oracle_fields']}, "
                f"mechanical_cert={st['mechanical_cert_bool_fields']}, "
                f"state_machine_bit={st['internal_state_bool_fields']})"
            )
            print(
                f"  Totalization Points: {st['numeric_totalization_points']} "
                f"(unguarded_or_floor_risk={st['unguarded_or_truncating_totalization_risks']}) | "
                f"`#guard` Witnesses: {st['total_guard_witnesses']}"
            )
        print(
            f"\n=== Protocol Partition ({demo_partition['step_count']} steps) ===\n"
            f"  formal_lean_obligations         : {demo_partition['total_formal_lean_obligations']}\n"
            f"  explicit_tacit_assumptions      : {demo_partition['total_explicit_tacit_assumptions']}\n"
            f"  unformalizable_empirical_oracles: {demo_partition['total_unformalizable_empirical_oracles']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
