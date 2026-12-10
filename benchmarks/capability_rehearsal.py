"""Capability-typed importer & liquid-state refinement study (issues #20 and #22).

Re-runs the 85 pinned real public Opentrons protocols of `real_protocol_rehearsal.py` (same
pinned SHAs, same cache, same audit labels) through the opt-in capability lowering of
`autolab.importers.opentrons_runlog.ImportCapabilities` and the `REHEARSAL_CAP` kernel
(`AutoLabLean` `checkCapRehearsal`, compiled `autolab-lean --batch-tsv`, mirrored by
`autolab.rehearsal_capabilities.py_check_rehearsal_cap`).

Each protocol is simulated once on CPU (`opentrons.simulate`) and the same runlog is imported
under every arm:

- `baseline`: no capabilities (must reproduce `opentrons_library_rehearsal.json`).
- `trash_sink` (#22 week 1): trash as an unbounded sink well + disposal-volume blowout routing.
- `trash_sink+multichannel` (#22 week 2): plus per-channel lane expansion of 8-channel tip cycles
  in protocols that mix 1-channel and 8-channel pipettes.
- `dispense_height` (#20 week 1): `.top()` dispenses are air dispenses (`xfera`).
- `dispense_height+same_well_return` (#20 fuller design): plus `ret` for same-well returns.
- `all`: every capability.

Every deny is matched against the existing code-grounded audit labels
(`DENY_AUDIT_ANNOTATIONS`). Denies that have no label (newly imported protocols, or protocols
whose verdict changed) are listed under `pending_manual_audit`; this script never invents a
label. Denies on a well whose initial volume was never declared and that first receives liquid
get a `soft_warnings: ["unknown_initial_volume"]` tag; they stay denies (fail-closed).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from autolab.importers.opentrons_runlog import (  # noqa: E402
    ImportCapabilities,
    ImportedRehearsalProtocol,
    UnsupportedProtocolStepError,
    _build_command_tree,
    _classify_node,
    _RunlogNode,
    _ul_to_tenths,
    import_runlog,
    prepare_protobuild_python_source,
    simulate_runlog,
)
from autolab.importers.multichannel import expand_mixed_multichannel_runlog  # noqa: E402
from autolab.rehearsal_capabilities import (  # noqa: E402
    check_imported_cap,
    imported_cap_tsv,
)
from autolab.rehearsal_capabilities import first_failing_step as cap_first_failing_step  # noqa: E402
from autolab.trust_regime import LeanBatchKernel, audit_lean_sources, py_check_rehearsal  # noqa: E402
from real_protocol_rehearsal import (  # noqa: E402
    DENY_AUDIT_ANNOTATIONS,
    PINNED_PROTOCOLS,
    PINNED_REPOSITORIES,
    _fetch_pinned_file,
)

ARMS: dict[str, ImportCapabilities] = {
    "baseline": ImportCapabilities(),
    "trash_sink": ImportCapabilities(trash_sink=True),
    "trash_sink+multichannel": ImportCapabilities(trash_sink=True, expand_multichannel=True),
    "dispense_height": ImportCapabilities(dispense_height=True),
    "dispense_height+same_well_return": ImportCapabilities(dispense_height=True, same_well_return=True),
    "all": ImportCapabilities.all(),
}

# Issue #20 week 1: each of the 11 audited false alarms tagged with exactly one abstraction gap
# (from the recorded audit explanations), fixed before any lowering change was measured.
FALSE_ALARM_GAP_TAGS: dict[str, str] = {
    "protocol_library:00a214-protocol-1": "dispense_height",
    "protocol_library:154ec5": "same_well_return",
    "protocol_library:543bf9": "same_well_return",
    "protocol_library:60d861-2": "same_well_return",
    "protocol_library:6cb818": "same_well_return",
    "protocol_library:422b1e": "unknown_initial_volume",
    "protocol_library:0961d2-part1": "unknown_initial_volume",
    "protocol_library:158d42": "unknown_initial_volume",
    "protocol_library:6c27ee": "unknown_initial_volume",
    "protocol_library:76c562": "unknown_initial_volume",
    "protocol_library:56b4ec": "other",  # integer floor rounding of solute on a split transfer
}

BASELINE_FALSE_ALARM_RATE_PCT = 47.8  # summary.audited_false_alarm_rate_pct, reproduced by the `baseline` arm
_VOLUME_RULES = frozenset(
    {"enough_recoverable_volume", "mix_sufficient_well_volume", "return_sufficient_well_volume", "waste_recoverable_volume"}
)
_COMPOSITE_KINDS = frozenset(
    {"COMPOSITE_TRANSFER", "TRANSFER", "DISTRIBUTE", "CONSOLIDATE", "TRANSFER_WITH_LIQUID_CLASS",
     "DISTRIBUTE_WITH_LIQUID_CLASS", "CONSOLIDATE_WITH_LIQUID_CLASS"}
)


def first_failing_step(imp: ImportedRehearsalProtocol) -> tuple[int, list[Any]]:
    """Index and value of the step whose prefix first turns into a deny (ignoring `tip_dropped_at_end`)."""
    found = cap_first_failing_step(imp.pip_min, imp.pip_max, imp.proto_hash, imp.failed_hashes, imp.wells, imp.steps)
    idx = found[0] if found is not None else len(imp.steps) - 1
    return idx, list(imp.steps[idx])


def _failing_well(step: Sequence[Any], rule: str) -> int | None:
    op = step[0]
    if op in ("xfer", "xfera", "xferb"):
        return int(step[2]) if rule == "no_well_overfill" else int(step[1])
    if op in ("mix", "ret", "waste", "inc", "seal", "thaw"):
        return int(step[1])
    return None


def aspirated_tenths(runlog: Sequence[Mapping[str, Any]]) -> int:
    """Total volume the importer must account for: aspirations (MIX strokes excluded) plus
    composite transfers that the simulator logged without child commands."""
    total = 0

    def walk(node: _RunlogNode) -> None:
        nonlocal total
        kind = _classify_node(node)
        if kind == "ASPIRATE":
            total += _ul_to_tenths(float(node.payload["volume"]), "aspirate")
        elif kind in _COMPOSITE_KINDS and node.children:
            for ch in node.children:
                walk(ch)
        elif kind in _COMPOSITE_KINDS and "volume" in node.payload:
            # Composite transfer logged without child commands: lowered from its own payload
            total += _ul_to_tenths(float(node.payload["volume"]), "transfer")

    for root in _build_command_tree(runlog):
        walk(root)
    return total


def lowered_tenths(imp: ImportedRehearsalProtocol) -> int:
    return sum(int(st[-1]) for st in imp.steps if st[0] in ("xfer", "xfera", "xferb", "ret", "waste"))


def _simulate_pinned(cache_dir: Path, only: set[str] | None = None) -> list[dict[str, Any]]:
    """Fetch (cached) and simulate the pinned protocols, optionally restricted to `only` IDs."""
    items = [item for item in PINNED_PROTOCOLS if only is None or item[0] in only]
    with ThreadPoolExecutor(max_workers=12) as pool:
        fetched = list(pool.map(lambda item: (*item, *_fetch_pinned_file(cache_dir, item[1], item[2])), items))
    rows: list[dict[str, Any]] = []
    for pid, repo, rel_path, local_path, file_sha256 in fetched:
        row: dict[str, Any] = {"protocol_id": pid, "repo": repo, "rel_path": rel_path, "file_sha256": file_sha256}
        if repo == "Opentrons/Protocols" and rel_path.endswith(".py.json"):
            pb_obj = json.loads(local_path.read_text(encoding="utf-8"))
            py_src, custom_defs = prepare_protobuild_python_source(pb_obj)
            row["runlog"], _ = simulate_runlog(
                py_src, file_name=f"{pid}.py", protocol_id=pid, custom_labware_defs=custom_defs
            )
        else:
            row["runlog"], _ = simulate_runlog(local_path, protocol_id=pid)
        rows.append(row)
    return rows


def run_arm(name: str, caps: ImportCapabilities, sims: list[dict[str, Any]], kernel: LeanBatchKernel) -> dict[str, Any]:
    protocols: list[dict[str, Any]] = []
    imported: list[tuple[dict[str, Any], ImportedRehearsalProtocol, Any]] = []
    unsupported: Counter[str] = Counter()
    accounting = {"checked": 0, "exact": 0, "blowout_to_source": 0, "lowered_exceeds_aspirated": 0}

    for sim in sims:
        row: dict[str, Any] = {"protocol_id": sim["protocol_id"]}
        try:
            imp = import_runlog(sim["runlog"], protocol_id=sim["protocol_id"], capabilities=caps)
        except UnsupportedProtocolStepError as exc:
            unsupported[exc.reason] += 1
            row.update({"status": "unsupported", "unsupported_reason": exc.reason})
            protocols.append(row)
            continue
        verdict = check_imported_cap(imp)
        row.update(
            {
                "status": "allowed" if verdict.allowed else "denied",
                "rule": verdict.rule,
                "n_wells": len(imp.wells),
                "n_steps": len(imp.steps),
                "channel_mode": imp.channel_mode,
                "capabilities_used": list(imp.capabilities_used),
            }
        )
        protocols.append(row)
        imported.append((row, imp, verdict))

        # Volume accounting: every aspirated 0.1 uL must reappear in xfer/xfera/ret/waste steps,
        # except liquid blown back into its own source well (a recorded non-mutating command).
        log = sim["runlog"]
        if "multichannel_lanes" in imp.capabilities_used:
            log = expand_mixed_multichannel_runlog(log) or log
        asp, low = aspirated_tenths(log), lowered_tenths(imp)
        accounting["checked"] += 1
        if low > asp:
            accounting["lowered_exceeds_aspirated"] += 1
            row["lowered_exceeds_aspirated_tenths"] = low - asp
        elif "BLOW_OUT_TO_SOURCE" in imp.non_mutating_commands:
            accounting["blowout_to_source"] += 1
        elif low == asp:
            accounting["exact"] += 1
        else:
            row["unaccounted_tenths"] = asp - low

    lean_verdicts = kernel.eval_lines([imported_cap_tsv(imp) for _, imp, _ in imported])
    mismatches = 0
    base_cross_mismatches = 0
    for (row, imp, py_v), lean_v in zip(imported, lean_verdicts):
        if (lean_v.allowed, lean_v.rule, lean_v.extra) != (py_v.allowed, py_v.rule, py_v.extra):
            mismatches += 1
        if not imp.capabilities_used:
            base_v = py_check_rehearsal(imp.pip_min, imp.pip_max, imp.proto_hash, imp.failed_hashes, imp.wells, imp.steps)
            if (base_v.allowed, base_v.rule) != (py_v.allowed, py_v.rule):
                base_cross_mismatches += 1
        if py_v.allowed:
            continue
        fail_idx, fail_step = first_failing_step(imp)
        row["failing_step_index"] = fail_idx
        row["failing_step"] = fail_step
        well = _failing_well(fail_step, py_v.rule)
        if py_v.rule in _VOLUME_RULES and well is not None and well in imp.undeclared_volume_well_ids:
            row["soft_warnings"] = ["unknown_initial_volume"]

    denied = [r for r in protocols if r["status"] == "denied"]
    audited, pending = [], []
    for r in denied:
        label = DENY_AUDIT_ANNOTATIONS.get(r["protocol_id"])
        if label is None:
            pending.append(
                {k: r[k] for k in ("protocol_id", "rule", "failing_step_index", "failing_step", "capabilities_used")}
            )
        else:
            audited.append({"protocol_id": r["protocol_id"], "rule": r["rule"], "classification": label[0]})

    true_hazards = {pid for pid, (cls, _) in DENY_AUDIT_ANNOTATIONS.items() if cls == "true_hazard"}
    false_alarms = {pid for pid, (cls, _) in DENY_AUDIT_ANNOTATIONS.items() if cls == "abstraction_false_alarm"}
    status = {r["protocol_id"]: r["status"] for r in protocols}
    n_audited_fa = sum(1 for a in audited if a["classification"] == "abstraction_false_alarm")
    n_imported = len(imported)
    fa_left = sorted(pid for pid in false_alarms if status.get(pid) == "denied")

    return {
        "capabilities": caps.__dict__,
        "summary": {
            "n_total": len(protocols),
            "n_imported": n_imported,
            "n_unsupported": len(protocols) - n_imported,
            "n_allowed": sum(1 for r in protocols if r["status"] == "allowed"),
            "n_denied": len(denied),
            "lean_python_mirror_mismatches": mismatches,
            "rehearsal_vs_rehearsal_cap_mismatches_on_base_programs": base_cross_mismatches,
            "audited_true_hazards_still_denied": sum(1 for pid in true_hazards if status.get(pid) == "denied"),
            "audited_true_hazards_total": len(true_hazards),
            "audited_false_alarms_still_denied": len(fa_left),
            "audited_false_alarms_total": len(false_alarms),
            "audited_denies_count": len(audited),
            "audited_false_alarm_rate_pct_among_labeled_denies": round(100.0 * n_audited_fa / max(1, len(audited)), 1),
            "pending_manual_audit_count": len(pending),
            "soft_warning_unknown_initial_volume_count": sum(1 for r in denied if r.get("soft_warnings")),
        },
        "volume_accounting": accounting,
        "unsupported_by_reason": dict(sorted(unsupported.items(), key=lambda kv: (-kv[1], kv[0]))),
        "deny_counts_by_rule": dict(sorted(Counter(r["rule"] for r in denied).items(), key=lambda kv: (-kv[1], kv[0]))),
        "false_alarms_still_denied": [
            {"protocol_id": pid, "gap": FALSE_ALARM_GAP_TAGS[pid], "rule": next(r["rule"] for r in denied if r["protocol_id"] == pid)}
            for pid in fa_left
        ],
        "pending_manual_audit": pending,
        "protocols": protocols,
    }


def run_capability_rehearsal(cache_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    audit = audit_lean_sources()
    if not audit["zero_sorry_verified"]:
        raise RuntimeError(f"Lean zero-sorry audit failed: {audit['violations']}")
    kernel = LeanBatchKernel()
    if not kernel.available:
        raise RuntimeError("Compiled `autolab-lean` binary not found; run `lake build` in `lean/` first.")
    assert set(FALSE_ALARM_GAP_TAGS) == {
        pid for pid, (cls, _) in DENY_AUDIT_ANNOTATIONS.items() if cls == "abstraction_false_alarm"
    }

    eff_cache = cache_dir if cache_dir is not None else (REPO_ROOT / ".cache" / "opentrons_protocols")
    eff_cache.mkdir(parents=True, exist_ok=True)
    sims = _simulate_pinned(eff_cache)
    arms = {name: run_arm(name, caps, sims, kernel) for name, caps in ARMS.items()}

    base_imported = {r["protocol_id"] for r in arms["baseline"]["protocols"] if r["status"] != "unsupported"}
    for name, arm in arms.items():
        newly = sorted(r["protocol_id"] for r in arm["protocols"] if r["status"] != "unsupported" and r["protocol_id"] not in base_imported)
        arm["newly_imported"] = newly
        arm["summary"]["n_newly_imported"] = len(newly)

    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lean_toolchain": "leanprover/lean4:v4.36.0",
        "simulator_backend": "opentrons.simulate (CPU)",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "pinned_repositories": PINNED_REPOSITORIES,
        "baseline_false_alarm_rate_pct": BASELINE_FALSE_ALARM_RATE_PCT,
        "false_alarm_gap_tags": FALSE_ALARM_GAP_TAGS,
        "false_alarm_gap_counts": dict(Counter(FALSE_ALARM_GAP_TAGS.values())),
        "audit_policy": (
            "Deny labels are reused only from the existing code-grounded audit in real_protocol_rehearsal.py. "
            "Every other deny is listed under pending_manual_audit and is not counted in any false-alarm rate."
        ),
        "arms": arms,
    }


def main() -> int:
    payload = run_capability_rehearsal()
    out_path = REPO_ROOT / "benchmarks" / "results" / "opentrons_capability_rehearsal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: arm["summary"] for name, arm in payload["arms"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
