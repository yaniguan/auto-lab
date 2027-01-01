"""Capability-typed `REHEARSAL_CAP` step language: Python mirror of `AutoLabLean.RehearsalCapabilities`.

Extends the 7-operator `REHEARSAL` language with four typed capabilities:

- `("xfera", src, dst, v)`: air dispense (at or above the destination well top). Same checks as
  `xfer`; afterwards the tip carries the source lineage instead of the destination lineage.
- `("ret", well, v)`: same-well return (pre-wet stroke or `disposal_volume` returned to its
  source). Net-zero for the well, checked by the `return_*` rules.
- `("waste", src, v)`: trash as a sink well with unbounded capacity. `v` is removed from `src`
  under the aspiration checks and accounted as wasted volume.
- `("xferb", src, dst, v)`: `disposal_volume` residual blown out into a deck well other than its
  source. Same as `xfer`, except the unmetered volume only needs `1 <= v <= pip_max`.

Every base step behaves exactly as in `autolab.trust_regime.py_check_rehearsal`. The verdict
`extra` field is `"<deck_total>:<wasted>"`, which matches the compiled `autolab-lean` reply to a
`REHEARSAL_CAP` line.
"""

from __future__ import annotations

from typing import Any, Sequence

import subprocess

from autolab.trust_regime import (
    MIN_MIX_REPS,
    LeanBatchKernel,
    TrustVerdict,
    _STEP_LEN,
    _WELL_FLAG_KEYS,
    _WELL_NAT_KEYS,
    _is_nat,
)

CAP_STEP_LEN: dict[str, int] = {**_STEP_LEN, "xfera": 4, "xferb": 4, "ret": 3, "waste": 3}
CAPABILITY_OPS = frozenset({"xfera", "xferb", "ret", "waste"})


def uses_capability_ops(steps: Sequence[tuple[Any, ...]]) -> bool:
    return any(st and st[0] in CAPABILITY_OPS for st in steps)


def _cap_input_error(
    pip_min: Any,
    pip_max: Any,
    proto_hash: Any,
    failed_hashes: Sequence[Any],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> str | None:
    for x in (pip_min, pip_max, proto_hash, *failed_hashes):
        if not _is_nat(x):
            return f"expected a natural number, got {x!r}"
    for w in wells:
        if not (all(_is_nat(w.get(k)) for k in _WELL_NAT_KEYS) and all(k in w for k in _WELL_FLAG_KEYS)):
            return f"bad well spec: {w!r}"
    for st in steps:
        if not (st and isinstance(st[0], str) and CAP_STEP_LEN.get(st[0]) == len(st)):
            return f"unknown step or wrong field count: {st!r}"
        if not all(_is_nat(x) for x in st[1:]):
            return f"expected natural numbers in step {st!r}"
    return None


def _deny(rule: str, detail: str) -> TrustVerdict:
    return TrustVerdict(False, "lab-rehearsal", rule, detail)


def replay_cap_rehearsal(
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    failed_hashes: Sequence[int],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> tuple[TrustVerdict, dict[int, dict[str, Any]], int]:
    """Check a `REHEARSAL_CAP` program and return `(verdict, final_wells_by_id, wasted)`.

    On a deny, the returned wells are the state just before the failing step.
    """
    bad_input = _cap_input_error(pip_min, pip_max, proto_hash, failed_hashes, wells, steps)
    if bad_input is not None:
        return _deny("malformed_input", bad_input), {}, 0
    if proto_hash in failed_hashes:
        return _deny("episodic_recall_fast_deny", "hash previously failed"), {}, 0
    wmap: dict[int, dict[str, Any]] = {}
    for w in wells:
        wid = int(w["wellId"])
        if wid in wmap:
            return _deny("unique_well_ids", "duplicate well ID"), {}, 0
        wmap[wid] = dict(w)
    for w in wells:
        if not (0 <= int(w["vol"]) <= int(w["cap"]) and 0 <= int(w["deadVol"]) <= int(w["cap"])):
            return _deny("initial_state_within_capacity", "invalid initial well capacity"), wmap, 0
    if not (0 < pip_min <= pip_max):
        return _deny("valid_pipette_spec", "invalid pipette range"), wmap, 0

    tip_mode = "none"  # "none" | "clean" | "used"
    tip_vol, tip_sol, tip_buf, tip_samp = 0, 0, False, False
    wasted = 0

    def tip_may_enter(target: dict[str, Any]) -> bool:
        if tip_mode == "none":
            return False
        if tip_mode == "clean":
            return True
        class_ok = ((not tip_samp) or bool(target["hasSample"])) and (
            (not tip_buf) or bool(target["hasBuffer"]) or bool(target["hasSample"])
        )
        if tip_sol == 0:
            return class_ok
        return class_ok and (
            tip_vol > 0 and int(target["vol"]) > 0 and int(target["soluteAmt"]) * tip_vol <= tip_sol * int(target["vol"])
        )

    def tip_after(w: dict[str, Any]) -> None:
        nonlocal tip_mode, tip_vol, tip_sol, tip_buf, tip_samp
        tip_mode = "used"
        tip_vol, tip_sol = int(w["vol"]), int(w["soluteAmt"])
        tip_buf, tip_samp = bool(w["hasBuffer"]), bool(w["hasSample"])

    def take(w: dict[str, Any], v: int) -> int:
        moved = 0 if int(w["vol"]) == 0 else (int(w["soluteAmt"]) * v) // int(w["vol"])
        w["vol"] = int(w["vol"]) - v
        w["soluteAmt"] = int(w["soluteAmt"]) - moved
        return moved

    for st in steps:
        op = st[0]
        if op == "pick":
            if tip_mode != "none":
                return _deny("pick_tip_requires_empty_mount", "tip already mounted"), wmap, wasted
            tip_mode = "clean"
        elif op == "drop":
            if tip_mode == "none":
                return _deny("drop_tip_requires_mounted_tip", "no tip mounted"), wmap, wasted
            tip_mode = "none"
        elif op in ("xfer", "xfera", "xferb"):
            _, s_id, d_id, v = st
            if s_id not in wmap or d_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            src, dst = wmap[s_id], wmap[d_id]
            if s_id == d_id:
                return _deny("distinct_transfer_wells", "src == dst"), wmap, wasted
            if not ((1 if op == "xferb" else pip_min) <= v <= pip_max):
                return _deny("pipette_volume_range", "out of pipette range"), wmap, wasted
            if src["frozen"] or dst["frozen"]:
                return _deny("thawed_before_pipetting", "frozen container"), wmap, wasted
            if src["sealed"] or dst["sealed"]:
                return _deny("unsealed_before_pipetting", "sealed container"), wmap, wasted
            if not tip_may_enter(src):
                return _deny("no_tip_cross_contamination", "tip contamination"), wmap, wasted
            if int(src["deadVol"]) + v > int(src["vol"]):
                return _deny("enough_recoverable_volume", "source underflow"), wmap, wasted
            if int(dst["vol"]) + v > int(dst["cap"]):
                return _deny("no_well_overfill", "destination overflow"), wmap, wasted
            src_buf, src_samp = bool(src["hasBuffer"]), bool(src["hasSample"])
            moved_sol = take(src, v)
            dst["vol"] = int(dst["vol"]) + v
            dst["soluteAmt"] = int(dst["soluteAmt"]) + moved_sol
            dst["hasBuffer"] = bool(dst["hasBuffer"]) or src_buf
            dst["hasSample"] = bool(dst["hasSample"]) or src_samp
            tip_after(src if op == "xfera" else dst)
        elif op == "ret":
            _, w_id, v = st
            if w_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            w = wmap[w_id]
            if not (pip_min <= v <= pip_max):
                return _deny("return_volume_range", "return volume out of range"), wmap, wasted
            if w["frozen"] or w["sealed"]:
                return _deny("return_open_thawed_well", "frozen or sealed"), wmap, wasted
            if not tip_may_enter(w):
                return _deny("no_return_cross_contamination", "return contamination"), wmap, wasted
            if int(w["deadVol"]) + v > int(w["vol"]):
                return _deny("return_sufficient_well_volume", "insufficient well volume"), wmap, wasted
            tip_after(w)
        elif op == "waste":
            _, s_id, v = st
            if s_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            w = wmap[s_id]
            if not (0 < v <= pip_max):
                return _deny("waste_volume_range", "waste volume out of range"), wmap, wasted
            if w["frozen"] or w["sealed"]:
                return _deny("waste_open_thawed_well", "frozen or sealed"), wmap, wasted
            if not tip_may_enter(w):
                return _deny("no_waste_cross_contamination", "waste contamination"), wmap, wasted
            if int(w["deadVol"]) + v > int(w["vol"]):
                return _deny("waste_recoverable_volume", "waste underflow"), wmap, wasted
            take(w, v)
            wasted += v
            tip_after(w)
        elif op == "mix":
            _, w_id, v, reps = st
            if w_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            w = wmap[w_id]
            if reps < MIN_MIX_REPS:
                return _deny("min_mix_reps", "reps < 3"), wmap, wasted
            if not (pip_min <= v <= pip_max):
                return _deny("mix_barrel_volume_range", "mix volume out of range"), wmap, wasted
            if w["frozen"] or w["sealed"]:
                return _deny("mix_open_thawed_well", "frozen or sealed"), wmap, wasted
            if not tip_may_enter(w):
                return _deny("no_mix_cross_contamination", "mix contamination"), wmap, wasted
            if int(w["deadVol"]) + v > int(w["vol"]):
                return _deny("mix_sufficient_well_volume", "insufficient well volume"), wmap, wasted
            tip_after(w)
        elif op == "inc":
            _, w_id, temp_c, dur_s = st
            if w_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            w = wmap[w_id]
            if not (dur_s > 0 and 4 <= temp_c <= 98):
                return _deny("incubate_temp_duration_bounds", "bad temp or duration"), wmap, wasted
            if w["frozen"]:
                return _deny("thaw_before_incubate", "frozen incubate"), wmap, wasted
            if temp_c >= 80 and not w["sealed"]:
                return _deny("high_temp_requires_seal", "unsealed >= 80 C"), wmap, wasted
        elif op == "seal":
            _, w_id = st
            if w_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            if wmap[w_id]["sealed"]:
                return _deny("not_already_sealed", "already sealed"), wmap, wasted
            wmap[w_id]["sealed"] = True
        elif op == "thaw":
            _, w_id = st
            if w_id not in wmap:
                return _deny("known_well_id", "unknown well ID"), wmap, wasted
            if not wmap[w_id]["frozen"]:
                return _deny("thaw_requires_frozen", "already thawed"), wmap, wasted
            wmap[w_id]["frozen"] = False
        else:  # pragma: no cover - rejected by `_cap_input_error`
            return _deny("malformed_input", f"unknown step {op!r}"), wmap, wasted

    if tip_mode != "none":
        return _deny("tip_dropped_at_end", "tip still mounted"), wmap, wasted
    tot = sum(int(w["vol"]) for w in wmap.values())
    return TrustVerdict(True, "lab-rehearsal", "valid", "certified rehearsal", f"{tot}:{wasted}"), wmap, wasted


def py_check_rehearsal_cap(
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    failed_hashes: Sequence[int],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> TrustVerdict:
    """Python mirror of `checkCapRehearsal` (`REHEARSAL_CAP` line of `autolab-lean --batch-tsv`)."""
    return replay_cap_rehearsal(pip_min, pip_max, proto_hash, failed_hashes, wells, steps)[0]


def format_rehearsal_cap_tsv(
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    failed_hashes: Sequence[int],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> str:
    f_csv = ",".join(str(x) for x in failed_hashes)
    w_spec = ";".join(
        f"{w['wellId']}:{w['vol']}:{w['cap']}:{w['deadVol']}:{w['soluteAmt']}:"
        f"{int(bool(w['hasBuffer']))}:{int(bool(w['hasSample']))}:{int(bool(w['frozen']))}:{int(bool(w['sealed']))}"
        for w in wells
    )
    s_spec = ";".join(":".join(str(x) for x in st) for st in steps)
    return f"REHEARSAL_CAP\t{pip_min}\t{pip_max}\t{proto_hash}\t{f_csv}\t{w_spec}\t{s_spec}"


def imported_cap_tsv(imp: Any) -> str:
    """`REHEARSAL_CAP` line for an `ImportedRehearsalProtocol`."""
    return format_rehearsal_cap_tsv(imp.pip_min, imp.pip_max, imp.proto_hash, imp.failed_hashes, imp.wells, imp.steps)


def check_rehearsal_cap(
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    failed_hashes: Sequence[int],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
    *,
    kernel: LeanBatchKernel | None = None,
) -> TrustVerdict:
    """Default `REHEARSAL_CAP` check: the compiled Lean kernel decides, the mirror cross-checks.

    Denies when the kernel is missing (`lean_kernel_unavailable`), fails (`lean_kernel_error`),
    or disagrees with `py_check_rehearsal_cap` (`lean_python_mirror_divergence`).
    """
    py_verdict = py_check_rehearsal_cap(pip_min, pip_max, proto_hash, failed_hashes, wells, steps)
    lean = kernel if kernel is not None else LeanBatchKernel()
    if not lean.available:
        return _deny("lean_kernel_unavailable", "compiled autolab-lean binary not found; denied")
    try:
        (lean_verdict,) = lean.eval_lines(
            [format_rehearsal_cap_tsv(pip_min, pip_max, proto_hash, failed_hashes, wells, steps)]
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return _deny("lean_kernel_error", str(exc))
    if (lean_verdict.allowed, lean_verdict.rule) != (py_verdict.allowed, py_verdict.rule):
        return _deny(
            "lean_python_mirror_divergence",
            f"lean={lean_verdict.allowed}/{lean_verdict.rule} python={py_verdict.allowed}/{py_verdict.rule}",
        )
    return lean_verdict


def check_imported_cap(imp: Any, *, kernel: LeanBatchKernel | None = None) -> TrustVerdict:
    """Default (Lean-kernel) check of an `ImportedRehearsalProtocol`."""
    return check_rehearsal_cap(
        imp.pip_min, imp.pip_max, imp.proto_hash, imp.failed_hashes, imp.wells, imp.steps, kernel=kernel
    )


def py_check_imported_cap(imp: Any) -> TrustVerdict:
    """Python-mirror check of an `ImportedRehearsalProtocol` (screening only)."""
    return py_check_rehearsal_cap(imp.pip_min, imp.pip_max, imp.proto_hash, imp.failed_hashes, imp.wells, imp.steps)


def first_failing_step(
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    failed_hashes: Sequence[int],
    wells: Sequence[dict[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> tuple[int, TrustVerdict] | None:
    """Return `(index, verdict)` of the first step that turns a prefix into a deny.

    `tip_dropped_at_end` on a prefix is not a step failure. Returns None if every prefix passes
    the step checks (the full program may still end with a mounted tip). A step deny stays a
    deny on every longer prefix, so the search is binary.
    """

    def verdict(k: int) -> TrustVerdict:
        return py_check_rehearsal_cap(pip_min, pip_max, proto_hash, failed_hashes, wells, steps[:k])

    def fails(k: int) -> bool:
        v = verdict(k)
        return not v.allowed and v.rule != "tip_dropped_at_end"

    if not steps or not fails(len(steps)):
        return None
    lo, hi = 1, len(steps)
    while lo < hi:
        mid = (lo + hi) // 2
        if fails(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo - 1, verdict(lo)
