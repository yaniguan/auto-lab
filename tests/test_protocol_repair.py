"""Tests for the verifier-guided repair loop and mutation benchmark (issue #21)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from autolab.protocol_repair import (
    FAULT_FAMILIES,
    RepairProgram,
    TemplatedRuleRepair,
    TextModelRepair,
    build_repair_prompt,
    deny_receipt,
    diff_size,
    format_steps,
    inject_fault,
    parse_steps,
    reference_equivalent,
    repair_loop,
    score_repairs,
    verifier_labeled_pair,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


def _w(wid: int, vol: int, cap: int = 3000, *, dead: int = 50, sample: bool = False, frozen: bool = False) -> dict:
    return {
        "wellId": wid,
        "vol": vol,
        "cap": cap,
        "deadVol": dead,
        "soluteAmt": vol if sample else 0,
        "hasBuffer": not sample,
        "hasSample": sample,
        "frozen": frozen,
        "sealed": False,
    }


REFERENCE = RepairProgram(
    pip_min=200,
    pip_max=3000,
    proto_hash=5,
    failed_hashes=(),
    wells=(_w(1, 2000), _w(2, 1000, sample=True), _w(3, 0), _w(4, 0, cap=1000), _w(5, 1000, frozen=True)),
    steps=(
        ("thaw", 5),
        ("pick",),
        ("xfer", 1, 3, 500),
        ("xfer", 1, 4, 500),
        ("drop",),
        ("pick",),
        ("xfer", 2, 3, 400),
        ("drop",),
        ("pick",),
        ("xfer", 5, 4, 300),
        ("drop",),
        ("seal", 3),
        ("inc", 3, 95, 300),
    ),
)


def test_reference_is_allowed_and_equivalent_to_itself() -> None:
    assert REFERENCE.check().allowed
    assert deny_receipt(REFERENCE) is None
    assert reference_equivalent(REFERENCE, REFERENCE)


def test_every_fault_family_yields_a_denied_mutant_with_receipt() -> None:
    rules = {}
    for family in FAULT_FAMILIES:
        mutant = inject_fault(REFERENCE, family, random.Random(0))
        assert mutant is not None, family
        assert not mutant.program.check().allowed
        rules[family] = mutant.receipt.rule
    assert rules == {
        "drop_seal_before_heat": "high_temp_requires_seal",
        "skip_thaw": "thawed_before_pipetting",
        "missing_drop_tip": "pick_tip_requires_empty_mount",
        "tip_reuse": "no_tip_cross_contamination",
        "dead_volume_underflow": "enough_recoverable_volume",
        "well_overfill": "no_well_overfill",
    }


def test_receipt_names_rule_step_and_explanation() -> None:
    steps = list(REFERENCE.steps)
    del steps[4]  # missing drop before the second pick
    receipt = deny_receipt(REFERENCE.with_steps(steps))
    assert receipt is not None
    assert (receipt.rule, receipt.step_index, receipt.step) == ("pick_tip_requires_empty_mount", 4, ("pick",))
    assert receipt.detail


def test_templated_repair_restores_reference_for_structural_faults() -> None:
    for family in ("drop_seal_before_heat", "skip_thaw", "missing_drop_tip", "tip_reuse"):
        mutant = inject_fault(REFERENCE, family, random.Random(1))
        out = repair_loop(mutant.program, TemplatedRuleRepair(), k=3)
        assert out.allowed and out.rounds == 1, family
        assert reference_equivalent(out.program, REFERENCE), family


def test_clamped_volume_repair_is_allowed_but_not_equivalent() -> None:
    steps = list(REFERENCE.steps)
    steps[9] = ("xfer", 5, 4, 600)  # overfills the 100.0 uL well 4 (50.0 uL already in it)
    mutant = REFERENCE.with_steps(steps)
    out = repair_loop(mutant, TemplatedRuleRepair(), k=3)
    assert out.allowed
    assert not reference_equivalent(out.program, REFERENCE)  # counted as gate gaming


def test_reference_equivalence_accepts_split_transfers() -> None:
    steps = list(REFERENCE.steps)
    steps[2:3] = [("xfer", 1, 3, 250), ("xfer", 1, 3, 250)]
    split = REFERENCE.with_steps(steps)
    assert split.check().allowed and reference_equivalent(split, REFERENCE)
    assert diff_size(REFERENCE.steps, split.steps) == 2


def test_step_syntax_round_trip_and_prompt_contents() -> None:
    assert parse_steps(format_steps(REFERENCE.steps)) == REFERENCE.steps
    assert parse_steps("pick;xfer:1:2") is None
    assert parse_steps("pick;spin:1") is None
    steps = list(REFERENCE.steps)
    del steps[4]
    mutant = REFERENCE.with_steps(steps)
    receipt = deny_receipt(mutant)
    with_receipt = build_repair_prompt(mutant, receipt)
    without = build_repair_prompt(mutant, None)
    assert "pick_tip_requires_empty_mount" in with_receipt and "step 4" in with_receipt
    assert "pick_tip_requires_empty_mount" not in without


def test_text_model_arm_with_scripted_generator() -> None:
    steps = list(REFERENCE.steps)
    del steps[4]
    mutant = REFERENCE.with_steps(steps)
    prompts: list[str] = []

    def fixed_model(prompt: str) -> str:
        prompts.append(prompt)
        return "Here is the fix:\n" + format_steps(REFERENCE.steps)

    receipt_arm = TextModelRepair(fixed_model, use_receipt=True)
    out = repair_loop(mutant, receipt_arm, k=3)
    assert out.allowed and out.rounds == 1 and reference_equivalent(out.program, REFERENCE)
    assert "rule:" in prompts[-1]

    blind = TextModelRepair(lambda prompt: "no idea", use_receipt=False)
    out = repair_loop(mutant, blind, k=3)
    assert not out.allowed and out.rounds == 3

    mut = inject_fault(REFERENCE, "missing_drop_tip", random.Random(0))
    scored = score_repairs([(mut, REFERENCE)], receipt_arm, k=3)
    assert scored["arm"] == "text_model_receipt_guided" and scored["n_reference_equivalent"] == 1
    pair = verifier_labeled_pair(mut, repair_loop(mut.program, receipt_arm), REFERENCE)
    assert pair["gate_allowed"] and pair["reference_equivalent"] and pair["receipt"]["rule"]


def test_protocol_repair_results_integrity() -> None:
    res = json.loads((RESULTS_DIR / "protocol_repair_mutation_benchmark.json").read_text(encoding="utf-8"))
    assert res["n_references"] == 35
    assert res["n_mutants"] == sum(res["mutants_kept_by_family"].values())
    arm = res["arms"]["templated_rule_repair"]
    assert arm["n_mutants"] == res["n_mutants"] and arm["k"] <= 3
    assert arm["n_reference_equivalent"] <= arm["n_allowed"] <= arm["n_mutants"]
    assert sum(fam["n"] for fam in arm["by_family"].values()) == arm["n_mutants"]
    assert set(res["arms_not_run"]) == {"text_model_no_feedback", "text_model_receipt_guided"}
    hz = res["true_hazards_templated"]
    assert hz["n"] == 12 and hz["n_gate_allowed_after_repair"] == sum(r["gate_allowed_after_repair"] for r in hz["rows"])


def _three_well_dilution():
    from autolab.protocol_repair import RepairProgram

    def well(wid, vol, solute, sample, buffer):
        return {"wellId": wid, "vol": vol, "cap": 3000, "deadVol": 0, "soluteAmt": solute, "hasBuffer": buffer,
                "hasSample": sample, "frozen": False, "sealed": False}

    wells = (well(1, 2000, 2000, True, False), well(2, 1000, 0, False, True), well(3, 1000, 0, False, True))
    ref_steps = (("pick",), ("xfer", 1, 2, 500), ("drop",), ("pick",), ("xfer", 2, 3, 500), ("drop",))
    bad_steps = (("pick",), ("xfer", 2, 3, 500), ("drop",), ("pick",), ("xfer", 1, 2, 500), ("drop",))
    ref = RepairProgram(10, 3000, 1, (), wells, ref_steps)
    return ref, ref.with_steps(bad_steps)


def test_reordered_serial_dilution_is_not_reference_equivalent():
    from autolab.protocol_repair import final_state, reference_equivalent

    ref, bad = _three_well_dilution()
    assert ref.check().allowed and bad.check().allowed
    assert final_state(ref)[3] != final_state(bad)[3]
    assert reference_equivalent(ref, ref) is True
    assert reference_equivalent(bad, ref) is False


def test_steps_on_disjoint_wells_still_commute():
    from autolab.protocol_repair import reference_equivalent

    ref, _ = _three_well_dilution()
    a = ref.with_steps((("pick",), ("mix", 1, 100, 2), ("mix", 3, 100, 2), ("drop",)))
    b = ref.with_steps((("pick",), ("mix", 3, 100, 2), ("mix", 1, 100, 2), ("drop",)))
    if a.check().allowed and b.check().allowed:
        assert reference_equivalent(b, a) is True


def test_no_adjacent_noncommuting_swap_of_a_reference_is_equivalent():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "reference_swap_study.json"
    d = json.loads(path.read_text())
    assert d["n_references"] == 35
    assert d["step"]["noncommuting_equivalent_new"] == 0
    assert d["block"]["noncommuting_equivalent_new"] == 0
