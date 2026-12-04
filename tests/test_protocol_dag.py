"""Comprehensive tests for `autolab.protocol_dag` and `autolab.llm_dag_parser`."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import pytest

from autolab.catalog import REPO_ROOT
from autolab.llm_dag_parser import (
    AnthropicBackend,
    CallableLLMBackend,
    GeminiBackend,
    LLMProtocolDAGParser,
    OpenAICompatibleBackend,
    VerifierCounterexample,
)
from autolab.protocol_dag import (
    PROTOCOL_DAG_SCHEMA_VERSION,
    DependencyEdge,
    ProtocolDAG,
    ProtocolStepNode,
    WellDeclaration,
    WellDeltaSpec,
    build_protocol_dag,
    compile_any_protocol,
    compile_eln_to_dag,
    compile_opentrons_to_dag,
    compile_rehearsal_to_dag,
    compile_xdl_to_dag,
    main as dag_cli_main,
    solve_temporal_schedule,
    verify_protocol_dag,
)
from autolab.trust_regime import format_rehearsal_tsv


# ---------------------------------------------------------------------------
# 1. All 5 Auto-Lab Protocol Formats -> Canonical Verified `ProtocolDAG`
# ---------------------------------------------------------------------------


def test_format1_opentrons_json_compiles_parallel_plate_prep_into_verified_dag() -> None:
    ot_json = {
        "schemaVersion": 7,
        "metadata": {"protocolName": "Parallel Mastermix Prep"},
        "labware": {
            "trough1": {"loadName": "nest_12_reservoir_15ml"},
            "plateA": {"loadName": "corning_96_wellplate_360ul_flat"},
            "plateB": {"loadName": "corning_96_wellplate_360ul_flat"},
        },
        "pipettes": {"p300": {"name": "p300_single_gen2"}},
        "commands": [
            {"commandType": "pickUpTip", "params": {"pipetteId": "p300", "labwareId": "tips", "wellName": "A1"}},
            {"commandType": "aspirate", "params": {"pipetteId": "p300", "labwareId": "trough1", "wellName": "A1", "volume": 60}},
            {"commandType": "dispense", "params": {"pipetteId": "p300", "labwareId": "plateA", "wellName": "A1", "volume": 60}},
            {"commandType": "dropTip", "params": {"pipetteId": "p300", "labwareId": "trash", "wellName": "A1"}},
            {"commandType": "pickUpTip", "params": {"pipetteId": "p300", "labwareId": "tips", "wellName": "A2"}},
            {"commandType": "aspirate", "params": {"pipetteId": "p300", "labwareId": "trough1", "wellName": "A1", "volume": 60}},
            {"commandType": "dispense", "params": {"pipetteId": "p300", "labwareId": "plateB", "wellName": "B1", "volume": 60}},
            {"commandType": "dropTip", "params": {"pipetteId": "p300", "labwareId": "trash", "wellName": "A1"}},
            {"commandType": "thermocycler/closeLid", "params": {"labwareId": "plateA", "wellName": "A1"}},
            {"commandType": "thermocycler/runProfile", "params": {"labwareId": "plateA", "wellName": "A1"}},
        ],
    }
    dag, verdict = compile_any_protocol(json.dumps(ot_json))
    assert verdict.passed is True, verdict
    assert dag.source_format == "opentrons"
    report = dag.analyze()
    assert report.max_parallel_width >= 2
    assert report.parallel_speedup > 1.0


def test_format2_rehearsal_tsv_lowering_frozen_auto_thaw_and_quarantine_hash() -> None:
    wells = [
        {"wellId": 1, "vol": 2500, "cap": 3000, "deadVol": 50, "soluteAmt": 0, "hasBuffer": True, "hasSample": False, "frozen": False, "sealed": False},
        {"wellId": 2, "vol": 0, "cap": 3000, "deadVol": 50, "soluteAmt": 0, "hasBuffer": False, "hasSample": False, "frozen": False, "sealed": False},
        {"wellId": 3, "vol": 0, "cap": 3000, "deadVol": 50, "soluteAmt": 0, "hasBuffer": False, "hasSample": False, "frozen": False, "sealed": False},
    ]
    steps = [
        ("pick",),
        ("xfer", 1, 2, 1000),  # 100.0 uL -> 100,000 nL
        ("drop",),
        ("pick",),
        ("xfer", 1, 3, 800),   # 80.0 uL -> 80,000 nL (parallel segment on W3!)
        ("seal", 3),
        ("inc", 3, 95, 180),
        ("drop",),
    ]
    tsv = format_rehearsal_tsv(100, 3000, 404, [], wells, steps)
    dag, verdict = compile_any_protocol(tsv)
    assert verdict.passed is True, verdict
    assert dag.source_format == "rehearsal"
    assert dag.nodes[0].volume_nl == 100_000
    assert dag.analyze().max_parallel_width >= 2

    # Quarantined protocol hash in `failed_hashes` fails closed
    bad_tsv = format_rehearsal_tsv(100, 3000, 404, [404, 999], wells, steps)
    _, bad_verdict = compile_any_protocol(bad_tsv)
    assert bad_verdict.passed is False
    assert bad_verdict.rule == "dag_deterministic_rule_violation"


def test_format3_xdl_xml_synthesis_procedure_parallel_prep_repeat_and_xxe_guard() -> None:
    xdl_xml = """<Synthesis id="amide-coupling">
      <Hardware>
        <Component id="reactor1" type="reactor" max_volume="50 mL" />
        <Component id="flask_b" type="flask" max_volume="25 mL" />
      </Hardware>
      <Reagents>
        <Reagent id="THF" />
        <Reagent id="amine" />
        <Reagent id="EtOH" />
      </Reagents>
      <Procedure>
        <Prep>
          <Add vessel="reactor1" reagent="THF" volume="10 mL" time="30 s" />
          <Add vessel="flask_b" reagent="amine" volume="5 mL" time="30 s" />
        </Prep>
        <Reaction>
          <Transfer from_vessel="flask_b" to_vessel="reactor1" volume="5 mL" />
          <HeatChill vessel="reactor1" temp="0 C" time="5 min" />
          <Stir vessel="reactor1" volume="2 mL" time="10 min" />
        </Reaction>
        <Workup>
          <Repeat repeats="2">
            <WashSolid vessel="reactor1" solvent="EtOH" volume="5 mL" />
          </Repeat>
          <Centrifuge vessel="reactor1" time="2 min" />
        </Workup>
      </Procedure>
    </Synthesis>"""

    dag, verdict = compile_any_protocol(xdl_xml)
    assert verdict.passed is True, verdict
    assert dag.source_format == "xdl"
    assert dag.analyze().max_parallel_width >= 2
    assert sum(1 for n in dag.nodes if n.op == "wash") == 2
    assert any(n.op == "seal_plate" for n in dag.nodes)

    # Reject XML DOCTYPE / ENTITY injection
    with pytest.raises(ValueError, match="DOCTYPE"):
        compile_xdl_to_dag('<!DOCTYPE foo [<!ENTITY xxe "bad">]><Synthesis><Procedure/></Synthesis>')


def test_format4_eln_reaction_steps_with_quench_deadline() -> None:
    eln = {
        "reaction_id": "rxn-grignard-01",
        "vessels": {
            "reactor_main": {"capacity": "50 mL", "initial_volume": "0 mL"},
            "quench_pot": {"capacity": "25 mL", "initial_volume": "0 mL"},
        },
        "actions": [
            {"action_type": "ADD", "vessel": "reactor_main", "reagent": "THF", "amount": {"volume": "10 mL"}, "duration": "10 s"},
            {"action_type": "ADD", "vessel": "quench_pot", "reagent": "NH4Cl", "amount": {"volume": "5 mL"}, "duration": "45 s"},
            {"action_type": "QUENCH", "source_vessel": "quench_pot", "vessel": "reactor_main", "reagent": "NH4Cl", "volume": "5 mL", "quench_deadline": "15 s"},
            {"action_type": "STIR", "vessel": "reactor_main", "conditions": {"temperature": "RT", "duration": "5 min"}},
            {"action_type": "SAMPLE", "vessel": "reactor_main"},
        ],
    }
    dag, verdict = compile_any_protocol(eln)
    assert verdict.passed is True, verdict
    assert dag.source_format == "eln"
    # Bellman-Ford delays fast `reactor_main` THF addition so `QUENCH` occurs within 15s of `reactor_main` completion!
    assert dag.start_times_s[0] >= 20


# ---------------------------------------------------------------------------
# 2. Format 5: Non-Standard Bench Prose, Messy CSV, Vague Traps & CEGAR Repair
# ---------------------------------------------------------------------------


def test_format5_nonstandard_prose_retroactive_shorthand_parallel_and_csv() -> None:
    prose = (
        "Add 20 uL enzyme to A1 after chilling A1 on ice for 5 min and adding 80 uL buffer to A1. "
        "Meanwhile, prepare substrate in B1 by adding 50 \u03bcL substrate to B1 and incubating B1 O/N at RT. "
        "Wash A1 3x with 0.2 mL EtOH."
    )
    dag, verdict = compile_any_protocol(prose)
    assert verdict.passed is True, verdict
    assert dag.source_format == "prose"

    # Chill (4000 mC, 300s) and buffer (80,000 nL) precede enzyme (20,000 nL)
    assert dag.nodes[0].op == "incubate" and dag.nodes[0].temp_milli_c == 4_000 and dag.nodes[0].duration_s == 300
    assert dag.nodes[1].op == "transfer" and dag.nodes[1].volume_nl == 80_000
    assert dag.nodes[2].op == "transfer" and dag.nodes[2].volume_nl == 20_000
    assert dag.rank_map[0] < dag.rank_map[2] and dag.rank_map[1] < dag.rank_map[2]

    # Parallel B1 branch has O/N = 57,600s at RT = 25,000 mC
    assert any(n.duration_s == 57_600 and n.temp_milli_c == 25_000 for n in dag.nodes)
    assert dag.analyze().max_parallel_width >= 2
    assert sum(1 for n in dag.nodes if n.op == "wash" and n.volume_nl == 200_000) == 3

    # Messy CSV table with free-text instruction column
    messy_csv = (
        "step,branch,instruction\n"
        "1,b_a,\"Add 50 \u03bcL buffer to A1\"\n"
        "2,b_b,\"Add 0.05 mL substrate to B1\"\n"
        "3,b_a,\"Thermocycle A1 for 10 min\"\n"
    )
    csv_dag, csv_verdict = compile_any_protocol(messy_csv)
    assert csv_verdict.passed is True, csv_verdict
    assert csv_dag.analyze().max_parallel_width >= 2


@pytest.mark.parametrize(
    "vague_input",
    [
        "Add a splash of acid to A1.",
        "Dispense a pinch of catalyst into reactor1.",
        "Add some THF to A2 and mix for 30 s.",
        "<Synthesis><Procedure><Add vessel='r1' reagent='HCl' volume='a few drops'/></Procedure></Synthesis>",
    ],
)
def test_vague_quantity_traps_abstain_fail_closed_across_prose_and_xdl(vague_input: str) -> None:
    _, verdict = compile_any_protocol(vague_input)
    assert verdict.passed is False
    assert verdict.rule == "dag_deterministic_rule_violation"

    # Hallucination firewall: even if an external LLM guesses 25 uL for 'a splash', parser blocks it!
    if not vague_input.startswith("<"):
        rogue = CallableLLMBackend(
            lambda _txt, _fb: {"steps": [{"op": "transfer", "source": "res:acid", "dest": "plate:A1", "volume_nl": 25_000}]}
        )
        res = LLMProtocolDAGParser(backend=rogue).parse_and_verify(vague_input)
        assert res.passed is False
        assert res.abstained_vague is True


def test_cegar_self_repair_and_https_backends() -> None:
    def multi_round_llm(_txt: str, fb: Sequence[VerifierCounterexample]) -> dict[str, Any]:
        if len(fb) == 0:
            # Emit cyclic DAG on attempt 0
            d = build_protocol_dag(
                [
                    {"op": "transfer", "source": "res:a", "dest": "plate:A1", "volume_nl": 50_000},
                    {"op": "mix", "well": "plate:A1", "volume_nl": 25_000},
                ]
            ).to_dict()
            d["edges"].append({"src": 1, "dst": 0, "hazard": "RAW", "resource": "plate:A1", "min_lag_s": 0, "max_lag_s": None})
            return d
        assert fb[0].rule == "dag_topological_cycle_or_rank_fault"
        return {
            "protocol_id": "cegar-fixed",
            "steps": [
                {"op": "transfer", "source": "res:a", "dest": "plate:A1", "volume_nl": 50_000},
                {"op": "mix", "well": "plate:A1", "volume_nl": 25_000},
            ],
        }

    parser = LLMProtocolDAGParser(backend=CallableLLMBackend(multi_round_llm))
    assert parser.parse_and_verify("Add 50 uL a to A1 and mix.", max_repairs=0).passed is False
    repaired = parser.parse_and_verify("Add 50 uL a to A1 and mix.", max_repairs=2)
    assert repaired.passed is True
    assert repaired.repair_iterations == 1

    # Mocked HTTPS backends (OpenAI-compatible, Gemini, Anthropic)
    ok_body = json.dumps({"steps": [{"op": "transfer", "source": "res:w", "dest": "plate:A1", "volume_nl": 40_000}]})

    class _Resp(io.BytesIO):
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    with patch("urllib.request.urlopen", return_value=_Resp(json.dumps({"choices": [{"message": {"content": ok_body}}]}).encode())):
        assert LLMProtocolDAGParser(OpenAICompatibleBackend(api_key="k")).parse_and_verify("Add 40 uL w to A1.").passed
    with patch("urllib.request.urlopen", return_value=_Resp(json.dumps({"candidates": [{"content": {"parts": [{"text": ok_body}]}}]}).encode())):
        assert LLMProtocolDAGParser(GeminiBackend(api_key="k")).parse_and_verify("Add 40 uL w to A1.").passed
    with patch("urllib.request.urlopen", return_value=_Resp(json.dumps({"content": [{"text": ok_body}]}).encode())):
        assert LLMProtocolDAGParser(AnthropicBackend(api_key="k")).parse_and_verify("Add 40 uL w to A1.").passed


# ---------------------------------------------------------------------------
# 3. All 7 Formal Verifier Boundary Rejections, Exports, CLI & Optional Lean Parity
# ---------------------------------------------------------------------------


def test_all_seven_formal_verifier_boundary_rejections() -> None:
    clean = build_protocol_dag(
        [
            {"op": "transfer", "source": "res:s", "dest": "plate:A1", "volume_nl": 60_000, "branch_id": "b1"},
            {"op": "transfer", "source": "res:s", "dest": "plate:B1", "volume_nl": 60_000, "branch_id": "b2"},
            {"op": "seal_plate", "wells": ["plate:A1", "plate:B1"]},
            {"op": "thermocycle", "wells": ["plate:A1", "plate:B1"], "duration_s": 30},
        ],
        initial_wells={"res:s": {"init_vol_nl": 200_000, "cap_vol_nl": 500_000, "is_shared_source": True}},
    )
    assert verify_protocol_dag(clean).passed is True

    # 1. Empty / dangling graph
    d1 = ProtocolDAG("empty", "steps", (), (), (), {}, {})
    assert verify_protocol_dag(d1).rule == "dag_well_formed_graph"

    # 2. Deterministic / vague flag
    d2 = ProtocolDAG(**{**clean.__dict__, "no_unresolved_vague": False})
    assert verify_protocol_dag(d2).rule == "dag_deterministic_rule_violation"

    # 3. Cycle
    d3 = ProtocolDAG(**{**clean.__dict__, "edges": (*clean.edges, DependencyEdge(3, 0, "RAW", "plate:A1"))})
    assert verify_protocol_dag(d3).rule == "dag_topological_cycle_or_rank_fault"

    # 4. Unscheduled hazard race
    d4 = ProtocolDAG(**{**clean.__dict__, "edges": tuple(e for e in clean.edges if e.src != 0)})
    assert verify_protocol_dag(d4).rule == "dag_unscheduled_hazard_race"

    # 5. Hygiene fault (unsealed thermocycle)
    bad_n3 = ProtocolStepNode(**{**clean.nodes[3].__dict__, "container_sealed": False, "cap_open": True})
    d5 = ProtocolDAG(**{**clean.__dict__, "nodes": (*clean.nodes[:3], bad_n3)})
    assert verify_protocol_dag(d5).rule == "dag_hygiene_interlock_fault"

    # 6. Parallel shared-source underflow (100 uL stock vs 60 uL + 60 uL concurrent draws)
    scarce = (WellDeclaration("res:s", 0, 100_000, 500_000, True), *clean.wells[1:])
    d6 = ProtocolDAG(**{**clean.__dict__, "wells": scarce})
    assert verify_protocol_dag(d6).rule == "dag_volume_bounds_or_shared_source_fault"

    # 7. Violated `max_lag_s` quench deadline
    tight_edges = tuple(DependencyEdge(e.src, e.dst, e.hazard, e.resource, e.min_lag_s, 1 if e.src == 0 else None) for e in clean.edges)
    late_starts = {**clean.start_times_s, 2: 50, 3: 60}
    d7 = ProtocolDAG(**{**clean.__dict__, "edges": tight_edges, "start_times_s": late_starts})
    assert verify_protocol_dag(d7).rule == "dag_temporal_schedule_fault"


def test_cli_exports_and_optional_sibling_lean_tsv_parity(tmp_path: Path, capsys: Any) -> None:
    assert dag_cli_main(["demo", "--json"]) == 0
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["passed"] is True
    assert demo_out["schema_version"] == PROTOCOL_DAG_SCHEMA_VERSION

    out_json = tmp_path / "dag.json"
    assert dag_cli_main(["compile", "Add 50 uL buffer to A1. Meanwhile, add 50 uL buffer to B1.", "-o", str(out_json)]) == 0
    assert out_json.is_file()
    assert dag_cli_main(["verify", str(out_json), "--json"]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["passed"] is True

    dag = ProtocolDAG.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert "flowchart TD" in dag.to_mermaid()
    assert "digraph" in dag.to_dot()
    tsv_line = dag.to_lean_tsv_line()
    assert tsv_line.startswith("DAG\t1\t1\t")

    # If sibling `lab-verify` Lean binary is built locally, cross-check `to_lean_tsv_line()` directly!
    sib_bins = [
        REPO_ROOT.parent / "lab-verify" / "lean" / ".lake" / "build" / "bin" / "lab-verify-lean.exe",
        REPO_ROOT.parent / "lab-verify" / "lean" / ".lake" / "build" / "bin" / "lab-verify-lean",
    ]
    lean_bin = next((b for b in sib_bins if b.is_file()), None)
    if lean_bin is not None:
        import subprocess

        proc = subprocess.run([str(lean_bin), "--batch-tsv"], input=tsv_line + "\n", capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert proc.stdout.strip().startswith("OK\tdag\tALLOW")
