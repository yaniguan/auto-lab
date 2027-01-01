"""Tests for the pre-execution Critic loop, SQLite+JSONL rollout ledger, flywheel, and local Studio server."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import pytest

from autolab.protocol.fuzzy_lean_ir import find_fuzzy_lean_binary
from autolab.world_model.critic import (
    CriticThresholds,
    evaluate_protocol_critic,
    run_critic_loop,
)
from autolab.world_model.flywheel import (
    build_brain_context,
    export_posttrain_preferences,
    fit_wetlab_residual_calibrator,
    records_to_jsonl,
)
from autolab.world_model.ledger import RolloutLedger, compute_protocol_diff
from autolab.world_model.studio_server import create_studio_server


def _unsafe_high_evap_protocol() -> dict:
    return {
        "protocol_id": "custom/unsafe_evap_assay",
        "title": "Unsafe High-Evap Draft Assay",
        "plate_format": 96,
        "reagent_id": "aqueous_pbs",
        "labware_material": "pp_standard",
        "ambient_rh": 0.55,
        "initial_reservoirs_ul": {"res:1": 5000.0, "res:3": 0.0},
        "steps": [
            {
                "step_index": 0,
                "op": "aspirate",
                "instrument": "liquid_handler",
                "source": "res:3",
                "dest": "pipette",
                "volume_ul": 10.0,
                "mix_cycles": 0,
                "target_temp_c": 25.0,
                "duration_s": 4.0,
                "pipette_model": "p300_single_gen2",
                "new_tip": False,
                "sealed": False,
                "note": "reused_dirty_tip",
            },
            {
                "step_index": 1,
                "op": "dispense",
                "instrument": "liquid_handler",
                "source": "pipette",
                "dest": "A01",
                "volume_ul": 80.0,
                "mix_cycles": 0,
                "target_temp_c": 25.0,
                "duration_s": 4.0,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": False,
                "note": "",
            },
            {
                "step_index": 2,
                "op": "incubate",
                "instrument": "incubator",
                "source": "A01",
                "dest": "A01",
                "volume_ul": 0.0,
                "mix_cycles": 0,
                "target_temp_c": 42.0,
                "duration_s": 3600.0,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": False,
                "note": "",
            },
            {
                "step_index": 3,
                "op": "measure",
                "instrument": "plate_reader",
                "source": "A01",
                "dest": "A01",
                "volume_ul": 0.0,
                "mix_cycles": 0,
                "target_temp_c": 25.0,
                "duration_s": 12.0,
                "wavelength_nm": 450,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": True,
                "note": "",
            },
        ],
    }


def _clean_safe_protocol() -> dict:
    return {
        "protocol_id": "custom/clean_elisa",
        "title": "Clean ELISA Protocol",
        "plate_format": 96,
        "reagent_id": "aqueous_pbs",
        "labware_material": "pp_standard",
        "ambient_rh": 0.72,
        "initial_reservoirs_ul": {"res:1": 5000.0, "res:2": 5000.0},
        "steps": [
            {
                "step_index": 0,
                "op": "transfer",
                "instrument": "liquid_handler",
                "source": "res:1",
                "dest": "A01",
                "volume_ul": 100.0,
                "mix_cycles": 5,
                "target_temp_c": 25.0,
                "duration_s": 6.0,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": False,
                "note": "",
            },
            {
                "step_index": 1,
                "op": "incubate",
                "instrument": "incubator",
                "source": "A01",
                "dest": "A01",
                "volume_ul": 0.0,
                "mix_cycles": 0,
                "target_temp_c": 37.0,
                "duration_s": 600.0,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": True,
                "note": "",
            },
            {
                "step_index": 2,
                "op": "measure",
                "instrument": "plate_reader",
                "source": "A01",
                "dest": "A01",
                "volume_ul": 0.0,
                "mix_cycles": 0,
                "target_temp_c": 25.0,
                "duration_s": 10.0,
                "wavelength_nm": 450,
                "pipette_model": "p300_single_gen2",
                "new_tip": True,
                "sealed": True,
                "note": "",
            },
        ],
    }


def test_critic_rejects_unsafe_protocol_and_loop_repairs_to_approve(tmp_path: Path) -> None:
    ledger = RolloutLedger(tmp_path / "ledger")
    draft = _unsafe_high_evap_protocol()

    first_report = evaluate_protocol_critic(draft)
    assert not first_report.passed
    assert first_report.gate_decision == "revise"
    assert len(first_report.violations) >= 3
    assert len(first_report.bottlenecks) >= 1
    assert len(first_report.suggested_patches) >= 4
    # Formal backend must honestly report whether the live Lean binary produced the verdict;
    # the Python FuzzyLabIR mirror is never reported as a formal backend (F5).
    lean_live = find_fuzzy_lean_binary() is not None
    assert first_report.formal_verification["formal_backend"] == ("lean" if lean_live else "none")

    loop_res = run_critic_loop(draft, max_iters=5, ledger=ledger)
    if not lean_live:
        # Fail-closed: without the live Lean kernel nothing is approved for the wet lab.
        assert not loop_res.approved
        assert loop_res.final_decision != "approve_for_wetlab"
        return
    assert loop_res.approved
    assert loop_res.final_decision == "approve_for_wetlab"
    assert loop_res.iterations >= 2
    assert len(loop_res.logged_run_ids) == loop_res.iterations
    assert loop_res.final_protocol["steps"][0]["source"] == "res:1"
    assert loop_res.final_protocol["steps"][0]["pipette_model"] == "p20_single_gen2"
    assert loop_res.final_protocol["steps"][0]["new_tip"] is True
    assert loop_res.final_protocol["steps"][2]["sealed"] is True

    # Ledger recorded every iteration with parent chaining and non-empty diff
    recs = ledger.list_rollouts(limit=10)
    assert len(recs) == loop_res.iterations
    child_rec = ledger.get_rollout(loop_res.logged_run_ids[-1])
    assert child_rec is not None
    assert child_rec.parent_run_id == loop_res.logged_run_ids[-2]
    assert child_rec.diff_from_parent["has_parent"] is True
    assert len(child_rec.diff_from_parent["steps_modified"]) >= 2


def test_critic_jepa_uncertainty_gate_flags_ood_protocol() -> None:
    ood_proto = _clean_safe_protocol()
    ood_proto["domain_gap_scale"] = 2.4
    ood_proto["steps"][1]["duration_s"] = 120_000.0  # > 24 h OOD duration

    report = evaluate_protocol_critic(
        ood_proto,
        thresholds=CriticThresholds(max_step_uncertainty=0.055),
    )
    assert not report.passed
    assert report.gate_decision == "human_review_required"
    assert len(report.high_uncertainty_steps) >= 1
    assert report.world_model_gate["ood_flagged"] is True


def test_ledger_posttrain_export_and_wetlab_residual_calibrator(tmp_path: Path) -> None:
    ledger = RolloutLedger(tmp_path / "flywheel_ledger")
    bad = _unsafe_high_evap_protocol()
    good = _clean_safe_protocol()
    good["protocol_id"] = bad["protocol_id"]
    good["title"] = bad["title"]

    r1 = ledger.append_rollout(
        protocol_id=bad["protocol_id"],
        protocol_name=bad["title"],
        protocol_json=bad,
        sim_metrics={"assay_z_prime": 0.42, "total_evap_loss_pct": 14.5, "replicate_cv_pct": 6.2, "violation_count": 3},
        world_model_metrics={"mean_conformal_radius": 0.04},
        critic_verdict={"gate_decision": "revise", "violations": [{"message": "unsealed evap"}]},
        source="studio_ui",
    )
    r2 = ledger.append_rollout(
        protocol_id=good["protocol_id"],
        protocol_name=good["title"],
        protocol_json=good,
        sim_metrics={"assay_z_prime": 0.91, "total_evap_loss_pct": 0.8, "replicate_cv_pct": 1.3, "violation_count": 0},
        world_model_metrics={"mean_conformal_radius": 0.025},
        critic_verdict={"gate_decision": "approve_for_wetlab", "violations": []},
        parent_run_id=r1.run_id,
        source="studio_ui",
    )
    r3 = ledger.append_rollout(
        protocol_id=good["protocol_id"],
        protocol_name=good["title"],
        protocol_json=good,
        sim_metrics={"assay_z_prime": 0.85, "total_evap_loss_pct": 1.6, "replicate_cv_pct": 1.9, "violation_count": 0},
        world_model_metrics={"mean_conformal_radius": 0.028},
        critic_verdict={"gate_decision": "approve_for_wetlab", "violations": []},
        source="studio_ui",
    )

    # Backfill real wet-lab outcomes with a consistent empirical bias (real Z' ~ sim Z' - 0.08, real evap ~ sim evap + 0.5)
    ledger.backfill_real_outcome(r1.run_id, {"measured_z_prime": 0.34, "measured_evap_pct": 15.1, "passed_wetlab": False})
    ledger.backfill_real_outcome(r2.run_id, {"measured_z_prime": 0.83, "measured_evap_pct": 1.3, "passed_wetlab": True})
    ledger.backfill_real_outcome(r3.run_id, {"measured_z_prime": 0.77, "measured_evap_pct": 2.1, "passed_wetlab": True})

    # Verify append-only JSONL file exists and has rollout + backfill events
    jsonl_lines = ledger.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 6  # 3 rollouts + 3 real_outcome_backfill events

    all_recs = ledger.list_rollouts(limit=50)
    exported = export_posttrain_preferences(all_recs)
    pairs = [e for e in exported if e["record_type"] == "preference_pair"]
    trajs = [e for e in exported if e["record_type"] == "verified_trajectory"]
    assert len(pairs) == 1
    assert pairs[0]["chosen_run_id"] == r2.run_id
    assert pairs[0]["rejected_run_id"] == r1.run_id
    assert pairs[0]["sim_metrics_delta"]["delta_assay_z_prime"] > 0.4
    assert len(trajs) == 2

    jsonl_str = records_to_jsonl(exported)
    assert len(jsonl_str.strip().splitlines()) == len(exported)

    # Empirical wet-lab residual calibrator reduces MAE and yields calibrated bands
    cal = fit_wetlab_residual_calibrator(all_recs)
    assert cal.n_backfilled_runs == 3
    assert "assay_z_prime" in cal.metrics
    assert cal.metrics["assay_z_prime"].mae_after < cal.metrics["assay_z_prime"].mae_before
    pred = cal.calibrate_prediction({"assay_z_prime": 0.90, "total_evap_loss_pct": 1.0})
    assert 0.75 <= pred["assay_z_prime"]["calibrated_real_pred"] <= 0.86
    assert pred["assay_z_prime"]["conformal_lo"] <= pred["assay_z_prime"]["calibrated_real_pred"] <= pred["assay_z_prime"]["conformal_hi"]

    # Brain context surfaces failures, top verified runs, and wet-lab calibration
    ctx = build_brain_context(ledger, protocol_id=bad["protocol_id"])
    assert ctx["total_runs_inspected"] == 3
    assert "unsealed evap" in ctx["recent_failures_to_avoid"]
    assert len(ctx["top_verified_parameter_sets"]) == 2
    assert "Empirical wet-lab residuals" in ctx["summary_text"]


def test_studio_server_rest_api_end_to_end(tmp_path: Path) -> None:
    srv = create_studio_server(host="127.0.0.1", port=0, data_dir=tmp_path / "srv_ledger")
    port = srv.server_port
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Static Studio HTML & health check
        with urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "History &amp; Log" in html

        with urlopen(f"{base}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["rollout_count"] == 0

        # 2. POST /api/rollouts
        proto = _clean_safe_protocol()
        req = Request(
            f"{base}/api/rollouts",
            data=json.dumps(
                {
                    "protocol_id": proto["protocol_id"],
                    "protocol_name": proto["title"],
                    "protocol_json": proto,
                    "sim_metrics": {"assay_z_prime": 0.92, "total_evap_loss_pct": 0.6, "violation_count": 0},
                    "world_model_metrics": {"mean_conformal_radius": 0.024},
                    "critic_verdict": {"gate_decision": "approve_for_wetlab", "violations": []},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 201
            saved = json.loads(resp.read().decode("utf-8"))
            run_id = saved["run_id"]

        # 3. GET /api/rollouts/<run_id> & list
        with urlopen(f"{base}/api/rollouts/{run_id}") as resp:
            got = json.loads(resp.read().decode("utf-8"))
            assert got["run_id"] == run_id

        with urlopen(f"{base}/api/rollouts?protocol_id={proto['protocol_id']}") as resp:
            listed = json.loads(resp.read().decode("utf-8"))
            assert listed["count"] == 1

        # 4. PATCH /api/rollouts/<run_id>/real-outcome
        patch_req = Request(
            f"{base}/api/rollouts/{run_id}/real-outcome",
            data=json.dumps({"measured_z_prime": 0.87, "measured_evap_pct": 1.1, "passed_wetlab": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PATCH",
        )
        with urlopen(patch_req) as resp:
            patched = json.loads(resp.read().decode("utf-8"))
            assert patched["record"]["real_outcome"]["measured_z_prime"] == pytest.approx(0.87)
            assert patched["calibration"]["n_backfilled_runs"] == 1

        # 5. POST /api/critic/evaluate (run_loop=True on unsafe draft)
        critic_req = Request(
            f"{base}/api/critic/evaluate",
            data=json.dumps({"protocol": _unsafe_high_evap_protocol(), "run_loop": True, "log_to_ledger": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(critic_req) as resp:
            c_out = json.loads(resp.read().decode("utf-8"))
            assert c_out["approved"] is True
            assert c_out["final_decision"] == "approve_for_wetlab"
            assert len(c_out["logged_run_ids"]) >= 2

        # 6. GET /api/export/posttrain-jsonl & /api/brain/context
        with urlopen(f"{base}/api/export/posttrain-jsonl") as resp:
            jsonl_body = resp.read().decode("utf-8").strip()
            lines = [json.loads(ln) for ln in jsonl_body.splitlines()]
            assert any(item["record_type"] == "preference_pair" for item in lines)

        with urlopen(f"{base}/api/brain/context") as resp:
            ctx = json.loads(resp.read().decode("utf-8"))
            assert ctx["total_runs_inspected"] >= 3
            assert ctx["wetlab_calibration"]["n_backfilled_runs"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_compute_protocol_diff_detects_step_edits() -> None:
    p1 = _clean_safe_protocol()
    p2 = _clean_safe_protocol()
    p2["steps"][1]["target_temp_c"] = 40.0
    p2["steps"][1]["duration_s"] = 900.0
    diff = compute_protocol_diff(p1, p2)
    assert diff["has_parent"] is True
    assert len(diff["steps_modified"]) == 1
    assert diff["steps_modified"][0]["step_index"] == 1
    assert "target_temp_c" in diff["steps_modified"][0]["changes"]
    assert "duration_s" in diff["steps_modified"][0]["changes"]
