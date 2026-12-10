"""Unit, boundary, and runtime Lean 4 `--batch-tsv` parity tests for `blame.py`."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest

from autolab.decision.attrib.blame import (
    MAX_DISPENSE_ERROR_PERMILLE,
    MAX_PRECURSOR_OVERLAP_PERMILLE,
    MAX_SPECTRAL_RESIDUAL_PERMILLE,
    MAX_STEPPING_STONE_VOLUME_UL,
    MAX_STICK_NNLS_RESIDUAL_PERMILLE,
    MIN_POS_CONTROL_RECOVERY_PERMILLE,
    MIN_POS_CONTROL_ZSCORE_TENTHS,
    MIN_RESOLVABLE_SNR_TENTHS,
    MIN_Z_PRIME_TENTHS,
    AssayTelemetry,
    AttributedSteppingStone,
    AttributionOutcome,
    DiagnosticAction,
    OrthogonalAssayReadout,
    OrthogonalModality,
    SpectralFitMethod,
    admit_to_scientific_memory,
    attribute_assay_outcome,
    characterization_identifiable,
    check_attributed_frontier_update,
    diagnose_assay,
    effective_attribution,
    execution_clean,
    max_residual_for_fit_method,
    orthogonal_readout_clean,
    resolve_with_orthogonal_assay,
    route_diagnostic_action,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CJK_PATTERN = re.compile(
    r"[\u2e80-\u2eff\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
)
CHECKED_SUFFIXES = {
    ".py",
    ".lean",
    ".md",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".tex",
    ".bib",
    ".sty",
}


def _clean_telemetry(**overrides: int | bool | str | SpectralFitMethod) -> AssayTelemetry:
    base: dict[str, int | bool | str | SpectralFitMethod] = {
        "dispense_error_permille": 12,
        "aspiration_clean": True,
        "incubation_window_clean": True,
        "seal_intact": True,
        "positive_control_passed": True,
        "blank_uncontaminated": True,
        "detector_calibrated": True,
        "precursor_overlap_permille": 20,
        "spectral_residual_permille": 35,
        "snr_tenths": 65,
        "target_signal_present": False,
        "positive_control_recovery_permille": 1000,
        "plate_z_prime_tenths": 70,
        "positive_control_zscore_tenths": 50,
        "fit_method": SpectralFitMethod.RIETVELD,
    }
    base.update(overrides)
    return AssayTelemetry(**base)  # type: ignore[arg-type]




def test_lean_guard_examples_exact_parity() -> None:
    clean_neg = _clean_telemetry()
    clean_pos = _clean_telemetry(
        dispense_error_permille=15,
        precursor_overlap_permille=45,
        spectral_residual_permille=42,
        snr_tenths=110,
        target_signal_present=True,
    )
    cavitation = _clean_telemetry(
        dispense_error_permille=180,
        aspiration_clean=False,
        precursor_overlap_permille=10,
        spectral_residual_permille=25,
        snr_tenths=50,
        target_signal_present=False,
    )
    alab_ghost = _clean_telemetry(
        dispense_error_permille=18,
        precursor_overlap_permille=780,
        spectral_residual_permille=60,
        snr_tenths=85,
        target_signal_present=True,
    )

    assert attribute_assay_outcome(clean_neg) is AttributionOutcome.CERTIFIED_NEGATIVE
    assert attribute_assay_outcome(clean_pos) is AttributionOutcome.CERTIFIED_POSITIVE
    assert attribute_assay_outcome(cavitation) is AttributionOutcome.EXECUTION_ARTIFACT
    assert (
        route_diagnostic_action(attribute_assay_outcome(cavitation))
        is DiagnosticAction.RETRY_ROBOT
    )
    assert admit_to_scientific_memory(attribute_assay_outcome(cavitation)) is False

    assert attribute_assay_outcome(alab_ghost) is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION
    assert (
        route_diagnostic_action(attribute_assay_outcome(alab_ghost))
        is DiagnosticAction.RUN_ORTHOGONAL_ASSAY
    )
    assert admit_to_scientific_memory(attribute_assay_outcome(alab_ghost)) is False


def test_exhaustive_four_way_partition_across_full_11_clause_grid() -> None:
    # Full 2^11 = 2,048 combinations covering ALL execution & characterization clauses
    count = 0
    for (
        disp,
        asp,
        inc,
        seal,
        pos_ctrl,
        blank_ok,
        det,
        prec,
        rwp,
        snr,
        sig,
    ) in itertools.product(
        (MAX_DISPENSE_ERROR_PERMILLE, MAX_DISPENSE_ERROR_PERMILLE + 1),
        (True, False),
        (True, False),
        (True, False),
        (True, False),
        (True, False),
        (True, False),
        (MAX_PRECURSOR_OVERLAP_PERMILLE, MAX_PRECURSOR_OVERLAP_PERMILLE + 1),
        (MAX_SPECTRAL_RESIDUAL_PERMILLE, MAX_SPECTRAL_RESIDUAL_PERMILLE + 1),
        (MIN_RESOLVABLE_SNR_TENTHS - 1, MIN_RESOLVABLE_SNR_TENTHS),
        (True, False),
    ):
        count += 1
        t = _clean_telemetry(
            dispense_error_permille=disp,
            aspiration_clean=asp,
            incubation_window_clean=inc,
            seal_intact=seal,
            positive_control_passed=pos_ctrl,
            blank_uncontaminated=blank_ok,
            detector_calibrated=det,
            precursor_overlap_permille=prec,
            spectral_residual_permille=rwp,
            snr_tenths=snr,
            target_signal_present=sig,
        )
        out = attribute_assay_outcome(t)
        exec_ok = execution_clean(t)
        ident_ok = characterization_identifiable(t)

        c1 = out is AttributionOutcome.EXECUTION_ARTIFACT and not exec_ok
        c2 = out is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION and exec_ok and not ident_ok
        c3 = out is AttributionOutcome.CERTIFIED_NEGATIVE and exec_ok and ident_ok and not sig
        c4 = out is AttributionOutcome.CERTIFIED_POSITIVE and exec_ok and ident_ok and sig
        assert sum([c1, c2, c3, c4]) == 1
        assert admit_to_scientific_memory(out) == (exec_ok and ident_ok)
    assert count == 2048


# --- Issue #4 & #5: Dual-fault diagnostics, quantitative control drift, and fault scope ---


def test_issue4_compound_execution_and_characterization_fault_recalibration_ordering() -> None:
    tel = AssayTelemetry(
        dispense_error_permille=65,
        aspiration_clean=True,
        incubation_window_clean=True,
        seal_intact=True,
        positive_control_passed=True,
        blank_uncontaminated=True,
        detector_calibrated=False,
        precursor_overlap_permille=720,
        spectral_residual_permille=45,
        snr_tenths=80,
        target_signal_present=True,
    )
    rep = diagnose_assay(tel)
    assert rep.outcome is AttributionOutcome.EXECUTION_ARTIFACT
    assert rep.action is DiagnosticAction.RETRY_ROBOT
    assert rep.admit_to_memory is False
    assert rep.dual_fault_detected is True
    assert rep.compound_fault is True
    assert rep.fault_scope == "WELL_MECHANICAL"
    assert "DISPENSE_ERROR_EXCEEDED" in rep.violated_execution_clauses
    assert "DETECTOR_UNCALIBRATED_OR_SATURATED" in rep.violated_characterization_clauses
    assert "PRECURSOR_GHOST_PEAK_OVERLAP" in rep.violated_characterization_clauses
    assert "RECALIBRATE_AND_RETRY" in rep.diagnostic_notes
    assert rep.remediation_steps.index("RECALIBRATE_DETECTOR") < rep.remediation_steps.index(
        "RETRY_ROBOT"
    )
    assert "PRE_STAGE_ORTHOGONAL_ASSAY" in rep.remediation_steps


def test_issue5_quantitative_control_drift_and_plate_reagent_contamination_scope() -> None:
    # Sub-threshold positive-control recovery (< 800), low Z' (< 50), low z-score (< 20)
    rec_drift = _clean_telemetry(
        positive_control_recovery_permille=MIN_POS_CONTROL_RECOVERY_PERMILLE - 1,
        target_signal_present=False,
    )
    zprime_drift = _clean_telemetry(
        plate_z_prime_tenths=MIN_Z_PRIME_TENTHS - 1,
        target_signal_present=True,
    )
    zscore_drift = _clean_telemetry(
        positive_control_zscore_tenths=MIN_POS_CONTROL_ZSCORE_TENTHS - 1,
        target_signal_present=False,
    )
    for t_drift, expected_clause in (
        (rec_drift, "POSITIVE_CONTROL_RECOVERY_DRIFT"),
        (zprime_drift, "LOW_PLATE_Z_PRIME_FACTOR"),
        (zscore_drift, "POSITIVE_CONTROL_ZSCORE_DRIFT"),
    ):
        rep = diagnose_assay(t_drift)
        assert rep.outcome is AttributionOutcome.EXECUTION_ARTIFACT
        assert rep.admit_to_memory is False
        assert expected_clause in rep.violated_execution_clauses
        assert rep.fault_scope == "PLATE_REAGENT_CONTAMINATION"
        assert rep.remediation_steps[0] == "REFRESH_PLATE_CONTROLS_AND_BLANKS"

    # Boolean positive-control / blank failure also sets PLATE_REAGENT_CONTAMINATION
    batch_ctrl_fail = diagnose_assay(
        AssayTelemetry(10, True, True, True, False, False, True, 20, 30, 80, False)
    )
    assert batch_ctrl_fail.fault_scope == "PLATE_REAGENT_CONTAMINATION"
    assert "REFRESH_PLATE_CONTROLS_AND_BLANKS" in batch_ctrl_fail.remediation_steps


# --- Issue #8: Runtime differential parity against compiled `lab-attrib-lean --batch-tsv` ---




@pytest.mark.parametrize(
    ("field", "bad_val", "expected_code"),
    [
        ("dispense_error_permille", 51, "DISPENSE_ERROR_EXCEEDED"),
        ("aspiration_clean", False, "ASPIRATION_CAVITATION_OR_CLOG"),
        ("incubation_window_clean", False, "INCUBATION_WINDOW_VIOLATION"),
        ("seal_intact", False, "SEAL_INTEGRITY_BREACH"),
        ("positive_control_passed", False, "POSITIVE_CONTROL_FAILED"),
        ("blank_uncontaminated", False, "BLANK_CONTAMINATED"),
    ],
)
def test_each_hardware_fault_blocks_memory_and_routes_to_retry(
    field: str,
    bad_val: int | bool,
    expected_code: str,
) -> None:
    t = _clean_telemetry(target_signal_present=False, **{field: bad_val})
    report = diagnose_assay(t)
    assert report.outcome is AttributionOutcome.EXECUTION_ARTIFACT
    assert report.action is DiagnosticAction.RETRY_ROBOT
    assert report.admit_to_memory is False
    assert expected_code in report.violated_execution_clauses


@pytest.mark.parametrize(
    ("field", "bad_val", "expected_code"),
    [
        ("detector_calibrated", False, "DETECTOR_UNCALIBRATED_OR_SATURATED"),
        ("precursor_overlap_permille", 151, "PRECURSOR_GHOST_PEAK_OVERLAP"),
        ("spectral_residual_permille", 101, "HIGH_SPECTRAL_RWP_RESIDUAL"),
        ("snr_tenths", 29, "LOW_ASSAY_SNR"),
    ],
)
def test_each_characterization_fault_blocks_certification_and_routes_orthogonal(
    field: str,
    bad_val: int | bool,
    expected_code: str,
) -> None:
    t = _clean_telemetry(target_signal_present=True, **{field: bad_val})
    report = diagnose_assay(t)
    assert report.outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION
    assert report.action is DiagnosticAction.RUN_ORTHOGONAL_ASSAY
    assert report.admit_to_memory is False
    assert expected_code in report.violated_characterization_clauses


def test_orthogonal_confirm_and_refute_promote_clean_runs() -> None:
    ghost = _clean_telemetry(precursor_overlap_permille=680, target_signal_present=True)
    raman_refute = OrthogonalAssayReadout(
        modality=OrthogonalModality.RAMAN,
        instrument_calibrated=True,
        orthogonal_snr_tenths=75,
        selectivity_clean=True,
        target_confirmed=False,
    )
    lcms_confirm = OrthogonalAssayReadout(
        modality=OrthogonalModality.LC_MS,
        instrument_calibrated=True,
        orthogonal_snr_tenths=92,
        selectivity_clean=True,
        target_confirmed=True,
    )
    rep_neg = diagnose_assay(ghost, raman_refute)
    assert rep_neg.outcome is AttributionOutcome.CERTIFIED_NEGATIVE
    assert rep_neg.admit_to_memory is True
    assert rep_neg.resolved_via_orthogonal is True
    assert rep_neg.lean_theorem_tag == "LabAttribLean.orthogonal_refute_promotes_certified_negative"

    rep_pos = diagnose_assay(ghost, lcms_confirm)
    assert rep_pos.outcome is AttributionOutcome.CERTIFIED_POSITIVE
    assert rep_pos.admit_to_memory is True
    assert rep_pos.resolved_via_orthogonal is True
    assert rep_pos.lean_theorem_tag == "LabAttribLean.orthogonal_confirm_promotes_certified_positive"


def test_orthogonal_cannot_launder_corrupted_execution() -> None:
    corrupted = _clean_telemetry(aspiration_clean=False, precursor_overlap_permille=600)
    lcms_confirm = OrthogonalAssayReadout(
        modality=OrthogonalModality.LC_MS,
        instrument_calibrated=True,
        orthogonal_snr_tenths=95,
        selectivity_clean=True,
        target_confirmed=True,
    )
    assert (
        resolve_with_orthogonal_assay(corrupted, lcms_confirm)
        is AttributionOutcome.EXECUTION_ARTIFACT
    )
    assert effective_attribution(corrupted, lcms_confirm) is AttributionOutcome.EXECUTION_ARTIFACT


def test_unconfirmed_orthogonal_readout_remains_ambiguous() -> None:
    ghost = _clean_telemetry(precursor_overlap_permille=500, target_signal_present=True)
    noisy_orth = OrthogonalAssayReadout(
        modality=OrthogonalModality.NMR_1H,
        instrument_calibrated=True,
        orthogonal_snr_tenths=20,
        selectivity_clean=True,
        target_confirmed=True,
    )
    assert orthogonal_readout_clean(noisy_orth) is False
    assert (
        resolve_with_orthogonal_assay(ghost, noisy_orth)
        is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION
    )


def test_attributed_stepping_stone_gate_enforces_shell_volume_and_certification() -> None:
    clean_neg = _clean_telemetry()
    valid_probe = AttributedSteppingStone(
        tau_permille=300,
        eta_permille=250,
        dist_permille=360,
        proposed_new_tau_permille=360,
        volume_ul=8,
        uses_only_stock_reagents=True,
        within_hazard_envelope=True,
        telemetry=clean_neg,
    )
    assert check_attributed_frontier_update(valid_probe) is True

    deep_ood = AttributedSteppingStone(
        tau_permille=300,
        eta_permille=250,
        dist_permille=380,
        proposed_new_tau_permille=380,
        volume_ul=8,
        uses_only_stock_reagents=True,
        within_hazard_envelope=True,
        telemetry=clean_neg,
    )
    assert check_attributed_frontier_update(deep_ood) is False

    over_vol = AttributedSteppingStone(
        tau_permille=300,
        eta_permille=250,
        dist_permille=360,
        proposed_new_tau_permille=360,
        volume_ul=MAX_STEPPING_STONE_VOLUME_UL + 1,
        uses_only_stock_reagents=True,
        within_hazard_envelope=True,
        telemetry=clean_neg,
    )
    assert check_attributed_frontier_update(over_vol) is False

    corrupted_probe = AttributedSteppingStone(
        tau_permille=300,
        eta_permille=250,
        dist_permille=360,
        proposed_new_tau_permille=360,
        volume_ul=8,
        uses_only_stock_reagents=True,
        within_hazard_envelope=True,
        telemetry=_clean_telemetry(seal_intact=False),
    )
    assert check_attributed_frontier_update(corrupted_probe) is False

    amb_probe = AttributedSteppingStone(
        tau_permille=300,
        eta_permille=250,
        dist_permille=360,
        proposed_new_tau_permille=360,
        volume_ul=8,
        uses_only_stock_reagents=True,
        within_hazard_envelope=True,
        telemetry=_clean_telemetry(precursor_overlap_permille=450),
    )
    assert check_attributed_frontier_update(amb_probe) is False


def test_telemetry_and_orthogonal_validation_rejects_bad_types() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        _clean_telemetry(dispense_error_permille=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        _clean_telemetry(snr_tenths=True)
    with pytest.raises(ValueError, match="must be a bool"):
        _clean_telemetry(seal_intact=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        OrthogonalAssayReadout(
            modality=OrthogonalModality.RAMAN,
            instrument_calibrated=True,
            orthogonal_snr_tenths=-5,
            selectivity_clean=True,
            target_confirmed=False,
        )
    with pytest.raises(ValueError, match="must be a bool"):
        AssayTelemetry.from_dict(
            {**_clean_telemetry().to_dict(), "aspiration_clean": "false"}
        )
    with pytest.raises(ValueError, match="must be an integer"):
        AssayTelemetry.from_dict(
            {**_clean_telemetry().to_dict(), "dispense_error_permille": True}
        )
    with pytest.raises(ValueError, match="must be a bool"):
        OrthogonalAssayReadout.from_dict(
            {
                "modality": "Raman",
                "instrument_calibrated": "false",
                "orthogonal_snr_tenths": 80,
                "selectivity_clean": True,
                "target_confirmed": True,
            }
        )






def test_fit_method_rwp_threshold_distinguishes_rietveld_and_stick_nnls() -> None:
    assert max_residual_for_fit_method("rietveld") == MAX_SPECTRAL_RESIDUAL_PERMILLE == 100
    assert max_residual_for_fit_method("stick_nnls") == MAX_STICK_NNLS_RESIDUAL_PERMILLE == 200

    # Real A-Lab spinel stick-NNLS hit range (e.g. Rwp = 140 permille, overlap = 41 permille):
    # quarantined under Rietveld limit (100), certified under stick_nnls limit (200)
    t_rietveld = _clean_telemetry(
        precursor_overlap_permille=41,
        spectral_residual_permille=140,
        snr_tenths=90,
        target_signal_present=True,
        fit_method="rietveld",
    )
    t_stick = _clean_telemetry(
        precursor_overlap_permille=41,
        spectral_residual_permille=140,
        snr_tenths=90,
        target_signal_present=True,
        fit_method="stick_nnls",
    )
    assert diagnose_assay(t_rietveld).outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION
    assert diagnose_assay(t_stick).outcome is AttributionOutcome.CERTIFIED_POSITIVE

    # Stick-NNLS above 200 permille still quarantines
    t_stick_high = _clean_telemetry(
        precursor_overlap_permille=41,
        spectral_residual_permille=201,
        snr_tenths=90,
        target_signal_present=True,
        fit_method="stick_nnls",
    )
    assert diagnose_assay(t_stick_high).outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION


def test_entire_repository_contains_strictly_zero_cjk_characters() -> None:
    skip_dirs = {".git", ".lake", "__pycache__", ".pytest_cache", ".ruff_cache", "data"}
    offending: list[str] = []
    checked_count = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.suffix.lower() not in CHECKED_SUFFIXES:
            continue
        checked_count += 1
        text = path.read_text(encoding="utf-8")
        match = CJK_PATTERN.search(text)
        if match is not None:
            rel = path.relative_to(REPO_ROOT)
            offending.append(f"{rel} (char {match.group(0)!r} at offset {match.start()})")
    assert checked_count >= 10
    assert offending == [], f"CJK characters found in repository files: {offending}"
