"""Round 07 unit & parity tests: batched SE(3)/collision/slosh planner & fiducial calibration guard."""

from __future__ import annotations

import math

import numpy as np
import pytest


from autolab.hardware.motion.kinematics_se3 import exp_so3



from autolab.hardware.motion.calibration import WELL_RADIUS_96_MM, WELL_RADIUS_384_MM, BentTipOpticalRunoutCompensator, PoseSE3, calibrate_deck_fiducials, kabsch_umeyama_se3




# ---------------------------------------------------------------------------
# 1. 100% Parity: Scalar vs Batched NumPy & PyTorch SE(3) FK, Clearance & Swept Collision
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 2. 100% Parity: Scalar vs Batched Multi-Well Accelerations & Nonlinear Bessel Slosh
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 3. Single-Pass Whole-Plate Batched Planning (`B = 96` and `B = 384`)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# 4. Kabsch / Umeyama SE(3) Calibration: det(R) == +1 & Mirrored Reflection Rejection
# ---------------------------------------------------------------------------


def test_kabsch_umeyama_se3_det_plus_one_and_reflection_rejection() -> None:
    # 1. Exact recovery of known 3D SE(3) rigid transform on both 3-point and 6-point fiducials
    src_6 = np.array(
        [
            [0.160, -0.100, 0.000],
            [0.425, -0.100, 0.000],
            [0.160, 0.1715, 0.000],
            [0.425, 0.1715, 0.000],
            [0.2925, 0.035, 0.014],
            [0.220, -0.020, 0.025],
        ],
        dtype=np.float64,
    )
    R_true = exp_so3([math.radians(1.2), math.radians(-0.8), math.radians(3.5)])
    t_true = np.array([0.0125, -0.0084, 0.0032], dtype=np.float64)
    dst_6 = (src_6 @ R_true.T) + t_true[None, :]

    for n_pts in (3, 6):
        reg = kabsch_umeyama_se3(src_6[:n_pts], dst_6[:n_pts])
        assert reg.det_rotation == pytest.approx(1.0, abs=1e-12)
        assert reg.reflection_detected is False
        assert np.allclose(reg.rotation, R_true, atol=1e-11)
        assert np.allclose(reg.translation_m, t_true, atol=1e-11)
        assert reg.max_error_mm < 1e-8

    # 2. Non-coplanar 3D mirrored fiducials (improper reflection M = diag(1, -1, 1), det = -1):
    #    Umeyama strictly enforces det(R) = +1 (never outputs an O(3)\SO(3) reflection!),
    #    flags reflection_detected = True, and calibrate_deck_fiducials shifts to SAFE_HOLD!
    M_reflect_3d = np.diag([1.0, -1.0, 1.0])
    dst_mirrored_3d = (src_6 @ M_reflect_3d.T) + t_true[None, :]
    reg_m3d = kabsch_umeyama_se3(src_6, dst_mirrored_3d)
    assert reg_m3d.det_rotation == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(reg_m3d.rotation @ reg_m3d.rotation.T, np.eye(3), atol=1e-12)
    assert reg_m3d.raw_procrustes_det == pytest.approx(-1.0, abs=1e-9)
    assert reg_m3d.reflection_detected is True

    guard_m3d = calibrate_deck_fiducials(src_6, dst_mirrored_3d, clearance_mm=WELL_RADIUS_96_MM)
    assert guard_m3d.status == "SAFE_HOLD"
    assert guard_m3d.is_safe_hold is True
    assert guard_m3d.decision.halt_reason == "MIRRORED_FIDUCIAL_REFLECTION_DETECTED"

    # 3. Coplanar z=0 deck fiducials under 2D camera mirror flip (x, y, 0) -> (x, -y, 0):
    #    Naive 3D SO(3) represents 2D reflection as Rx(pi) (flipping +z_deck upside down!),
    #    which our coplanar orientation check catches and halts into SAFE_HOLD!
    src_coplanar = src_6[:4].copy()
    dst_mirrored_2d = src_coplanar.copy()
    dst_mirrored_2d[:, 1] *= -1.0
    reg_m2d = kabsch_umeyama_se3(src_coplanar, dst_mirrored_2d)
    assert reg_m2d.det_rotation == pytest.approx(1.0, abs=1e-12)
    assert reg_m2d.reflection_detected is True

    guard_m2d = calibrate_deck_fiducials(src_coplanar, dst_mirrored_2d, clearance_mm=WELL_RADIUS_96_MM)
    assert guard_m2d.status == "SAFE_HOLD"
    assert guard_m2d.decision.halt_reason == "MIRRORED_FIDUCIAL_REFLECTION_DETECTED"

    # 4. Collinear fiducials & NaN telemetry fail closed into SAFE_HOLD
    collinear_pts = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float64)
    guard_col = calibrate_deck_fiducials(collinear_pts, collinear_pts)
    assert guard_col.status == "SAFE_HOLD"
    assert "FIDUCIALS_DEGENERATE_OR_INVALID" in (guard_col.decision.halt_reason or "")


# ---------------------------------------------------------------------------
# 5. 384-Well Sub-Millimeter Miscalibration LOO Conformal Gate & Bent-Tip Runout Guard
# ---------------------------------------------------------------------------




def test_bent_tip_two_angle_optical_runout_compensator_and_384_well_guard() -> None:
    # True physical bent-tip apex eccentricity in tool frame: (e_x, e_y) = (0.64, -0.48) mm -> 0.80 mm radial runout
    true_ex_mm, true_ey_mm = 0.64, -0.48
    spindle_bias_mm = np.array([1.25, -0.75], dtype=np.float64)
    yaws = [0.0, 0.5 * math.pi]

    meas_xy = []
    for psi in yaws:
        c, s = math.cos(psi), math.sin(psi)
        meas_xy.append(spindle_bias_mm + np.array([c * true_ex_mm - s * true_ey_mm, s * true_ex_mm + c * true_ey_mm]))

    comp_wrist = BentTipOpticalRunoutCompensator.from_wrist_rotations(
        yaws, meas_xy, tip_length_mm=58.0, sensor_sigma_mm=0.015
    )
    assert comp_wrist.estimate.eccentricity_tool_mm[0] == pytest.approx(true_ex_mm, abs=1e-11)
    assert comp_wrist.estimate.eccentricity_tool_mm[1] == pytest.approx(true_ey_mm, abs=1e-11)
    assert comp_wrist.estimate.radial_runout_mm == pytest.approx(0.80, abs=1e-11)

    # Orthogonal side silhouette optical beams at beta = (0, pi/2) recover identical (e_x, e_y)
    # beta = 0 observes u_0 = (0, 1) -> e_y; beta = pi/2 observes u_1 = (-1, 0) -> -e_x
    comp_side = BentTipOpticalRunoutCompensator.from_two_angle_side_views(
        [0.0, 0.5 * math.pi],
        [true_ey_mm, -true_ex_mm],
        tip_length_mm=58.0,
        sensor_sigma_mm=0.015,
    )
    assert comp_side.estimate.eccentricity_tool_mm[0] == pytest.approx(true_ex_mm, abs=1e-11)
    assert comp_side.estimate.eccentricity_tool_mm[1] == pytest.approx(true_ey_mm, abs=1e-11)

    # Verify feedforward SE(3) compensation places bent-tip apex strictly on desired well center at any yaw!
    for test_yaw in (-0.7, 0.0, 1.1):
        desired = PoseSE3(xyz=(0.245, 0.012, 0.018), rpy=(0.0, 0.0, test_yaw))
        cmd_pose = comp_wrist.compensate_pose_se3(desired)
        physical_apex = np.asarray(cmd_pose.xyz) + comp_wrist.tip_deflection_world_m(cmd_pose.rotation_matrix())
        assert np.allclose(physical_apex, desired.xyz, atol=1e-12)

    # On a 384-well plate (1.80 mm radius, r_tip = 0.55 mm) with 0.55 mm conformal deck residual
    # (leaving 0.70 mm margin): uncompensated 0.80 mm bent tip triggers SAFE_HOLD, whereas
    # two-angle optical compensation restores +0.56 mm safe margin -> CALIBRATED_READY!
    src_3 = np.array([[0.20, 0.05, 0.0], [0.30, 0.05, 0.0], [0.20, -0.02, 0.0]], dtype=np.float64)
    dst_mod = src_3.copy()
    dst_mod[2, 0] += 0.00046  # ~0.53 mm conformal 3-point LOO residual

    guard_uncomp = calibrate_deck_fiducials(
        src_3,
        dst_mod,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_wrist,
        apply_tip_compensation=False,
        plunge_depth_mm=8.0,
    )
    assert guard_uncomp.status == "SAFE_HOLD"
    assert guard_uncomp.decision.effective_margin_mm <= 0.0

    guard_comp = calibrate_deck_fiducials(
        src_3,
        dst_mod,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_wrist,
        apply_tip_compensation=True,
        plunge_depth_mm=8.0,
    )
    assert guard_comp.status == "CALIBRATED_READY"
    assert guard_comp.decision.effective_margin_mm > 0.35

    # Severely kinked tip (2.0 mm > max_compensatable_runout_mm = 1.6 mm) always triggers SAFE_HOLD
    comp_kinked = BentTipOpticalRunoutCompensator.from_two_angle_side_views(
        [0.0, 0.5 * math.pi], [1.60, -1.20], tip_length_mm=58.0
    )
    guard_kinked = calibrate_deck_fiducials(
        src_3,
        src_3,
        clearance_mm=WELL_RADIUS_384_MM,
        r_tip_mm=0.55,
        tip_compensator=comp_kinked,
        apply_tip_compensation=True,
    )
    assert guard_kinked.status == "SAFE_HOLD"
    assert "BENT_TIP_RUNOUT_EXCEEDS_LIMIT" in (guard_kinked.decision.halt_reason or "")



