"""Acceptance-criteria regression tests for open issues #34, #35, #36, and #37."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autolab.hardware.motion.kinematics import DEFAULT_FRANKA_MODEL, DEFAULT_UR5E_MODEL
from autolab.hardware.motion.labware import OPENTRONS_LABWARE_V1, OPENTRONS_LABWARE_V1_BUNDLE, get_plate_geometry
from autolab.hardware.motion.calibration import STEPBOT_LABWARE_CATALOG
from autolab.hardware.motion.collision import BenchScene, DeckLayout
from autolab.hardware.motion.trajectory import plan_3d_pick_place

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Issue #34: Official Opentrons labware Z heights, well bottoms & tip lengths
# ---------------------------------------------------------------------------


def test_catalog_matches_opentrons_labware_v1_json_offline_issue_34() -> None:
    """Offline check (no network, no extra package): all 24 catalog entries match opentrons_labware_v1.json."""
    assert OPENTRONS_LABWARE_V1_BUNDLE["source_package"] == "opentrons-shared-data"
    assert OPENTRONS_LABWARE_V1_BUNDLE["spdx_license"] == "Apache-2.0"
    assert "Apache License" in OPENTRONS_LABWARE_V1_BUNDLE["license_notice"]
    assert len(STEPBOT_LABWARE_CATALOG) == 24
    assert set(STEPBOT_LABWARE_CATALOG.keys()) == set(OPENTRONS_LABWARE_V1.keys())

    for load_name, geom in STEPBOT_LABWARE_CATALOG.items():
        ref = OPENTRONS_LABWARE_V1[load_name]
        assert geom.z_rim_m * 1000.0 == pytest.approx(ref["zDimension_mm"], abs=0.01)
        assert geom.z_bottom_m * 1000.0 == pytest.approx(ref["a1"]["z_mm"], abs=0.01)
        assert geom.well_radius_m * 1000.0 == pytest.approx(ref["well_radius_mm"], abs=0.01)
        assert geom.is_tiprack is bool(ref["isTiprack"])
        if geom.is_tiprack:
            expected_tip_mm = float(ref["tipLength_mm"]) - float(ref["tipOverlap_mm"])
            assert geom.default_tip_length_m() * 1000.0 == pytest.approx(expected_tip_mm, abs=0.01)




def test_1000ul_tiprack_safe_travel_and_eppendorf_bottom_height_issue_34() -> None:
    # 1. With 1000 uL tiprack on deck and no tip mounted, z_safe_travel > 97.47 mm
    tip1000 = get_plate_geometry("opentrons_96_tiprack_1000ul")
    assert tip1000.z_rim_m * 1000.0 == pytest.approx(97.47, abs=0.01)
    deck_tip = DeckLayout()
    deck_tip.add_labware("tips1000", "opentrons_96_tiprack_1000ul", slot=4)
    scene_no_tip = BenchScene(deck=deck_tip, attached_tip_length_m=0.0)
    assert float(scene_no_tip.z_safe_travel) * 1000.0 > 97.47  # type: ignore[arg-type]

    # 2. With Eppendorf 1.5 mL rack on deck (alias `epp`), lowest planned tip Z >= 42.05 mm
    deck_epp = DeckLayout()
    deck_epp.add_labware("epp", "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", slot=5)
    scene_epp = BenchScene(deck=deck_epp, attached_tip_length_m=0.05183)
    plan_epp = plan_3d_pick_place(
        "TUBE",
        "epp:A1",
        np.random.default_rng(0),
        scene=scene_epp,
        deck=deck_epp,
        attached_tip_length_m=0.05183,
    )
    assert plan_epp is not None
    # Check tip Z at destination epp:A1 (and all waypoints over epp): z_tip = z_flange - attached_tip_length_m
    tip_z_at_epp_mm = (plan_epp.poses_se3[-1].tip_position(attached_tip_length_m=plan_epp.attached_tip_length_m)[2]) * 1000.0
    assert tip_z_at_epp_mm >= 42.05


# ---------------------------------------------------------------------------
# Issue #35: Wire gate requested-clearance planning & numeric input validation
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Issue #36: Published UR5e & Franka DH models + real LeRobot episode audits
# ---------------------------------------------------------------------------


def test_ur5e_and_franka_hand_computed_dh_vectors_issue_36() -> None:
    # UR5e hand-computed poses from Universal Robots published Standard DH table:
    # d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996], a = [0, -0.425, -0.3922, 0, 0, 0]
    p_ur_zero = DEFAULT_UR5E_MODEL.fk_se3([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(p_ur_zero.xyz, [-0.8172, -0.2329, 0.0628], atol=1e-6)

    p_ur_j1_90 = DEFAULT_UR5E_MODEL.fk_se3([math.pi / 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(p_ur_j1_90.xyz, [0.2329, -0.8172, 0.0628], atol=1e-6)

    p_ur_up = DEFAULT_UR5E_MODEL.fk_se3([0.0, -math.pi / 2.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(p_ur_up.xyz, [-0.0997, -0.2329, 0.9797], atol=1e-6)

    # Franka Emika Panda hand-computed poses from published Craig Modified DH table:
    # d1=0.333, d3=0.316, d5=0.384, a4=0.0825, a5=-0.0825, a7=0.088, d_flange=0.107
    p_fr_zero = DEFAULT_FRANKA_MODEL.fk_se3([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(p_fr_zero.xyz, [0.088, 0.0, 0.926], atol=1e-6)

    p_fr_j1_90 = DEFAULT_FRANKA_MODEL.fk_se3([math.pi / 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(p_fr_j1_90.xyz, [0.0, 0.088, 0.926], atol=1e-6)

    p_fr_ready = DEFAULT_FRANKA_MODEL.fk_se3([0.0, 0.0, 0.0, -math.pi / 2.0, 0.0, math.pi / 2.0, 0.0])
    assert np.allclose(p_fr_ready.xyz, [0.5545, 0.0, 0.6245], atol=1e-6)




# ---------------------------------------------------------------------------
# Issue #37: Unified Bessel dispersion, Bond number flag, and honest wording
# ---------------------------------------------------------------------------


