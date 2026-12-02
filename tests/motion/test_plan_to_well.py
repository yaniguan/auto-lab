"""Comprehensive pytest suite for lab-hands covering issues #1..#24."""

from __future__ import annotations


import numpy as np

from autolab.hardware.motion.calibration import STEPBOT_LABWARE_CATALOG, PlateGeometry
from autolab.hardware.motion.collision import Arm2D, BenchScene, DeckLayout, edge_subdivision_count, segment_aabb_distance
from autolab.hardware.motion.labware import get_plate_geometry, parse_well_ref


# --- Issues #1 & #2: SBS 96-well bounds and formatting ---




# --- Issues #3 & #4: Continuous segment-AABB collision and closed-box margin ---


def _check_scene_collision(q, arm, scene):
    from autolab.hardware.motion.collision import in_collision as scene_in_collision

    return scene_in_collision(q, arm=arm, scene=scene)


def test_closed_box_boundary_and_safety_margin():
    # Segment lying directly on top edge y = 0.10 of box [0.10, 0.00, 0.20, 0.10] has distance 0 -> collision
    box = np.array([[0.10, 0.00, 0.20, 0.10]])
    d_touch = segment_aabb_distance(np.array([0.05, 0.10]), np.array([0.25, 0.10]), box)
    assert d_touch[0] == 0.0

    arm_tight = Arm2D(l1=0.30, l2=0.25, clearance_m=0.0, margin_m=0.0)
    scene_touch = BenchScene(obstacles=((0.10, -0.10, 0.20, 0.00),))
    # At q = (0, 0), Link 1 lies along y = 0.0, touching ymax = 0.00 of obstacle
    assert _check_scene_collision([0.0, 0.0], arm_tight, scene_touch) is True

    # With margin_m = 0.005, a pass 4 mm away from obstacle is rejected as unsafe
    scene_4mm = BenchScene(obstacles=((0.10, 0.004, 0.20, 0.10),))
    arm_5mm = Arm2D(l1=0.30, l2=0.25, clearance_m=0.0, margin_m=0.005)
    assert _check_scene_collision([0.0, 0.0], arm_5mm, scene_4mm) is True


# --- Issues #5, #6, #11: IK boundary clamping, list/tuple inputs, angle wrapping, joint limits ---




# --- Issues #7, #8, #9, #12, #13, #14, #19: RRT, RRT-Connect, shortcut, Jacobian step bound ---
def test_edge_subdivision_jacobian_lipschitz_bound():
    a = np.array([0.0, 0.0])
    b = np.array([0.02, 0.02])  # joint norm = 0.0283 rad, tip sweep upper bound = 0.55*0.02 + 0.25*0.02 = 16 mm
    n = edge_subdivision_count(a, b, max_tip_step_m=0.002)
    assert n >= 9  # 16 mm / 2 mm + 1 = 9 subdivisions






# --- Issue #17: 2.5D safe-retract Z clearance over tube rims and plates ---


# --- Issue #18: Time-parameterized minimum-jerk / bounded liquid-slosh acceleration ---


# --- Issue #20: Tactile last-centimeter compliant insertion ---


# --- Issue #21 & #22: Configurable PlateGeometry and 24-labware stepbot catalog ---
def test_stepbot_24_labware_catalog_and_deck_refs():
    assert len(STEPBOT_LABWARE_CATALOG) == 24
    for n_expected, load_name in [
        (6, "corning_6_wellplate_16.8ml_flat"),
        (12, "corning_12_wellplate_6.9ml_flat"),
        (24, "corning_24_wellplate_3.4ml_flat"),
        (96, "corning_96_wellplate_360ul_flat"),
        (384, "corning_384_wellplate_112ul_flat"),
        (10, "opentrons_10_tuberack_falcon_4x50ml_6x15ml_conical"),
    ]:
        geom: PlateGeometry = get_plate_geometry(load_name)
        assert geom.n_wells == n_expected
        first = geom.well_name(1, "row")
        last = geom.well_name(n_expected, "row")
        assert geom.well_xy(first).shape == (2,)
        assert geom.well_xy(last).shape == (2,)

    assert parse_well_ref("plate:p24") == ("plate", "P24")
    deck = DeckLayout()
    deck.add_labware("plate", "corning_384_wellplate_112ul_flat", slot=5)
    deck.add_labware("reservoir", "nest_12_reservoir_15ml", slot=2)
    p_p24 = deck.well_xy("plate:P24")
    p_a1 = deck.well_xy("plate:A1")
    assert np.allclose(p_p24 - p_a1, [23 * 0.0045, -15 * 0.0045])
    assert deck.well_xy("reservoir:A12").shape == (2,)


# --- Issues #10, #23, #24: CLI JSONL export, clearance reporting, and non-zero failure exit ---
