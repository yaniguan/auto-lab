"""Unit and integration tests for the NVIDIA Isaac Sim / OpenUSD Microduck Virtual World."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from autolab.virtual_world import (
    MIN_OBSTACLE_CLEARANCE_M,
    REQUIRED_MICRODUCK_REVOLUTE_JOINTS,
    REQUIRED_SENSOR_FRAMES,
    SIMREADY_ASSET_CATALOG,
    CourierAssayIntent,
    MicroduckAutoLabSIL,
    SyntheticReplicatorWriter,
    WetLabArenaConfig,
    compile_scene_to_usda,
    compile_urdf_to_usda,
    compute_vial_bond_number_and_slosh_mode,
    default_microduck_urdf_path,
    export_scene_to_usda,
    export_urdf_to_usda,
    inspect_simready_usda,
    inspect_usda_stage_text,
    parse_urdf_xml,
    validate_imported_articulation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_microduck_urdf_kinematics_inertias_and_openusd_compilation(tmp_path: Path) -> None:
    urdf_path = default_microduck_urdf_path()
    assert urdf_path.is_file(), f"Missing Microduck URDF at {urdf_path}"

    model, out_usda = export_urdf_to_usda(tmp_path / "microduck_autolab.usda", urdf_path)
    assert out_usda.is_file()
    usda_text = out_usda.read_text(encoding="utf-8")

    # Exact 14-DoF bipedal + neck/head articulation & sealed 4-vial courier backpack
    assert model.root_link == "base_link"
    assert model.revolute_joint_names == REQUIRED_MICRODUCK_REVOLUTE_JOINTS
    assert len(model.actuated_joints) == 14
    assert "vial_backpack_link" in model.links
    for sensor_name in REQUIRED_SENSOR_FRAMES:
        assert sensor_name in model.links

    # Verify box, cylinder, and sphere collision primitives are all represented
    collision_shapes = {
        geom.shape
        for link in model.links.values()
        for geom in link.collisions
    }
    assert collision_shapes == {"box", "cylinder", "sphere"}

    # Inspect OpenUSD (#usda 1.0) physics & PhysX articulation schemas and degree joint limits
    info = inspect_usda_stage_text(usda_text)
    assert info["has_usda_1_0_header"] is True
    assert info["balanced_braces"] is True
    assert info["balanced_parens"] is True
    assert info["has_physics_scene"] is True
    assert info["has_articulation_root_api"] is True
    assert info["has_physx_articulation_api"] is True
    assert info["has_rigid_body_api"] is True
    assert info["has_mass_api"] is True
    assert info["has_collision_api"] is True
    assert info["has_drive_api"] is True
    assert len(info["revolute_joint_names"]) == 14

    for joint in model.actuated_joints:
        lo_deg = info["revolute_lower_limits_deg"][joint.name]
        hi_deg = info["revolute_upper_limits_deg"][joint.name]
        assert abs(lo_deg - math.degrees(joint.lower_rad)) < 1e-3
        assert abs(hi_deg - math.degrees(joint.upper_rad)) < 1e-3

    # Isaac Sim Test-Stand "Snap-to-Limits" & CoM validator
    report = validate_imported_articulation(model, usda_text)
    assert report.passed is True, f"Unexpected violations: {report.violations}"
    assert report.actuated_dof_count == 14
    assert 1.8 < report.total_mass_kg < 3.5
    assert report.com_inside_support_polygon is True
    assert report.com_support_margin_m > 0.02
    assert report.snap_to_limits_poses_checked == 42
    assert report.snap_to_limits_all_valid is True
    assert report.all_inertias_positive_definite is True
    assert report.min_nonadjacent_clearance_m > 0.02
    assert report.mounted_sensors_verified == REQUIRED_SENSOR_FRAMES


def test_validator_rejects_degenerate_limits_and_bad_inertia() -> None:
    raw_xml = default_microduck_urdf_path().read_text(encoding="utf-8")
    broken_xml = raw_xml.replace(
        'lower="-0.523599" upper="0.523599"',
        'lower="0.600000" upper="-0.600000"',
        1,
    ).replace(
        'ixx="0.002150"',
        'ixx="-0.002150"',
        1,
    )
    bad_model = parse_urdf_xml(broken_xml)
    bad_report = validate_imported_articulation(bad_model, compile_urdf_to_usda(bad_model))
    assert bad_report.passed is False
    assert bad_report.all_inertias_positive_definite is False
    assert bad_report.snap_to_limits_all_valid is False
    assert len(bad_report.violations) >= 2


def test_simready_wetlab_scene_catalog_and_openusd_stage(tmp_path: Path) -> None:
    expected_assets = {
        "lab_floor_antislip",
        "microduck_calibration_stand",
        "prep_bench_station_A",
        "corning_96_wellplate",
        "reagent_reservoir",
        "pipette_tiprack",
        "spectroscopy_bench_station_B",
        "raman_reader_dock",
        "centrifuge_unit",
        "gel_camera_hood",
        "simready_safety_cone",
        "simready_reagent_cart",
        "spill_hazard_zone",
    }
    assert expected_assets.issubset(set(SIMREADY_ASSET_CATALOG.keys()))

    cfg = WetLabArenaConfig(
        seed=101,
        floor_friction_mu=0.68,
        lighting_intensity_lux=840.0,
        num_safety_cones=2,
        num_reagent_carts=1,
        include_spill_hazard=True,
        microduck_usd_reference="./microduck_autolab.usda",
    )
    scene, out_usda = export_scene_to_usda(tmp_path / "wetlab_arena.usda", cfg)
    assert out_usda.is_file()
    usda_text = compile_scene_to_usda(scene)
    info = inspect_simready_usda(usda_text)

    assert info["has_usda_1_0_header"] is True
    assert info["balanced_braces"] is True
    assert info["balanced_parens"] is True
    assert info["has_physics_scene"] is True
    assert info["has_physics_material_api"] is True
    assert info["has_usd_preview_surface"] is True
    assert info["has_semantics_api"] is True
    assert expected_assets.issubset(set(info["asset_ids"]))
    assert "microduck_robot" in info["semantic_labels"]

    # Spill hazard zone has lower effective dynamic friction than nominal anti-slip floor
    hz = scene.hazard_zones[0]
    assert scene.friction_at_xy(hz.position_xyz_m[0], hz.position_xyz_m[1]) < 0.30
    assert abs(scene.friction_at_xy(scene.station_a_dock_xy_m[0], scene.station_a_dock_xy_m[1]) - 0.68) < 1e-6


def test_sil_closed_loop_safety_shield_sensors_and_counterfactual_slosh() -> None:
    sil = MicroduckAutoLabSIL()
    sealed_intent = CourierAssayIntent(
        vial_sealed=True,
        vial_payload_mass_g=10.5,
        vial_fill_fraction=0.65,
    )
    bo, omega_1, a_cap = compute_vial_bond_number_and_slosh_mode(sealed_intent)
    assert 5.0 < bo < 12.0
    assert omega_1 > 25.0
    assert 0.5 < a_cap <= 1.5

    # 1. Nominal sealed courier mission reaches Station_B safely avoiding obstacles
    ep = sil.run_episode(intent=sealed_intent, seed=42)
    assert ep.reached_target_dock is True
    assert ep.final_dock_distance_m <= sealed_intent.dock_tolerance_m
    assert ep.min_obstacle_clearance_m >= MIN_OBSTACLE_CLEARANCE_M
    assert ep.min_zmp_margin_m > 0.0
    assert ep.spill_occurred is False
    assert ep.tipped_over is False
    assert ep.safety_invariants_satisfied is True

    # Multimodal sensor check across episode frames
    f0 = ep.frames[0]
    assert f0.rgb.shape == (64, 64, 3) and f0.rgb.dtype == np.uint8
    assert f0.depth_m.shape == (64, 64) and f0.depth_m.dtype == np.float32
    assert f0.semantic_mask.shape == (64, 64) and f0.semantic_mask.dtype == np.int32
    assert f0.tof_ranges_m.shape == (9,)
    assert f0.imu_accel_mps2.shape == (3,)
    assert f0.imu_gyro_rps.shape == (3,)
    assert f0.joint_positions_rad.shape == (14,)
    assert 8.5 < float(np.linalg.norm(f0.imu_accel_mps2)) < 11.5

    # Across the trajectory, head RGB-D sees multiple distinct SimReady semantic classes & 6D poses
    observed_classes = set()
    total_poses = 0
    for frame in ep.frames:
        observed_classes.update(int(c) for c in np.unique(frame.semantic_mask))
        for p6 in frame.poses_6d:
            q = p6["quaternion_cam_wxyz"]
            assert abs(math.sqrt(sum(v * v for v in q)) - 1.0) < 1e-3
            total_poses += 1
    assert len(observed_classes) >= 4
    assert total_poses > 10

    # 2. Formal Safety Shield deterministically blocks unsealed liquid vial transport
    unsealed_intent = CourierAssayIntent(vial_sealed=False, vial_payload_mass_g=10.5)
    blocked_ep = sil.run_episode(intent=unsealed_intent, seed=42)
    assert blocked_ep.halted_by_safety_shield is True
    assert blocked_ep.halt_reason == "UNSEALED_VIAL_TRANSPORT_BLOCKED"
    assert len(blocked_ep.frames) == 1
    assert blocked_ep.spill_occurred is False

    # 3. Counterfactual: bypassing the safety shield on an unsealed vial causes slosh spill & instability
    unsafe_ep = sil.run_episode(
        intent=unsealed_intent,
        seed=42,
        bypass_safety_shield=True,
        forced_open_loop_speed_mps=0.55,
    )
    assert unsafe_ep.spill_occurred is True
    assert unsafe_ep.safety_invariants_satisfied is False


def test_replicator_synthetic_dataset_and_tutorial_cli(tmp_path: Path) -> None:
    ds_dir = tmp_path / "rep_out"
    writer = SyntheticReplicatorWriter(ds_dir)
    summary = writer.generate_dataset(num_episodes=6, base_seed=2026, frame_stride=4)

    assert summary.all_episodes_safe_and_docked is True
    assert summary.num_episodes == 6
    assert summary.total_frames >= 50
    assert summary.total_coco_annotations > 40
    assert summary.manifest_path.is_file()
    assert summary.coco_json_path.is_file()
    assert summary.poses_6d_jsonl_path.is_file()
    assert summary.lerobot_jsonl_path.is_file()
    assert len(summary.episode_npz_paths) == 6

    coco = json.loads(summary.coco_json_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == summary.total_frames
    assert len(coco["annotations"]) == summary.total_coco_annotations
    assert len(coco["categories"]) >= 12

    lerobot_rows = [
        json.loads(line)
        for line in summary.lerobot_jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(lerobot_rows) == summary.total_frames
    assert len(lerobot_rows[0]["observation.state"]) == 14 + 3 + 3 + 9 + 2
    assert len(lerobot_rows[0]["action"]) == 4

    with np.load(summary.episode_npz_paths[0]) as npz:
        assert npz["rgb"].ndim == 4 and npz["rgb"].shape[1:] == (64, 64, 3)
        assert npz["depth_m"].ndim == 3 and npz["depth_m"].shape[1:] == (64, 64)
        assert npz["semantic_mask"].ndim == 3
        assert npz["joint_positions_rad"].shape[1] == 14

    # Smoke-test the dual-mode tutorial CLI script in --headless-usd mode
    cli_out = tmp_path / "cli_demo"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "isaacsim_microduck_tutorial_sil.py"),
            "--headless-usd",
            "--episodes",
            "2",
            "--output-dir",
            str(cli_out),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "headless_openusd"
    assert payload["step1_robot_import"]["validation"]["passed"] is True
    assert payload["step3_sil_and_replicator"]["unsealed_vial_blocked_by_shield"] is True
    assert payload["step3_sil_and_replicator"]["all_episodes_safe_and_docked"] is True
