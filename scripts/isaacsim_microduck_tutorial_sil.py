#!/usr/bin/env python3
"""Dual-Mode NVIDIA Isaac Sim 4.5/5.0 & Headless OpenUSD Virtual World Tutorial Runner.

Usage:
  1. Standard Python (zero GPU / Isaac Sim install required — compiles OpenUSD `.usda`,
     runs Isaac Test-Stand validation, composes SimReady Wet-Lab Arena, executes closed-loop
     Microduck SIL + Formal Safety Shield, and exports Replicator/COCO/LeRobot datasets):
       python scripts/isaacsim_microduck_tutorial_sil.py --headless-usd --episodes 3

  2. Inside NVIDIA Isaac Sim 4.5 / 5.0 Python (`./python.sh`):
       ./python.sh scripts/isaacsim_microduck_tutorial_sil.py --isaac-native --headless --episodes 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autolab.virtual_world import (  # noqa: E402
    CourierAssayIntent,
    MicroduckAutoLabSIL,
    SyntheticReplicatorWriter,
    WetLabArenaConfig,
    default_microduck_urdf_path,
    export_scene_to_usda,
    export_urdf_to_usda,
    validate_imported_articulation,
)


def _isaacsim_available() -> bool:
    return importlib.util.find_spec("isaacsim") is not None


def run_headless_openusd_pipeline(
    output_dir: Path,
    num_episodes: int = 3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute all 3 virtual-world tutorial pillars using the built-in OpenUSD + SIL engine."""
    output_dir.mkdir(parents=True, exist_ok=True)
    usd_dir = output_dir / "usd"
    rep_dir = output_dir / "replicator_dataset"

    # Step 1: Import 14-DoF Microduck URDF -> OpenUSD (#usda 1.0) & Test-Stand validation
    robot_usda_path = usd_dir / "microduck_autolab.usda"
    urdf_model, robot_usda_path = export_urdf_to_usda(robot_usda_path, default_microduck_urdf_path())
    validation = validate_imported_articulation(
        urdf_model,
        robot_usda_path.read_text(encoding="utf-8"),
    )
    if not validation.passed:
        raise RuntimeError(f"Microduck articulation validation failed: {validation.violations}")

    # Step 2: Compose SimReady Wet-Lab Arena OpenUSD (#usda 1.0)
    arena_usda_path = usd_dir / "wetlab_simready_arena.usda"
    arena_cfg = WetLabArenaConfig(
        seed=seed,
        microduck_usd_reference="./microduck_autolab.usda",
    )
    scene, arena_usda_path = export_scene_to_usda(arena_usda_path, arena_cfg)

    # Step 3A: Verify Formal Safety Shield blocks unsealed liquid vial transport
    sil = MicroduckAutoLabSIL(urdf_model=urdf_model)
    unsealed_ep = sil.run_episode(
        intent=CourierAssayIntent(vial_sealed=False, vial_payload_mass_g=9.0),
        scene=scene,
        episode_id="preflight_unsealed_block_check",
        seed=seed,
    )

    # Step 3B: Generate domain-randomized SIL + Replicator synthetic dataset
    writer = SyntheticReplicatorWriter(rep_dir, sil_runner=sil)
    dataset_summary = writer.generate_dataset(num_episodes=num_episodes, base_seed=seed)

    return {
        "mode": "headless_openusd",
        "output_dir": str(output_dir),
        "step1_robot_import": {
            "urdf_path": str(default_microduck_urdf_path()),
            "robot_usda_path": str(robot_usda_path),
            "validation": validation.to_dict(),
        },
        "step2_simready_scene": {
            "arena_usda_path": str(arena_usda_path),
            "num_placed_prims": len(scene.prims),
            "station_a_dock_xy_m": list(scene.station_a_dock_xy_m),
            "station_b_dock_xy_m": list(scene.station_b_dock_xy_m),
            "semantic_classes": scene.semantic_class_map(),
        },
        "step3_sil_and_replicator": {
            "unsealed_vial_blocked_by_shield": unsealed_ep.halted_by_safety_shield,
            "unsealed_halt_reason": unsealed_ep.halt_reason,
            "num_episodes": dataset_summary.num_episodes,
            "total_frames": dataset_summary.total_frames,
            "total_coco_2d_bboxes": dataset_summary.total_coco_annotations,
            "total_6d_pose_frames": dataset_summary.total_6d_pose_records,
            "all_episodes_safe_and_docked": dataset_summary.all_episodes_safe_and_docked,
            "manifest_path": str(dataset_summary.manifest_path),
            "coco_json_path": str(dataset_summary.coco_json_path),
            "poses_6d_jsonl_path": str(dataset_summary.poses_6d_jsonl_path),
            "lerobot_jsonl_path": str(dataset_summary.lerobot_jsonl_path),
        },
    }


def run_native_isaacsim_pipeline(
    output_dir: Path,
    headless: bool = True,
    num_episodes: int = 3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute inside NVIDIA Isaac Sim 4.5 / 5.0 Python (`./python.sh`)."""
    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    sim_app = SimulationApp({"headless": headless})
    try:
        import omni.kit.commands  # type: ignore[import-not-found]
        import omni.replicator.core as rep  # type: ignore[import-not-found]
        import omni.usd  # type: ignore[import-not-found]
        from isaacsim.core.api import World  # type: ignore[import-not-found]

        output_dir.mkdir(parents=True, exist_ok=True)
        usd_dir = output_dir / "usd"
        usd_dir.mkdir(parents=True, exist_ok=True)

        # Export & open our SimReady Wet-Lab OpenUSD stage directly in Omniverse USD context
        arena_usda = usd_dir / "wetlab_simready_arena.usda"
        scene, _ = export_scene_to_usda(arena_usda, WetLabArenaConfig(seed=seed))
        omni.usd.get_context().open_stage(str(arena_usda))

        # Native Isaac Sim URDF importer extension call
        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        import_config.merge_fixed_joints = False
        import_config.fix_base = False
        import_config.make_default_prim = False
        import_config.create_physics_scene = False
        urdf_path = str(default_microduck_urdf_path())
        imported_robot_usd = str(usd_dir / "microduck_isaac_native.usd")
        _ok, robot_prim_path = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=urdf_path,
            import_config=import_config,
            dest_path=imported_robot_usd,
        )

        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 240.0, rendering_dt=1.0 / 30.0)
        world.reset()

        # Attach Omniverse Replicator BasicWriter on the Microduck head RGB-D camera
        cam_prim = f"{robot_prim_path}/head_rgbd_tof_camera/RGBDTofSensor"
        cam = rep.create.camera(position=(-0.85, -0.08, 0.36), look_at=(0.92, 0.24, 0.45))
        rp = rep.create.render_product(cam, (256, 256))
        rep_out = output_dir / "isaac_native_replicator"
        writer = rep.WriterRegistry.get("BasicWriter")
        writer.initialize(
            output_dir=str(rep_out),
            rgb=True,
            distance_to_image_plane=True,
            semantic_segmentation=True,
            bounding_box_2d_tight=True,
        )
        writer.attach([rp])

        for _ in range(60):
            world.step(render=True)

        # Also export the synchronized SIL + LeRobot verification bundle
        sil_report = run_headless_openusd_pipeline(output_dir=output_dir, num_episodes=num_episodes, seed=seed)
        sil_report["mode"] = "isaacsim_native_4_5_or_5_0"
        sil_report["isaac_native"] = {
            "robot_prim_path": robot_prim_path,
            "head_camera_prim_hint": cam_prim,
            "replicator_output_dir": str(rep_out),
        }
        return sil_report
    finally:
        sim_app.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-Lab + 14-DoF Microduck Virtual World SIL & Replicator Tutorial Runner."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless-usd",
        action="store_true",
        help="Force built-in OpenUSD (#usda 1.0) compiler + SIL physics & Replicator dataset engine.",
    )
    mode.add_argument(
        "--isaac-native",
        action="store_true",
        help="Run inside NVIDIA Isaac Sim 4.5 / 5.0 Python (`./python.sh`).",
    )
    parser.add_argument("--headless", action="store_true", default=True, help="Run Isaac Sim headless.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of domain-randomized SIL episodes.")
    parser.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Artifact output directory (defaults to a temporary directory if omitted).",
    )
    parser.add_argument("--json", action="store_true", help="Emit pure JSON report to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir) if args.output_dir else Path(tempfile.mkdtemp(prefix="autolab_isaac_sil_"))

    use_native = args.isaac_native or (not args.headless_usd and _isaacsim_available())
    if use_native:
        if not _isaacsim_available():
            raise RuntimeError(
                "--isaac-native requested, but `isaacsim` package is not installed in this Python interpreter. "
                "Launch via Isaac Sim's `./python.sh` or pass `--headless-usd`."
            )
        report = run_native_isaacsim_pipeline(
            output_dir=out_dir,
            headless=args.headless,
            num_episodes=args.episodes,
            seed=args.seed,
        )
    else:
        report = run_headless_openusd_pipeline(
            output_dir=out_dir,
            num_episodes=args.episodes,
            seed=args.seed,
        )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        v = report["step1_robot_import"]["validation"]
        s3 = report["step3_sil_and_replicator"]
        print("=== Auto-Lab + Microduck (14-DoF) Virtual World SIL & Replicator Report ===")
        print(f"Mode                        : {report['mode']}")
        print(f"Robot USD                   : {report['step1_robot_import']['robot_usda_path']}")
        print(
            f"Test-Stand Validation       : PASSED={v['passed']} | DoFs={v['actuated_dof_count']} "
            f"| Mass={v['total_mass_kg']:.3f} kg | CoM Margin={v['com_support_margin_m']*1e3:.1f} mm"
        )
        print(f"SimReady Wet-Lab USD        : {report['step2_simready_scene']['arena_usda_path']}")
        print(
            f"Safety Shield Unsealed Gate : BLOCKED={s3['unsealed_vial_blocked_by_shield']} "
            f"({s3['unsealed_halt_reason']})"
        )
        print(
            f"SIL & Replicator Dataset    : Episodes={s3['num_episodes']} | Frames={s3['total_frames']} "
            f"| COCO 2D BBoxes={s3['total_coco_2d_bboxes']} | All Safe & Docked={s3['all_episodes_safe_and_docked']}"
        )
        print(f"Dataset Manifest            : {s3['manifest_path']}")

    ok = (
        report["step1_robot_import"]["validation"]["passed"]
        and report["step3_sil_and_replicator"]["unsealed_vial_blocked_by_shield"]
        and report["step3_sil_and_replicator"]["all_episodes_safe_and_docked"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
