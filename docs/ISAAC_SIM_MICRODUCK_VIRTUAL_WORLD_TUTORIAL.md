# Hands-On Tutorial: Building a Virtual World in NVIDIA Isaac Sim / OpenUSD to Test the Auto-Lab + Microduck (`🦆`) Stack

This tutorial walks through building, validating, and running a physically calibrated **OpenUSD / NVIDIA Isaac Sim Virtual World** for testing the **Auto-Lab + 14-DoF Microduck Wet-Lab Courier Stack** in closed loop (**Software-in-the-Loop, SIL**) and generating **Omniverse Replicator / MS-COCO + LeRobot** synthetic datasets.

```mermaid
flowchart LR
    URDF["1. Microduck 14-DoF URDF<br/>assets/robots/microduck_autolab.urdf"] --> IMP["OpenUSD Articulation Compiler<br/>& Test-Stand Validator (#usda 1.0)"]
    CAT["2. SimReady Wet-Lab Catalog<br/>UsdPhysics + PBR + SemanticsAPI"] --> SCENE["Wet-Lab OpenUSD Arena<br/>Station A -> Obstacles -> Station B"]
    IMP --> SIL["3. Closed-Loop SIL Runner<br/>MicroduckAutoLabSIL"]
    SCENE --> SIL
    SIL --> SHIELD["Formal Safety Shield<br/>Seal Gate + ZMP + ToF >= 0.18 m + Bond Slosh"]
    SHIELD --> REP["Replicator Synthetic Dataset<br/>COCO 2D BBoxes + 6D Poses + LeRobot + .npz"]
```

---

## Quickstart (Dual-Mode Execution)

The tutorial runner (`scripts/isaacsim_microduck_tutorial_sil.py`) supports two execution modes out of the box:

### Mode A: Headless OpenUSD + Built-In SIL Engine (Zero GPU / Standard Python)

Runs anywhere Python + NumPy are installed—compiles valid ASCII OpenUSD (`#usda 1.0`) stages, executes the Isaac Test-Stand validator, simulates closed-loop bipedal locomotion & raycast RGB-D/ToF/IMU sensors, and writes the Replicator synthetic dataset:

```bash
python scripts/isaacsim_microduck_tutorial_sil.py --headless-usd --episodes 3 --output-dir ./artifacts/isaac_sil_demo
```

### Mode B: Native NVIDIA Isaac Sim 4.5 / 5.0 (`./python.sh`)

When launched inside an NVIDIA Isaac Sim 4.5 or 5.0 workstation or container, the same script bootstraps `isaacsim.SimulationApp`, runs `URDFParseAndImportFile`, opens the SimReady `.usda` stage inside `isaacsim.core.api.World`, and attaches `omni.replicator.core` `BasicWriter`:

```bash
/isaac-sim/python.sh scripts/isaacsim_microduck_tutorial_sil.py --isaac-native --headless --episodes 3 --output-dir ./artifacts/isaac_native_demo
```

---

## Pillar 1: Import and Validate Your 14-DoF Microduck Robot

### 1.1 Calibrated Wet-Lab Courier URDF (`assets/robots/microduck_autolab.urdf`)

The Microduck courier is modeled as a **2.452 kg, 14-DoF bipedal robot** equipped with a **sealed 4-vial courier backpack** and four onboard sensor frames:

| Kinematic Group | Actuated Revolute Joints / Fixed Frames | Physical Role |
| :--- | :--- | :--- |
| **Torso & Courier Payload** | `base_link`, `vial_backpack_link` (`fixed`) | Chassis + 4-slot sealed assay vial rack |
| **Left 5-DoF Leg** | `left_hip_yaw`, `left_hip_roll`, `left_hip_pitch`, `left_knee_pitch`, `left_ankle_pitch` | Bipedal stance, swing, and lateral ZMP sway |
| **Right 5-DoF Leg** | `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`, `right_knee_pitch`, `right_ankle_pitch` | Symmetric bipedal gait actuation |
| **4-DoF Neck / Head / Beak** | `neck_pitch`, `head_pan`, `head_tilt`, `beak_yaw` | Active gaze tracking of obstacles and benches |
| **Onboard Sensor Frames** | `head_rgbd_tof_camera`, `torso_imu_6axis`, `left_foot_contact`, `right_foot_contact` | 64×64 RGB-D + 9-zone ToF, 6-axis IMU, sole pads |

### 1.2 OpenUSD (`#usda 1.0`) Compilation & Test-Stand "Snap-to-Limits" Validation

`autolab/virtual_world/urdf_usd_importer.py` compiles the URDF XML into ASCII OpenUSD (`#usda 1.0`) carrying:

- `PhysicsScene` (`UsdPhysics.Scene` + `PhysxSceneAPI`, $g = 9.81\text{ m/s}^2$)
- Root articulation `Xform` with `PhysicsArticulationRootAPI` (`UsdPhysics.ArticulationRootAPI`) and `PhysxArticulationAPI` (`PhysxSchema.PhysxArticulationAPI`)
- Per-link `PhysicsRigidBodyAPI` (`UsdPhysics.RigidBodyAPI`), `PhysicsMassAPI` (`UsdPhysics.MassAPI` diagonal principal inertias and principal-axes quaternions), and `PhysicsCollisionAPI` (`Cube`, `Cylinder`, `Sphere`)
- Per-joint `PhysicsRevoluteJoint` (`UsdPhysics.RevoluteJoint`) with radian limits converted to degrees (`physics:lowerLimit`, `physics:upperLimit`) and `PhysicsDriveAPI:angular` (`UsdPhysics.DriveAPI` stiffness, damping, and max torque)

Before dropping the robot onto the lab floor, run the **Isaac Sim Test-Stand Validator**:

```python
from autolab.virtual_world import (
    compile_urdf_to_usda,
    parse_urdf_file,
    validate_imported_articulation,
)

model = parse_urdf_file()
usda_stage = compile_urdf_to_usda(model)
report = validate_imported_articulation(model, usda_stage)

assert report.passed
print(report.to_dict())
```

The test-stand validator verifies:
1. **Positive-definite link masses & inertia tensors** (including rigid-body principal triangle inequalities $I_1 + I_2 > I_3$).
2. **42-pose "Snap-to-Limits" sweep** (`lowerLimit`, `midRange`, `upperLimit` across all 14 revolute joints), checking orthonormal $\mathrm{SE}(3)$ link transforms and USD degree-limit parity.
3. **Whole-body CoM support-polygon margin** (`> 38 mm` inside the bipedal foot contact hull).
4. **Non-adjacent collision clearance** (`> 54 mm` self-collision margin in standing crouch).
5. **Onboard sensor mounts** (`head_rgbd_tof_camera`, `torso_imu_6axis`, `left_foot_contact`, `right_foot_contact`).

---

## Pillar 2: Build a Wet-Lab Arena with SimReady Assets

`autolab/virtual_world/simready_scene.py` provides `SIMREADY_ASSET_CATALOG` and `compose_simready_wetlab_scene`, generating `#usda 1.0` stages where every station, ANSI/SLAS labware prop, analytical instrument, and aisle hazard includes:

- **`UsdPhysics` Rigid Body, Mass, CoM, and Colliders** (`PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsCollisionAPI`)
- **`UsdPhysics.MaterialAPI`** (`PhysicsMaterialAPI`: calibrated static/dynamic friction $\mu$ and restitution)
- **`UsdPreviewSurface` PBR Shaders** (diffuse albedo, roughness, metallic, opacity)
- **Omniverse Replicator `Semantics.SemanticsAPI`** (`SemanticsAPI:Labels` with `semantics:labels:class`)

### Included SimReady Wet-Lab Assets

- **Arena & Calibration**: `lab_floor_antislip` ($\mu \in [0.45, 0.95]$), `microduck_calibration_stand`
- **Sample Prep Bench (`Station_A`)**: `prep_bench_station_A` populated with `corning_96_wellplate`, `reagent_reservoir`, and `pipette_tiprack`
- **Spectroscopy Bench (`Station_B`)**: `spectroscopy_bench_station_B` populated with `raman_reader_dock`, `centrifuge_unit`, and `gel_camera_hood`
- **Randomized Corridor Obstacles & Hazards**: `simready_safety_cone`, `simready_reagent_cart`, and low-friction `spill_hazard_zone` ($\mu = 0.18$)

```python
from autolab.virtual_world import WetLabArenaConfig, export_scene_to_usda

scene, path = export_scene_to_usda(
    "artifacts/wetlab_simready_arena.usda",
    WetLabArenaConfig(seed=42, floor_friction_mu=0.72, num_safety_cones=2),
)
```

---

## Pillar 3: Test Your Stack in the Loop (SIL) & Generate Synthetic Data

`autolab/virtual_world/sil_and_replicator.py` closes the full perception-planning-control-safety loop (`MicroduckAutoLabSIL`):

1. **`CourierAssayIntent`**: Specifies source/target docks (`Station_A -> Station_B`), vial seal state (`vial_sealed`), liquid fill fraction, vial geometry, and payload mass (`0..15 g`).
2. **`LatentWorldModelMPCPolicy`**: Reconstructs perceived obstacle boundaries from the 9-beam ToF fan, identifies open corridor subgoals when obstacles block direct sightlines, rolls out $H = 12$ step candidate trajectories, and actively pans the Microduck's 4-DoF neck/head toward nearby hazards and target stations.
3. **`MicroduckFormalSafetyShield`**: Certifies every command prior to physics actuation against four physical invariants:
   - **Hermetic Vial Seal Gate**: Immediately halts locomotion (`UNSEALED_VIAL_TRANSPORT_BLOCKED`) if `vial_sealed == False` while carrying liquid payload.
   - **ToF Control Barrier Function (`>= 0.18 m`)**: Scales forward speed and steers away from obstacles whenever forward ToF clearance approaches the `0.18 m` safety envelope.
   - **Zero-Moment-Point (`ZMP`) & Friction-Cone Stability**: Bounds longitudinal acceleration and centripetal turn demand $|v \omega|$ inside the friction-scaled bipedal foot support polygon.
   - **Bond-Number Cylindrical Bessel Slosh Cap**: Bounds horizontal acceleration using dimensionless Bond number $\mathrm{Bo} = \rho g R^2 / \sigma$ and fundamental Bessel mode $\xi_{11} = 1.8412$ so liquid slosh energy stays gentle.
4. **Multimodal Raycast Sensor Suite & `SyntheticReplicatorWriter`**:
   - Renders `64x64x3` shaded RGB, metric depth (`m`), per-pixel semantic class masks, tight 2D COCO bounding boxes, camera-frame 6D poses, 9-zone ToF ranges, 6-axis IMU specific force & angular velocity, 14-DoF joint states, and Bessel liquid slosh energy.
   - Randomizes lighting (`[380, 1120] lux`, `[3900, 6400] K`), floor friction (`mu in [0.45, 0.95]`), obstacle layouts, camera extrinsics jitter, and vial payload mass (`0..15 g`).

### Exported Synthetic Dataset Structure

| File | Format & Contents |
| :--- | :--- |
| `manifest.json` | Domain-randomization samples, semantic ID table, and per-episode safety audit |
| `bbox_2d_tight_coco.json` | Standard MS-COCO `images`, `annotations` (`[x, y, w, h]`), and SimReady `categories` |
| `poses_6d.jsonl` | Camera intrinsics $K$ plus camera-frame & world-frame 6D poses (`position_cam_m`, `quaternion_cam_wxyz`) |
| `lerobot_episodes.jsonl` | LeRobot-compatible visuomotor tuples (`observation.state`, `action`, `next.reward`, `next.done`) |
| `tensors/episode_XXX.npz` | Compressed arrays: `rgb`, `depth_m`, `semantic_mask`, `imu_accel_mps2`, `imu_gyro_rps`, `tof_ranges_m`, `joint_positions_rad`, `joint_velocities_rps`, `actions`, `slosh_energy_mj` |

---

## Verification Suite

Run the complete unit and integration test suite locally:

```bash
ruff check .
pytest tests/test_isaac_microduck_virtual_world.py -q
```
