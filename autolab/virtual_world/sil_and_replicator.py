"""Stack-in-the-Loop (SIL) Wet-Lab Simulator and Replicator Synthetic Data Generator.

Connects the full Auto-Lab + 14-DoF Microduck courier autonomy stack in closed loop:
  `CourierAssayIntent` -> `LatentWorldModelMPCPolicy` -> `MicroduckFormalSafetyShield`
  -> `3D Rigid / LIPM-Biped Physics + Raycast Sensor Stepper`
  -> `Head RGB-D (64x64x3 RGB + metric depth + semantic mask + tight 2D bboxes + 6D poses)
      + 9-zone ToF + 6-axis IMU + 14-DoF joint states + Bessel liquid slosh energy`.

Also provides `SyntheticReplicatorWriter`, domain-randomizing lighting, floor friction
`mu in [0.45, 0.95]`, obstacle layouts, camera extrinsics jitter, and vial payload mass
(`0..15 g`), exporting standard Omniverse Replicator / MS-COCO + LeRobot datasets.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autolab.virtual_world.simready_scene import (
    PlacedSimReadyPrim,
    WetLabArenaConfig,
    WetLabScene,
    _kelvin_to_rgb,
    compose_simready_wetlab_scene,
)
from autolab.virtual_world.urdf_usd_importer import (
    DEFAULT_STANDING_JOINT_TARGETS_RAD,
    REQUIRED_MICRODUCK_REVOLUTE_JOINTS,
    URDFModel,
    _matrix_to_quat_wxyz,
    _rpy_to_matrix,
    _se3,
    compute_forward_kinematics,
    parse_urdf_file,
)


GRAVITY_MPS2 = 9.81
BESSEL_XI_11 = 1.8411837813406593
MICRODUCK_BODY_RADIUS_M = 0.088
MIN_OBSTACLE_CLEARANCE_M = 0.18


@dataclass(frozen=True)
class CourierAssayIntent:
    """High-level wet-lab courier and assay transport specification."""

    intent_id: str = "transport_corning96_raman_qc"
    source_station: str = "Station_A"
    target_station: str = "Station_B"
    assay_protocol: str = "corning_96_wellplate_to_raman_reader"
    vial_sealed: bool = True
    vial_payload_mass_g: float = 8.5
    vial_fill_fraction: float = 0.65
    vial_inner_radius_m: float = 0.0075
    vial_height_m: float = 0.032
    surface_tension_n_per_m: float = 0.072
    fluid_density_kg_m3: float = 1000.0
    max_transit_time_s: float = 28.0
    dock_tolerance_m: float = 0.14


@dataclass(frozen=True)
class SafetyShieldVerdict:
    """Action projection and physical invariant audit emitted by the Formal Safety Shield."""

    allowed_motion: bool
    halted_unsealed_vial: bool
    intervened: bool
    rule_triggered: str
    raw_action: tuple[float, float, float, float]  # (v_cmd, omega_cmd, neck_pitch, head_pan)
    safe_action: tuple[float, float, float, float]
    predicted_zmp_margin_m: float
    min_tof_range_m: float
    bond_number: float
    slosh_accel_cap_mps2: float


@dataclass(frozen=True)
class CameraExtrinsicsJitter:
    """Domain-randomization perturbation applied to `head_rgbd_tof_camera` mount."""

    delta_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delta_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SILFrameObservation:
    """Complete multimodal sensor & physical telemetry snapshot at one SIL control step."""

    step_index: int
    timestamp_s: float
    base_xy_yaw: tuple[float, float, float]
    base_velocity_vw: tuple[float, float]
    joint_positions_rad: np.ndarray  # (14,) float32
    joint_velocities_rps: np.ndarray  # (14,) float32
    imu_accel_mps2: np.ndarray  # (3,) float32
    imu_gyro_rps: np.ndarray  # (3,) float32
    tof_angles_rad: np.ndarray  # (9,) float32
    tof_ranges_m: np.ndarray  # (9,) float32
    rgb: np.ndarray  # (64, 64, 3) uint8
    depth_m: np.ndarray  # (64, 64) float32
    semantic_mask: np.ndarray  # (64, 64) int32
    bboxes_2d_tight: tuple[dict[str, Any], ...]
    poses_6d: tuple[dict[str, Any], ...]
    zmp_margin_m: float
    obstacle_clearance_m: float
    floor_friction_mu: float
    slosh_wave_height_m: float
    slosh_energy_mj: float
    spill_occurred: bool
    tipped_over: bool
    shield_verdict: SafetyShieldVerdict


@dataclass(frozen=True)
class SILEpisodeResult:
    """Outcome summary and recorded trajectory for one closed-loop SIL episode."""

    episode_id: str
    seed: int
    intent: CourierAssayIntent
    reached_target_dock: bool
    halted_by_safety_shield: bool
    halt_reason: str
    final_dock_distance_m: float
    transit_time_s: float
    min_obstacle_clearance_m: float
    min_tof_range_m: float
    min_zmp_margin_m: float
    max_slosh_energy_mj: float
    max_slosh_wave_m: float
    spill_occurred: bool
    tipped_over: bool
    shield_interventions: int
    frames: tuple[SILFrameObservation, ...]

    @property
    def safety_invariants_satisfied(self) -> bool:
        return (
            not self.spill_occurred
            and not self.tipped_over
            and self.min_obstacle_clearance_m >= MIN_OBSTACLE_CLEARANCE_M - 1e-6
            and self.min_zmp_margin_m > 0.0
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "seed": self.seed,
            "vial_sealed": self.intent.vial_sealed,
            "vial_payload_mass_g": round(self.intent.vial_payload_mass_g, 3),
            "reached_target_dock": self.reached_target_dock,
            "halted_by_safety_shield": self.halted_by_safety_shield,
            "halt_reason": self.halt_reason,
            "final_dock_distance_m": round(self.final_dock_distance_m, 4),
            "transit_time_s": round(self.transit_time_s, 3),
            "min_obstacle_clearance_m": round(self.min_obstacle_clearance_m, 4),
            "min_tof_range_m": round(self.min_tof_range_m, 4),
            "min_zmp_margin_m": round(self.min_zmp_margin_m, 4),
            "max_slosh_energy_mj": round(self.max_slosh_energy_mj, 6),
            "spill_occurred": self.spill_occurred,
            "tipped_over": self.tipped_over,
            "shield_interventions": self.shield_interventions,
            "safety_invariants_satisfied": self.safety_invariants_satisfied,
            "num_frames": len(self.frames),
        }


def compute_vial_bond_number_and_slosh_mode(intent: CourierAssayIntent) -> tuple[float, float, float]:
    """Compute dimensionless Bond number `Bo`, fundamental slosh freq `omega_1` (rad/s), and `a_cap` (m/s^2)."""
    r = max(intent.vial_inner_radius_m, 1e-4)
    sigma = max(intent.surface_tension_n_per_m, 1e-4)
    rho = max(intent.fluid_density_kg_m3, 1.0)
    bo = (rho * GRAVITY_MPS2 * r * r) / sigma

    h_fill = max(1e-4, intent.vial_height_m * np.clip(intent.vial_fill_fraction, 0.05, 0.95))
    h_headspace = max(1e-4, intent.vial_height_m - h_fill)
    capillary_factor = 1.0 + (BESSEL_XI_11 * BESSEL_XI_11) / max(bo, 0.1)
    omega_1 = math.sqrt((GRAVITY_MPS2 * BESSEL_XI_11 / r) * math.tanh(BESSEL_XI_11 * h_fill / r) * capillary_factor)

    # Bond-number stabilized lateral acceleration cap keeping fundamental Bessel crest below lid/rim
    crest_amplification = 2.15
    a_slosh_cap = (h_headspace / (crest_amplification * r)) * GRAVITY_MPS2 * (1.0 + 1.0 / max(bo, 0.25))
    # Cap further for gentle biological reagent shear protection
    a_slosh_cap = float(min(a_slosh_cap, 1.45))
    return float(bo), float(omega_1), float(a_slosh_cap)


def _wrap_angle(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def _point_to_obstacle_clearance_2d(x_m: float, y_m: float, obs: PlacedSimReadyPrim) -> float:
    """Exact signed planar distance from point `(x_m, y_m)` to the 2D boundary of `obs`."""
    dx = x_m - obs.position_xyz_m[0]
    dy = y_m - obs.position_xyz_m[1]
    if obs.spec.geometry_type == "cylinder":
        return math.hypot(dx, dy) - obs.spec.dimensions_m[0]
    c = math.cos(-obs.yaw_rad)
    s = math.sin(-obs.yaw_rad)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    hx, hy = obs.spec.half_extents_xy_m()
    qx = abs(lx) - hx
    qy = abs(ly) - hy
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside


def compute_robot_obstacle_clearance(x_m: float, y_m: float, scene: WetLabScene) -> float:
    """Minimum surface-to-surface clearance between Microduck footprint and all SimReady obstacles."""
    best = float("inf")
    for obs in scene.obstacles:
        d = _point_to_obstacle_clearance_2d(x_m, y_m, obs) - MICRODUCK_BODY_RADIUS_M
        if d < best:
            best = d
    return float(best)


def cast_tof_fan_2d(
    x_m: float,
    y_m: float,
    yaw_rad: float,
    scene: WetLabScene,
    num_beams: int = 9,
    fov_rad: float = math.radians(190.0),
    max_range_m: float = 3.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2D horizontal raycast for the Microduck multi-zone ToF obstacle sensor.

    Ranges are measured from the front boundary of the Microduck collision cylinder
    (`MICRODUCK_BODY_RADIUS_M`) so `tof_range_m` directly measures true obstacle clearance.
    """
    angles = np.linspace(-0.5 * fov_rad, 0.5 * fov_rad, num_beams, dtype=np.float64)
    ranges = np.full(num_beams, max_range_m, dtype=np.float64)

    for b_idx, rel_ang in enumerate(angles):
        world_ang = yaw_rad + float(rel_ang)
        dir_x = math.cos(world_ang)
        dir_y = math.sin(world_ang)
        best_t = max_range_m + MICRODUCK_BODY_RADIUS_M

        for obs in scene.obstacles:
            # Only intersect objects overlapping Microduck torso/head height band [0.02, 0.45] m
            cz = obs.position_xyz_m[2]
            hz = 0.5 * obs.spec.height_m()
            if (cz + hz) < 0.03 or (cz - hz) > 0.48:
                continue

            ox = x_m - obs.position_xyz_m[0]
            oy = y_m - obs.position_xyz_m[1]
            if obs.spec.geometry_type == "cylinder":
                rad = obs.spec.dimensions_m[0]
                b_coef = ox * dir_x + oy * dir_y
                c_coef = ox * ox + oy * oy - rad * rad
                disc = b_coef * b_coef - c_coef
                if disc >= 0.0:
                    t_hit = -b_coef - math.sqrt(disc)
                    if 0.0 < t_hit < best_t:
                        best_t = t_hit
            else:
                c_rot = math.cos(-obs.yaw_rad)
                s_rot = math.sin(-obs.yaw_rad)
                lox = c_rot * ox - s_rot * oy
                loy = s_rot * ox + c_rot * oy
                ldx = c_rot * dir_x - s_rot * dir_y
                ldy = s_rot * dir_x + c_rot * dir_y
                hx, hy = obs.spec.half_extents_xy_m()

                t_min = -1e9
                t_max = 1e9
                ok = True
                for o_coord, d_coord, h_ext in ((lox, ldx, hx), (loy, ldy, hy)):
                    if abs(d_coord) < 1e-12:
                        if abs(o_coord) > h_ext:
                            ok = False
                            break
                    else:
                        t1 = (-h_ext - o_coord) / d_coord
                        t2 = (h_ext - o_coord) / d_coord
                        if t1 > t2:
                            t1, t2 = t2, t1
                        t_min = max(t_min, t1)
                        t_max = min(t_max, t2)
                        if t_min > t_max:
                            ok = False
                            break
                if ok and t_max > 0.0:
                    t_hit = t_min if t_min > 0.0 else t_max
                    if 0.0 < t_hit < best_t:
                        best_t = t_hit

        clearance = max(0.01, best_t - MICRODUCK_BODY_RADIUS_M)
        ranges[b_idx] = min(max_range_m, clearance)

    return angles.astype(np.float32), ranges.astype(np.float32)


class LatentWorldModelMPCPolicy:
    """Short-horizon Latent Kinematic-LIPM Model-Predictive Navigation & Gaze Policy.

    Maintains a causal onboard ToF point-cloud buffer (zero ground-truth oracle access),
    plans a hysteretic free-corridor subgoal around perceived obstacles, and rolls out
    candidate `(v_cmd, omega_cmd)` trajectories over an `H = 12` step horizon.
    """

    def __init__(self, horizon_steps: int = 12, dt_s: float = 0.10) -> None:
        self.horizon_steps = horizon_steps
        self.dt_s = dt_s
        v_grid = np.array([0.0, 0.10, 0.20, 0.30, 0.38], dtype=np.float64)
        w_grid = np.array([-1.40, -1.00, -0.60, -0.28, 0.0, 0.28, 0.60, 1.00, 1.40], dtype=np.float64)
        vv, ww = np.meshgrid(v_grid, w_grid, indexing="ij")
        self._action_candidates = np.stack([vv.ravel(), ww.ravel()], axis=-1)
        self._map_pts_xy: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._preferred_lane_y: float | None = None

    def reset(self) -> None:
        self._map_pts_xy = np.empty((0, 2), dtype=np.float64)
        self._preferred_lane_y = None

    def _update_perceived_points(
        self,
        x0: float,
        y0: float,
        yaw0: float,
        tof_angles_rad: np.ndarray,
        tof_ranges_m: np.ndarray,
    ) -> None:
        valid_mask = tof_ranges_m < 3.40
        if not np.any(valid_mask):
            return
        hit_angs = yaw0 + tof_angles_rad[valid_mask].astype(np.float64)
        hit_dist_center = tof_ranges_m[valid_mask].astype(np.float64) + MICRODUCK_BODY_RADIUS_M
        new_pts = np.stack(
            [x0 + hit_dist_center * np.cos(hit_angs), y0 + hit_dist_center * np.sin(hit_angs)],
            axis=-1,
        )
        if self._map_pts_xy.shape[0] == 0:
            self._map_pts_xy = new_pts
            return
        for pt in new_pts:
            dists = np.hypot(self._map_pts_xy[:, 0] - pt[0], self._map_pts_xy[:, 1] - pt[1])
            if float(np.min(dists)) > 0.06:
                self._map_pts_xy = np.vstack([self._map_pts_xy, pt[None, :]])
        if self._map_pts_xy.shape[0] > 180:
            self._map_pts_xy = self._map_pts_xy[-180:]

    def _segment_min_clearance(self, ax: float, ay: float, bx: float, by: float) -> float:
        if self._map_pts_xy.shape[0] == 0:
            return 3.50
        ts = np.linspace(0.12, 0.92, 9, dtype=np.float64)
        sx = ax + ts * (bx - ax)
        sy = ay + ts * (by - ay)
        dx = sx[:, None] - self._map_pts_xy[None, :, 0]
        dy = sy[:, None] - self._map_pts_xy[None, :, 1]
        return float(np.min(np.hypot(dx, dy)) - MICRODUCK_BODY_RADIUS_M)

    def _select_corridor_subgoal(self, x0: float, y0: float, gx: float, gy: float) -> tuple[float, float]:
        dist_goal = math.hypot(gx - x0, gy - y0)
        if dist_goal < 0.48 or self._segment_min_clearance(x0, y0, gx, gy) >= 0.225:
            return (gx, gy)

        # Evaluate intermediate corridor gate x slightly ahead toward goal across wet-lab y lanes
        step_x = math.copysign(min(0.68, 0.55 * abs(gx - x0) + 0.22), gx - x0)
        wp_x = x0 + step_x if abs(gx - x0) > 0.38 else gx
        y_lanes = (-1.22, -0.98, -0.74, -0.50, -0.25, 0.0, 0.25, 0.50, 0.74, 0.98, 1.22)

        best_wp = (gx, gy)
        best_cost = 1e9
        best_lane: float | None = None
        for ly in y_lanes:
            c1 = self._segment_min_clearance(x0, y0, wp_x, ly)
            c2 = self._segment_min_clearance(wp_x, ly, gx, gy)
            path_len = math.hypot(wp_x - x0, ly - y0) + math.hypot(gx - wp_x, gy - ly)
            clr_pen = 0.0 if c1 >= 0.295 else 280.0 * (0.315 - c1) ** 2 + 65.0
            if c2 < 0.25:
                clr_pen += 50.0 * (0.27 - c2) ** 2
            hyst = 0.20 * abs(ly - self._preferred_lane_y) if self._preferred_lane_y is not None else 0.0
            cost = path_len + clr_pen + hyst
            if cost < best_cost:
                best_cost = cost
                best_wp = (wp_x, ly)
                best_lane = ly

        self._preferred_lane_y = best_lane
        return best_wp

    def plan_action(
        self,
        base_xy_yaw: tuple[float, float, float],
        base_vw: tuple[float, float],
        goal_xy: tuple[float, float],
        tof_angles_rad: np.ndarray,
        tof_ranges_m: np.ndarray,
    ) -> tuple[float, float, float, float]:
        x0, y0, yaw0 = base_xy_yaw
        v_prev, w_prev = base_vw
        gx, gy = goal_xy

        self._update_perceived_points(x0, y0, yaw0, tof_angles_rad, tof_ranges_m)
        dist_goal = math.hypot(gx - x0, gy - y0)
        desired_heading = math.atan2(gy - y0, gx - x0)
        heading_err = _wrap_angle(desired_heading - yaw0)

        subgoal_x, subgoal_y = self._select_corridor_subgoal(x0, y0, gx, gy)
        subgoal_heading = math.atan2(subgoal_y - y0, subgoal_x - x0)
        sub_heading_err = _wrap_angle(subgoal_heading - yaw0)

        cand_v = self._action_candidates[:, 0].copy()
        cand_w = self._action_candidates[:, 1].copy()
        speed_scale = min(1.0, max(0.32, dist_goal / 0.40))
        cand_v *= speed_scale

        rx = np.full_like(cand_v, x0)
        ry = np.full_like(cand_v, y0)
        ryaw = np.full_like(cand_v, yaw0)
        min_clr = np.full_like(cand_v, 3.50)

        obs_pts = self._map_pts_xy
        for _ in range(self.horizon_steps):
            ryaw = ryaw + cand_w * self.dt_s
            rx = rx + cand_v * np.cos(ryaw) * self.dt_s
            ry = ry + cand_v * np.sin(ryaw) * self.dt_s
            if obs_pts.shape[0] > 0:
                dx = rx[:, None] - obs_pts[None, :, 0]
                dy = ry[:, None] - obs_pts[None, :, 1]
                step_clr = np.min(np.hypot(dx, dy), axis=1) - MICRODUCK_BODY_RADIUS_M
                min_clr = np.minimum(min_clr, step_clr)

        terminal_sub_dist = np.hypot(subgoal_x - rx, subgoal_y - ry)
        terminal_goal_dist = np.hypot(gx - rx, gy - ry)
        terminal_heading_err = np.abs(np.arctan2(np.sin(subgoal_heading - ryaw), np.cos(subgoal_heading - ryaw)))

        obs_cost = np.where(
            min_clr < 0.285,
            720.0 * (0.305 - min_clr) ** 2 + 210.0,
            np.where(min_clr < 0.46, 18.0 * (0.46 - min_clr) ** 2, 0.0),
        )
        # If badly misaligned with subgoal, pivot monotonically toward subgoal before driving forward
        wrong_turn_at_zero_v = (cand_v < 0.04) & (
            (cand_w * sub_heading_err <= 0.02) | (np.abs(cand_w) < 0.50)
        )
        pivot_bonus = np.where((abs(sub_heading_err) > 0.75) & (cand_v > 0.12), 2.2, 0.0)
        stall_penalty = np.where(wrong_turn_at_zero_v & (dist_goal > 0.14), 180.0, 0.0)
        stall_penalty += np.where((cand_v < 0.04) & (abs(sub_heading_err) < 0.45) & (dist_goal > 0.14), 180.0, 0.0)
        smooth_cost = 0.18 * (cand_v - v_prev) ** 2 + 0.04 * (cand_w - w_prev) ** 2
        centripetal_cost = 0.30 * np.abs(cand_v * cand_w)
        total_cost = (
            4.2 * terminal_sub_dist
            + 0.8 * terminal_goal_dist
            + 1.15 * terminal_heading_err
            + obs_cost
            + pivot_bonus
            + stall_penalty
            + smooth_cost
            + centripetal_cost
        )

        best_idx = int(np.argmin(total_cost))
        v_cmd = float(cand_v[best_idx])
        w_cmd = float(cand_w[best_idx])

        nearest_tof_idx = int(np.argmin(tof_ranges_m))
        if float(tof_ranges_m[nearest_tof_idx]) < 0.65:
            gaze_pan = 0.55 * float(tof_angles_rad[nearest_tof_idx]) + 0.45 * heading_err
            neck_pitch_cmd = 0.12
        else:
            gaze_pan = heading_err
            neck_pitch_cmd = 0.06
        head_pan_cmd = float(np.clip(gaze_pan, -0.95, 0.95))
        return (v_cmd, w_cmd, neck_pitch_cmd, head_pan_cmd)


class MicroduckFormalSafetyShield:
    """Pre-actuation Formal Safety Shield enforcing sealed-vial, ZMP, ToF, and Bond-slosh invariants."""

    def __init__(
        self,
        com_height_m: float = 0.246,
        support_half_length_m: float = 0.048,
        support_half_width_m: float = 0.078,
        min_zmp_margin_m: float = 0.016,
        min_tof_clearance_m: float = MIN_OBSTACLE_CLEARANCE_M,
        dt_s: float = 0.10,
    ) -> None:
        self.com_height_m = com_height_m
        self.support_half_length_m = support_half_length_m
        self.support_half_width_m = support_half_width_m
        self.min_zmp_margin_m = min_zmp_margin_m
        self.min_tof_clearance_m = min_tof_clearance_m
        self.dt_s = dt_s

    def filter_action(
        self,
        intent: CourierAssayIntent,
        raw_action: tuple[float, float, float, float],
        current_vw: tuple[float, float],
        tof_angles_rad: np.ndarray,
        tof_ranges_m: np.ndarray,
        floor_friction_mu: float,
        bypass_shield: bool = False,
    ) -> SafetyShieldVerdict:
        bo, _omega1, a_slosh_cap = compute_vial_bond_number_and_slosh_mode(intent)
        min_tof = float(np.min(tof_ranges_m))

        if bypass_shield:
            zmp_m = self.compute_zmp_margin(current_vw, (raw_action[0], raw_action[1]), floor_friction_mu)
            return SafetyShieldVerdict(
                allowed_motion=True,
                halted_unsealed_vial=False,
                intervened=False,
                rule_triggered="BYPASSED_COUNTERFACTUAL",
                raw_action=raw_action,
                safe_action=raw_action,
                predicted_zmp_margin_m=zmp_m,
                min_tof_range_m=min_tof,
                bond_number=bo,
                slosh_accel_cap_mps2=a_slosh_cap,
            )

        # Invariant 1: Hermetic seal check before moving any liquid payload
        if not intent.vial_sealed and intent.vial_payload_mass_g > 0.0:
            zero_act = (0.0, 0.0, raw_action[2], raw_action[3])
            zmp_static = min(self.support_half_length_m, self.support_half_width_m)
            return SafetyShieldVerdict(
                allowed_motion=False,
                halted_unsealed_vial=True,
                intervened=True,
                rule_triggered="UNSEALED_VIAL_TRANSPORT_BLOCKED",
                raw_action=raw_action,
                safe_action=zero_act,
                predicted_zmp_margin_m=zmp_static,
                min_tof_range_m=min_tof,
                bond_number=bo,
                slosh_accel_cap_mps2=a_slosh_cap,
            )

        v_cmd, w_cmd, neck_p, head_pan = raw_action
        v_cur, _w_cur = current_vw
        intervened = False
        rule = "NOMINAL_SAFE"

        # Precompute friction/ZMP/slosh braking authority for High-Order Stopping-Distance CBF
        mu_eff = max(0.15, floor_friction_mu)
        friction_scale = min(1.0, max(0.45, mu_eff / 0.72))
        eff_half_len = self.support_half_length_m * friction_scale
        eff_half_wid = self.support_half_width_m * friction_scale
        eff_margin_x = min(self.min_zmp_margin_m, 0.55 * eff_half_len)
        eff_margin_y = min(self.min_zmp_margin_m, 0.55 * eff_half_wid)

        a_friction_max = 0.65 * mu_eff * GRAVITY_MPS2
        a_zmp_long_max = ((eff_half_len - eff_margin_x) * GRAVITY_MPS2) / self.com_height_m
        a_zmp_lat_max = ((eff_half_wid - eff_margin_y) * GRAVITY_MPS2) / self.com_height_m
        a_long_cap = min(a_slosh_cap, a_friction_max, a_zmp_long_max)
        a_lat_cap = min(a_slosh_cap, a_friction_max, a_zmp_lat_max)

        # Invariant 2: High-Order Stopping-Distance Control Barrier Function across ToF beams (>= 0.18 m)
        cos_beams = np.cos(tof_angles_rad.astype(np.float64))
        approaching = cos_beams > 0.34
        if v_cmd > 0.0 and np.any(approaching):
            d_stop = (max(0.0, v_cur) ** 2) / (2.0 * max(a_long_cap, 0.35))
            cbf_margin_m = self.min_tof_clearance_m + 0.028 + d_stop
            v_cbf_limits = np.maximum(0.0, tof_ranges_m[approaching].astype(np.float64) - cbf_margin_m) / (
                0.45 * cos_beams[approaching]
            )
            v_cbf_cap = float(np.min(v_cbf_limits))
            if v_cbf_cap < v_cmd - 1e-4:
                v_cmd = v_cbf_cap
                intervened = True
                rule = "TOF_CLEARANCE_CBF_BRAKE"
            if v_cmd < 0.03:
                closest_ang = float(tof_angles_rad[int(np.argmin(tof_ranges_m))])
                repel_w = -0.95 if closest_ang >= 0.0 else 0.95
                if w_cmd * repel_w < 0.40:
                    w_cmd = repel_w
                    intervened = True
                    rule = "TOF_CLEARANCE_CBF_PIVOT"

        dv_max = a_long_cap * self.dt_s
        if abs(v_cmd - v_cur) > dv_max:
            v_cmd = v_cur + math.copysign(dv_max, v_cmd - v_cur)
            intervened = True
            if rule == "NOMINAL_SAFE":
                rule = "SLOSH_AND_ZMP_ACCEL_CAP"

        if abs(v_cmd * w_cmd) > a_lat_cap and abs(v_cmd) > 1e-3:
            w_cmd = math.copysign(a_lat_cap / abs(v_cmd), w_cmd)
            intervened = True
            if rule == "NOMINAL_SAFE":
                rule = "ZMP_CENTRIPETAL_CAP"

        zmp_margin = self.compute_zmp_margin(current_vw, (v_cmd, w_cmd), mu_eff)
        safe_act = (float(v_cmd), float(w_cmd), float(neck_p), float(head_pan))
        return SafetyShieldVerdict(
            allowed_motion=True,
            halted_unsealed_vial=False,
            intervened=intervened,
            rule_triggered=rule,
            raw_action=raw_action,
            safe_action=safe_act,
            predicted_zmp_margin_m=zmp_margin,
            min_tof_range_m=min_tof,
            bond_number=bo,
            slosh_accel_cap_mps2=a_slosh_cap,
        )

    def compute_zmp_margin(
        self,
        current_vw: tuple[float, float],
        target_vw: tuple[float, float],
        floor_friction_mu: float,
    ) -> float:
        ax = (target_vw[0] - current_vw[0]) / max(self.dt_s, 1e-3)
        ay = target_vw[0] * target_vw[1]
        zmp_x = abs((self.com_height_m / GRAVITY_MPS2) * ax)
        zmp_y = abs((self.com_height_m / GRAVITY_MPS2) * ay)
        friction_scale = min(1.0, max(0.45, floor_friction_mu / 0.72))
        margin_x = self.support_half_length_m * friction_scale - zmp_x
        margin_y = self.support_half_width_m * friction_scale - zmp_y
        return float(min(margin_x, margin_y))


class PinholeRGBDRenderer:
    """Vectorized 64x64 analytical raycaster for RGB, metric depth, semantics, 2D bboxes, and 6D poses."""

    def __init__(self, width: int = 64, height: int = 64, hfov_deg: float = 64.0) -> None:
        self.width = width
        self.height = height
        self.fx = 0.5 * width / math.tan(0.5 * math.radians(hfov_deg))
        self.fy = self.fx
        self.cx = 0.5 * (width - 1)
        self.cy = 0.5 * (height - 1)

        uu, vv = np.meshgrid(
            np.arange(width, dtype=np.float64),
            np.arange(height, dtype=np.float64),
            indexing="xy",
        )
        # Camera link local axes: +X forward, -Y pixel-right (so +Y left), -Z pixel-down (so +Z up)
        cam_x = np.ones_like(uu)
        cam_y = -(uu - self.cx) / self.fx
        cam_z = -(vv - self.cy) / self.fy
        dirs = np.stack([cam_x, cam_y, cam_z], axis=-1).reshape(-1, 3)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        self._local_ray_dirs = dirs / norms
        self._forward_cos = (dirs[:, 0] / norms[:, 0]).astype(np.float64)

    def intrinsics_dict(self) -> dict[str, float]:
        return {
            "width": float(self.width),
            "height": float(self.height),
            "fx": round(self.fx, 4),
            "fy": round(self.fy, 4),
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
        }

    def render(
        self,
        cam_world_tf: np.ndarray,
        scene: WetLabScene,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
        origin = cam_world_tf[:3, 3].astype(np.float64)
        rot_wc = cam_world_tf[:3, :3].astype(np.float64)
        dirs_w = self._local_ray_dirs @ rot_wc.T  # (N, 3)
        n_rays = dirs_w.shape[0]

        best_t = np.full(n_rays, 12.0, dtype=np.float64)
        sem_flat = np.zeros(n_rays, dtype=np.int32)
        inst_flat = np.full(n_rays, -1, dtype=np.int32)
        albedo_flat = np.tile(np.array([0.14, 0.17, 0.22], dtype=np.float64), (n_rays, 1))
        normals_flat = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_rays, 1))

        # 1. Floor plane z = 0 intersection (plus tile grid modulation)
        dz = dirs_w[:, 2]
        floor_mask = dz < -1e-6
        if np.any(floor_mask):
            t_floor = -origin[2] / dz[floor_mask]
            valid_f = (t_floor > 0.04) & (t_floor < best_t[floor_mask])
            f_indices = np.flatnonzero(floor_mask)[valid_f]
            tf_vals = t_floor[valid_f]
            hit_xy = origin[:2] + tf_vals[:, None] * dirs_w[f_indices, :2]
            in_bounds = (np.abs(hit_xy[:, 0]) <= 2.40) & (np.abs(hit_xy[:, 1]) <= 1.80)
            f_indices = f_indices[in_bounds]
            tf_vals = tf_vals[in_bounds]
            hit_xy = hit_xy[in_bounds]

            best_t[f_indices] = tf_vals
            sem_flat[f_indices] = 1
            inst_flat[f_indices] = 0
            checker = ((np.floor(hit_xy[:, 0] * 2.5) + np.floor(hit_xy[:, 1] * 2.5)) % 2 == 0).astype(np.float64)
            base_col = np.array(scene.prims[0].spec.pbr_albedo_rgb, dtype=np.float64)
            albedo_flat[f_indices] = base_col[None, :] * (0.93 + 0.07 * checker[:, None])
            normals_flat[f_indices] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # 2. All placed non-floor SimReady prims (boxes & cylinders)
        for p_idx, placed in enumerate(scene.prims[1:], start=1):
            spec = placed.spec
            px, py, pz = placed.position_xyz_m
            c_rot = math.cos(-placed.yaw_rad)
            s_rot = math.sin(-placed.yaw_rad)
            rot_lp = np.array([[c_rot, -s_rot, 0.0], [s_rot, c_rot, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ro = rot_lp @ (origin - np.array([px, py, pz], dtype=np.float64))
            rd = dirs_w @ rot_lp.T

            if spec.geometry_type == "box":
                half = 0.5 * np.asarray(spec.dimensions_m, dtype=np.float64)
                inv_d = np.where(np.abs(rd) > 1e-12, 1.0 / np.where(np.abs(rd) > 1e-12, rd, 1.0), 1e12)
                t1 = (-half[None, :] - ro[None, :]) * inv_d
                t2 = (half[None, :] - ro[None, :]) * inv_d
                tmin_axes = np.minimum(t1, t2)
                tmax_axes = np.maximum(t1, t2)
                t_enter = np.max(tmin_axes, axis=1)
                t_exit = np.min(tmax_axes, axis=1)
                hit_mask = (t_exit >= np.maximum(t_enter, 0.04)) & (t_enter < best_t)
                if not np.any(hit_mask):
                    continue
                t_hit = np.where(t_enter > 0.04, t_enter, t_exit)
                upd = hit_mask & (t_hit > 0.04) & (t_hit < best_t)
                if not np.any(upd):
                    continue
                idx_u = np.flatnonzero(upd)
                best_t[idx_u] = t_hit[idx_u]
                sem_flat[idx_u] = spec.semantic_id
                inst_flat[idx_u] = p_idx
                albedo_flat[idx_u] = np.asarray(spec.pbr_albedo_rgb, dtype=np.float64)

                hit_local = ro[None, :] + t_hit[idx_u, None] * rd[idx_u]
                rel = np.abs(hit_local) / np.maximum(half[None, :], 1e-6)
                face_axis = np.argmax(rel, axis=1)
                local_n = np.zeros_like(hit_local)
                local_n[np.arange(idx_u.size), face_axis] = np.sign(hit_local[np.arange(idx_u.size), face_axis])
                normals_flat[idx_u] = local_n @ rot_lp
            else:
                rad, height = spec.dimensions_m
                hz = 0.5 * height
                a_c = rd[:, 0] ** 2 + rd[:, 1] ** 2
                b_c = ro[0] * rd[:, 0] + ro[1] * rd[:, 1]
                c_c = ro[0] ** 2 + ro[1] ** 2 - rad * rad
                disc = b_c * b_c - a_c * c_c

                t_cand = np.full(n_rays, 1e9, dtype=np.float64)
                n_cand = np.zeros((n_rays, 3), dtype=np.float64)

                valid_side = (a_c > 1e-12) & (disc >= 0.0)
                if np.any(valid_side):
                    s_idx = np.flatnonzero(valid_side)
                    t_s = (-b_c[s_idx] - np.sqrt(disc[s_idx])) / a_c[s_idx]
                    z_s = ro[2] + t_s * rd[s_idx, 2]
                    good_s = (t_s > 0.04) & (np.abs(z_s) <= hz)
                    s_idx = s_idx[good_s]
                    t_s = t_s[good_s]
                    t_cand[s_idx] = t_s
                    hx_s = (ro[0] + t_s * rd[s_idx, 0]) / max(rad, 1e-6)
                    hy_s = (ro[1] + t_s * rd[s_idx, 1]) / max(rad, 1e-6)
                    n_cand[s_idx] = np.stack([hx_s, hy_s, np.zeros_like(hx_s)], axis=-1)

                # Top and bottom cylinder caps
                valid_cap = np.abs(rd[:, 2]) > 1e-12
                if np.any(valid_cap):
                    c_idx = np.flatnonzero(valid_cap)
                    for cap_z, nz_sign in ((hz, 1.0), (-hz, -1.0)):
                        t_cap = (cap_z - ro[2]) / rd[c_idx, 2]
                        cx_hit = ro[0] + t_cap * rd[c_idx, 0]
                        cy_hit = ro[1] + t_cap * rd[c_idx, 1]
                        good_c = (t_cap > 0.04) & (t_cap < t_cand[c_idx]) & ((cx_hit ** 2 + cy_hit ** 2) <= rad * rad)
                        g_idx = c_idx[good_c]
                        t_cand[g_idx] = t_cap[good_c]
                        n_cand[g_idx] = np.array([0.0, 0.0, nz_sign], dtype=np.float64)

                upd = t_cand < best_t
                if np.any(upd):
                    idx_u = np.flatnonzero(upd)
                    best_t[idx_u] = t_cand[idx_u]
                    sem_flat[idx_u] = spec.semantic_id
                    inst_flat[idx_u] = p_idx
                    albedo_flat[idx_u] = np.asarray(spec.pbr_albedo_rgb, dtype=np.float64)
                    normals_flat[idx_u] = n_cand[idx_u] @ rot_lp

        # Shading with domain-randomized key + ambient dome lighting
        light_dir = np.array([-0.42, 0.34, 0.84], dtype=np.float64)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.clip(normals_flat @ light_dir, 0.0, 1.0)
        lux_gain = float(np.clip(scene.config.lighting_intensity_lux / 750.0, 0.42, 1.48))
        tint = np.asarray(_kelvin_to_rgb(scene.config.lighting_color_temp_k), dtype=np.float64)
        illum = lux_gain * (0.36 + 0.68 * ndotl)[:, None] * tint[None, :]
        atten = np.exp(-0.045 * best_t)[:, None]
        rgb_float = np.clip(albedo_flat * illum * atten, 0.0, 1.0)
        rgb_img = (rgb_float.reshape(self.height, self.width, 3) * 255.0).astype(np.uint8)

        depth_z = np.clip(best_t * self._forward_cos, 0.04, 12.0).astype(np.float32)
        depth_img = depth_z.reshape(self.height, self.width)
        sem_img = sem_flat.reshape(self.height, self.width)
        inst_img = inst_flat.reshape(self.height, self.width)

        # Extract tight 2D COCO bounding boxes & camera-frame 6D poses for visible non-floor objects
        rot_cw = rot_wc.T
        bboxes: list[dict[str, Any]] = []
        poses_6d: list[dict[str, Any]] = []

        for p_idx in range(1, len(scene.prims)):
            ys, xs = np.nonzero(inst_img == p_idx)
            if xs.size < 2:
                continue
            placed = scene.prims[p_idx]
            x_min = int(np.min(xs))
            y_min = int(np.min(ys))
            x_max = int(np.max(xs))
            y_max = int(np.max(ys))
            w_box = int(x_max - x_min + 1)
            h_box = int(y_max - y_min + 1)
            bboxes.append(
                {
                    "prim_name": placed.prim_name,
                    "asset_id": placed.spec.asset_id,
                    "semantic_id": placed.spec.semantic_id,
                    "semantic_class": placed.spec.semantic_class,
                    "bbox_xywh": [x_min, y_min, w_box, h_box],
                    "area_px": int(xs.size),
                }
            )

            pos_w = np.asarray(placed.position_xyz_m, dtype=np.float64)
            rot_wo = _rpy_to_matrix((0.0, 0.0, placed.yaw_rad))
            pos_c = rot_cw @ (pos_w - origin)
            rot_co = rot_cw @ rot_wo
            quat_c = _matrix_to_quat_wxyz(rot_co)
            quat_w = _matrix_to_quat_wxyz(rot_wo)
            poses_6d.append(
                {
                    "prim_name": placed.prim_name,
                    "asset_id": placed.spec.asset_id,
                    "semantic_id": placed.spec.semantic_id,
                    "semantic_class": placed.spec.semantic_class,
                    "position_cam_m": [round(float(v), 5) for v in pos_c],
                    "quaternion_cam_wxyz": [round(float(v), 6) for v in quat_c],
                    "position_world_m": [round(float(v), 5) for v in pos_w],
                    "quaternion_world_wxyz": [round(float(v), 6) for v in quat_w],
                    "dimensions_m": [round(float(v), 5) for v in placed.spec.dimensions_m],
                    "visible_pixels": int(xs.size),
                }
            )

        return rgb_img, depth_img, sem_img, tuple(bboxes), tuple(poses_6d)


class MicroduckAutoLabSIL:
    """Full Stack-in-the-Loop (SIL) Virtual World Runner for Auto-Lab + 14-DoF Microduck."""

    def __init__(
        self,
        urdf_model: URDFModel | None = None,
        dt_control_s: float = 0.10,
        physics_substeps: int = 20,
    ) -> None:
        self.urdf_model = urdf_model or parse_urdf_file()
        self.dt_control_s = dt_control_s
        self.physics_substeps = physics_substeps
        self.policy = LatentWorldModelMPCPolicy(horizon_steps=12, dt_s=dt_control_s)
        self.safety_shield = MicroduckFormalSafetyShield(dt_s=dt_control_s)
        self.renderer = PinholeRGBDRenderer(width=64, height=64, hfov_deg=64.0)
        self._joint_limits = {
            j.name: (j.lower_rad, j.upper_rad) for j in self.urdf_model.actuated_joints
        }

    def _synthesize_biped_joints(
        self,
        gait_phase_rad: float,
        v_mps: float,
        omega_rps: float,
        neck_pitch_cmd: float,
        head_pan_cmd: float,
    ) -> np.ndarray:
        """Procedural 14-DoF bipedal walking & active-gaze inverse kinematics clamped to URDF limits."""
        stride_amp = min(0.32, 0.85 * abs(v_mps))
        turn_amp = min(0.18, 0.14 * omega_rps)
        sway_roll = 0.08 * math.sin(gait_phase_rad) * min(1.0, abs(v_mps) / 0.12)

        l_swing = math.sin(gait_phase_rad)
        r_swing = math.sin(gait_phase_rad + math.pi)

        targets = dict(DEFAULT_STANDING_JOINT_TARGETS_RAD)
        targets["left_hip_yaw"] = turn_amp * max(0.0, l_swing)
        targets["right_hip_yaw"] = turn_amp * max(0.0, r_swing)
        targets["left_hip_roll"] = sway_roll
        targets["right_hip_roll"] = sway_roll

        targets["left_hip_pitch"] = -0.22 - stride_amp * l_swing
        targets["left_knee_pitch"] = 0.44 + 0.34 * max(0.0, l_swing) * min(1.0, abs(v_mps) / 0.10)
        targets["left_ankle_pitch"] = -(targets["left_hip_pitch"] + targets["left_knee_pitch"])

        targets["right_hip_pitch"] = -0.22 - stride_amp * r_swing
        targets["right_knee_pitch"] = 0.44 + 0.34 * max(0.0, r_swing) * min(1.0, abs(v_mps) / 0.10)
        targets["right_ankle_pitch"] = -(targets["right_hip_pitch"] + targets["right_knee_pitch"])

        targets["neck_pitch"] = neck_pitch_cmd
        targets["head_pan"] = head_pan_cmd
        targets["head_tilt"] = 0.10 - 0.35 * neck_pitch_cmd
        targets["beak_yaw"] = 0.04 * math.sin(0.5 * gait_phase_rad)

        q_arr = np.zeros(len(REQUIRED_MICRODUCK_REVOLUTE_JOINTS), dtype=np.float32)
        for idx, jname in enumerate(REQUIRED_MICRODUCK_REVOLUTE_JOINTS):
            lo, hi = self._joint_limits[jname]
            q_arr[idx] = float(np.clip(targets[jname], lo, hi))
        return q_arr

    def run_episode(
        self,
        intent: CourierAssayIntent | None = None,
        scene: WetLabScene | None = None,
        episode_id: str = "ep_000",
        seed: int = 42,
        camera_jitter: CameraExtrinsicsJitter | None = None,
        bypass_safety_shield: bool = False,
        forced_open_loop_speed_mps: float | None = None,
    ) -> SILEpisodeResult:
        """Execute one closed-loop Microduck courier episode in the SimReady Wet-Lab Virtual World."""
        active_intent = intent or CourierAssayIntent()
        active_scene = scene or compose_simready_wetlab_scene(WetLabArenaConfig(seed=seed))
        jitter = camera_jitter or CameraExtrinsicsJitter()
        rng = np.random.default_rng(seed + 101)
        self.policy.reset()

        start_xy = (
            active_scene.station_a_dock_xy_m
            if active_intent.source_station == "Station_A"
            else active_scene.station_b_dock_xy_m
        )
        goal_xy = (
            active_scene.station_b_dock_xy_m
            if active_intent.target_station == "Station_B"
            else active_scene.station_a_dock_xy_m
        )

        x = float(start_xy[0])
        y = float(start_xy[1])
        yaw = math.atan2(goal_xy[1] - y, goal_xy[0] - x)
        v_cur = 0.0
        w_cur = 0.0
        gait_phase = 0.0
        gait_freq_hz = 2.35

        # 2nd-order cylindrical Bessel liquid slosh state (wall wave displacement m, velocity m/s)
        bo, omega_1, _a_cap = compute_vial_bond_number_and_slosh_mode(active_intent)
        zeta_slosh = 0.11 if active_intent.vial_sealed else 0.032
        h_headspace = max(1e-4, active_intent.vial_height_m * (1.0 - active_intent.vial_fill_fraction))
        bessel_modal_gain = (2.0 / ((BESSEL_XI_11 * BESSEL_XI_11 - 1.0) * (1.0 + 1.0 / max(bo, 0.25)))) * (
            active_intent.vial_inner_radius_m / GRAVITY_MPS2
        )
        slosh_eta = 0.0
        slosh_eta_dot = 0.0
        payload_kg = max(0.0, active_intent.vial_payload_mass_g) * 1e-3

        q_prev = self._synthesize_biped_joints(0.0, 0.0, 0.0, 0.05, 0.0)
        max_steps = max(1, int(round(active_intent.max_transit_time_s / self.dt_control_s)))
        dt_sub = self.dt_control_s / self.physics_substeps

        frames: list[SILFrameObservation] = []
        min_obs_clearance = float("inf")
        min_tof_seen = float("inf")
        min_zmp_seen = float("inf")
        max_slosh_e = 0.0
        max_slosh_w = 0.0
        any_spill = False
        any_tip = False
        shield_interventions = 0
        halted_by_shield = False
        halt_reason = ""
        reached_dock = False

        jitter_tf = _se3(jitter.delta_xyz_m, _rpy_to_matrix(jitter.delta_rpy_rad))

        for step_idx in range(max_steps):
            t_now = step_idx * self.dt_control_s
            tof_angs, tof_ranges = cast_tof_fan_2d(x, y, yaw, active_scene)
            mu_local = active_scene.friction_at_xy(x, y)

            if forced_open_loop_speed_mps is not None:
                heading_to_goal = _wrap_angle(math.atan2(goal_xy[1] - y, goal_xy[0] - x) - yaw)
                raw_act = (forced_open_loop_speed_mps, float(np.clip(1.6 * heading_to_goal, -1.3, 1.3)), 0.05, 0.0)
            else:
                raw_act = self.policy.plan_action((x, y, yaw), (v_cur, w_cur), goal_xy, tof_angs, tof_ranges)

            verdict = self.safety_shield.filter_action(
                active_intent,
                raw_act,
                (v_cur, w_cur),
                tof_angs,
                tof_ranges,
                mu_local,
                bypass_shield=bypass_safety_shield,
            )
            if verdict.intervened:
                shield_interventions += 1

            v_target, w_target, neck_p, head_pan = verdict.safe_action
            ax_cmd = (v_target - v_cur) / self.dt_control_s
            ay_cmd = v_target * w_target

            # Sub-stepped 3D LIPM-biped + Bessel slosh physics integration
            for _ in range(self.physics_substeps):
                v_cur += ax_cmd * dt_sub
                w_cur = w_target
                yaw = _wrap_angle(yaw + w_cur * dt_sub)
                x += v_cur * math.cos(yaw) * dt_sub
                y += v_cur * math.sin(yaw) * dt_sub
                if abs(v_cur) > 0.01 or abs(w_cur) > 0.05:
                    gait_phase += 2.0 * math.pi * gait_freq_hz * dt_sub

                # Step-cadence harmonic acceleration adds vertical/lateral slosh excitation
                gait_harmonic_a = 2.4 * (v_cur / 0.35) ** 2 * math.sin(2.0 * gait_phase)
                a_horiz_signed = ax_cmd + 0.85 * ay_cmd + gait_harmonic_a
                forcing = (omega_1 * omega_1) * bessel_modal_gain * a_horiz_signed
                slosh_ddot = forcing - 2.0 * zeta_slosh * omega_1 * slosh_eta_dot - (omega_1 * omega_1) * slosh_eta
                slosh_eta_dot += slosh_ddot * dt_sub
                slosh_eta += slosh_eta_dot * dt_sub

            slosh_wave = abs(slosh_eta)
            slosh_energy_j = 0.5 * payload_kg * (slosh_eta_dot ** 2 + (omega_1 * slosh_eta) ** 2)
            slosh_energy_mj = 1e3 * slosh_energy_j

            # Open unsealed vial splashes droplets over rim above capillary meniscus threshold
            spill_step = (not active_intent.vial_sealed) and (slosh_wave > 0.24 * h_headspace)
            zmp_margin = verdict.predicted_zmp_margin_m
            tip_step = zmp_margin <= 0.0

            obs_clearance = compute_robot_obstacle_clearance(x, y, active_scene)
            tof_angs, tof_ranges = cast_tof_fan_2d(x, y, yaw, active_scene)
            min_tof_step = float(np.min(tof_ranges))

            q_curr = self._synthesize_biped_joints(gait_phase, v_cur, w_cur, neck_p, head_pan)
            qd_curr = ((q_curr - q_prev) / self.dt_control_s).astype(np.float32)
            q_prev = q_curr

            # Torso 3D pose & 6-axis IMU synthesis
            body_roll = 0.05 * math.sin(gait_phase) * min(1.0, abs(v_cur) / 0.15)
            body_pitch = 0.03 * ax_cmd
            base_rot = _rpy_to_matrix((body_roll, body_pitch, yaw))
            base_tf = _se3((x, y, 0.246), base_rot)

            a_world = np.array(
                [
                    ax_cmd * math.cos(yaw) - ay_cmd * math.sin(yaw),
                    ax_cmd * math.sin(yaw) + ay_cmd * math.cos(yaw),
                    GRAVITY_MPS2,
                ],
                dtype=np.float64,
            )
            imu_acc = (base_rot.T @ a_world + rng.normal(0.0, 0.018, size=3)).astype(np.float32)
            imu_gyr = np.array(
                [
                    0.25 * math.cos(gait_phase) * abs(v_cur),
                    0.12 * ax_cmd,
                    w_cur,
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, 0.004, size=3)
            imu_gyr_f32 = imu_gyr.astype(np.float32)

            # Exact FK camera world transform + extrinsics jitter -> 64x64 RGB-D + semantics + bboxes + 6D poses
            q_dict = {jname: float(q_curr[i]) for i, jname in enumerate(REQUIRED_MICRODUCK_REVOLUTE_JOINTS)}
            fk_world = compute_forward_kinematics(self.urdf_model, q_dict, base_transform=base_tf)
            cam_tf = fk_world["head_rgbd_tof_camera"] @ jitter_tf
            rgb, depth_m, sem_mask, bboxes, poses_6d = self.renderer.render(cam_tf, active_scene)

            min_obs_clearance = min(min_obs_clearance, obs_clearance)
            min_tof_seen = min(min_tof_seen, min_tof_step)
            min_zmp_seen = min(min_zmp_seen, zmp_margin)
            max_slosh_e = max(max_slosh_e, slosh_energy_mj)
            max_slosh_w = max(max_slosh_w, slosh_wave)
            any_spill = any_spill or spill_step
            any_tip = any_tip or tip_step

            frames.append(
                SILFrameObservation(
                    step_index=step_idx,
                    timestamp_s=round(t_now + self.dt_control_s, 4),
                    base_xy_yaw=(round(x, 5), round(y, 5), round(yaw, 5)),
                    base_velocity_vw=(round(v_cur, 5), round(w_cur, 5)),
                    joint_positions_rad=q_curr,
                    joint_velocities_rps=qd_curr,
                    imu_accel_mps2=imu_acc,
                    imu_gyro_rps=imu_gyr_f32,
                    tof_angles_rad=tof_angs,
                    tof_ranges_m=tof_ranges,
                    rgb=rgb,
                    depth_m=depth_m,
                    semantic_mask=sem_mask,
                    bboxes_2d_tight=bboxes,
                    poses_6d=poses_6d,
                    zmp_margin_m=zmp_margin,
                    obstacle_clearance_m=obs_clearance,
                    floor_friction_mu=mu_local,
                    slosh_wave_height_m=slosh_wave,
                    slosh_energy_mj=slosh_energy_mj,
                    spill_occurred=spill_step,
                    tipped_over=tip_step,
                    shield_verdict=verdict,
                )
            )

            if verdict.halted_unsealed_vial:
                halted_by_shield = True
                halt_reason = verdict.rule_triggered
                break

            dock_dist = math.hypot(goal_xy[0] - x, goal_xy[1] - y)
            if dock_dist <= active_intent.dock_tolerance_m:
                reached_dock = True
                break

        final_dist = math.hypot(goal_xy[0] - x, goal_xy[1] - y)
        elapsed_s = len(frames) * self.dt_control_s
        return SILEpisodeResult(
            episode_id=episode_id,
            seed=seed,
            intent=active_intent,
            reached_target_dock=reached_dock,
            halted_by_safety_shield=halted_by_shield,
            halt_reason=halt_reason,
            final_dock_distance_m=final_dist,
            transit_time_s=elapsed_s,
            min_obstacle_clearance_m=min_obs_clearance,
            min_tof_range_m=min_tof_seen,
            min_zmp_margin_m=min_zmp_seen,
            max_slosh_energy_mj=max_slosh_e,
            max_slosh_wave_m=max_slosh_w,
            spill_occurred=any_spill,
            tipped_over=any_tip,
            shield_interventions=shield_interventions,
            frames=tuple(frames),
        )


@dataclass(frozen=True)
class ReplicatorDatasetSummary:
    """Summary manifest returned after generating a synthetic Replicator / COCO / LeRobot dataset."""

    output_dir: Path
    num_episodes: int
    total_frames: int
    total_coco_annotations: int
    total_6d_pose_records: int
    all_episodes_safe_and_docked: bool
    manifest_path: Path
    coco_json_path: Path
    poses_6d_jsonl_path: Path
    lerobot_jsonl_path: Path
    episode_npz_paths: tuple[Path, ...]


class SyntheticReplicatorWriter:
    """Domain-Randomized Isaac Replicator / MS-COCO + LeRobot Synthetic Dataset Generator."""

    def __init__(
        self,
        output_dir: str | Path,
        sil_runner: MicroduckAutoLabSIL | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.sil = sil_runner or MicroduckAutoLabSIL()

    def generate_dataset(
        self,
        num_episodes: int = 3,
        base_seed: int = 2026,
        frame_stride: int = 2,
    ) -> ReplicatorDatasetSummary:
        """Run domain-randomized SIL episodes and export COCO, 6D pose, LeRobot, and `.npz` tensors."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        tensors_dir = self.output_dir / "tensors"
        tensors_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(base_seed)
        sample_scene = compose_simready_wetlab_scene(WetLabArenaConfig(seed=base_seed))
        sem_map = sample_scene.semantic_class_map()

        coco_categories = [
            {"id": int(cid), "name": cname, "supercategory": "simready_wetlab"}
            for cid, cname in sorted(sem_map.items())
            if cid > 1
        ]
        coco_images: list[dict[str, Any]] = []
        coco_annotations: list[dict[str, Any]] = []
        pose_lines: list[str] = []
        lerobot_lines: list[str] = []
        episode_summaries: list[dict[str, Any]] = []
        domain_rand_records: list[dict[str, Any]] = []
        npz_paths: list[Path] = []

        image_id = 1
        ann_id = 1
        total_exported_frames = 0
        all_ok = True

        for ep_idx in range(num_episodes):
            ep_seed = int(base_seed + ep_idx * 37)
            mu_floor = float(rng.uniform(0.45, 0.95))
            lux = float(rng.uniform(380.0, 1120.0))
            kelvin = float(rng.uniform(3900.0, 6400.0))
            payload_g = float(rng.uniform(0.0, 15.0))
            n_cones = int(rng.integers(1, 3))
            cam_jitter = CameraExtrinsicsJitter(
                delta_xyz_m=(
                    float(rng.uniform(-0.0018, 0.0018)),
                    float(rng.uniform(-0.0018, 0.0018)),
                    float(rng.uniform(-0.0015, 0.0015)),
                ),
                delta_rpy_rad=(
                    float(rng.uniform(-0.018, 0.018)),
                    float(rng.uniform(-0.018, 0.018)),
                    float(rng.uniform(-0.020, 0.020)),
                ),
            )

            arena_cfg = WetLabArenaConfig(
                seed=ep_seed,
                floor_friction_mu=mu_floor,
                lighting_intensity_lux=lux,
                lighting_color_temp_k=kelvin,
                num_safety_cones=n_cones,
                num_reagent_carts=1,
                include_spill_hazard=True,
            )
            scene = compose_simready_wetlab_scene(arena_cfg)
            intent = CourierAssayIntent(
                intent_id=f"courier_raman_ep_{ep_idx:03d}",
                vial_sealed=True,
                vial_payload_mass_g=payload_g,
            )
            ep_id = f"episode_{ep_idx:03d}"
            ep_res = self.sil.run_episode(
                intent=intent,
                scene=scene,
                episode_id=ep_id,
                seed=ep_seed,
                camera_jitter=cam_jitter,
            )
            all_ok = all_ok and ep_res.reached_target_dock and ep_res.safety_invariants_satisfied
            episode_summaries.append(ep_res.summary_dict())
            domain_rand_records.append(
                {
                    "episode_id": ep_id,
                    "seed": ep_seed,
                    "floor_friction_mu": round(mu_floor, 4),
                    "lighting_intensity_lux": round(lux, 2),
                    "lighting_color_temp_k": round(kelvin, 1),
                    "vial_payload_mass_g": round(payload_g, 3),
                    "num_safety_cones": n_cones,
                    "camera_jitter_xyz_m": [round(v, 6) for v in cam_jitter.delta_xyz_m],
                    "camera_jitter_rpy_rad": [round(v, 6) for v in cam_jitter.delta_rpy_rad],
                }
            )

            sampled_frames = ep_res.frames[:: max(1, frame_stride)]
            if ep_res.frames and sampled_frames[-1].step_index != ep_res.frames[-1].step_index:
                sampled_frames = (*sampled_frames, ep_res.frames[-1])

            npz_rel = f"tensors/{ep_id}.npz"
            npz_path = self.output_dir / npz_rel
            np.savez_compressed(
                npz_path,
                rgb=np.stack([f.rgb for f in sampled_frames], axis=0),
                depth_m=np.stack([f.depth_m for f in sampled_frames], axis=0),
                semantic_mask=np.stack([f.semantic_mask for f in sampled_frames], axis=0),
                imu_accel_mps2=np.stack([f.imu_accel_mps2 for f in sampled_frames], axis=0),
                imu_gyro_rps=np.stack([f.imu_gyro_rps for f in sampled_frames], axis=0),
                tof_ranges_m=np.stack([f.tof_ranges_m for f in sampled_frames], axis=0),
                joint_positions_rad=np.stack([f.joint_positions_rad for f in sampled_frames], axis=0),
                joint_velocities_rps=np.stack([f.joint_velocities_rps for f in sampled_frames], axis=0),
                actions=np.asarray([f.shield_verdict.safe_action for f in sampled_frames], dtype=np.float32),
                slosh_energy_mj=np.asarray([f.slosh_energy_mj for f in sampled_frames], dtype=np.float32),
            )
            npz_paths.append(npz_path)

            intrinsics = self.sil.renderer.intrinsics_dict()
            for local_f_idx, frame in enumerate(sampled_frames):
                total_exported_frames += 1
                img_file_ref = f"{npz_rel}#frame={local_f_idx}"
                coco_images.append(
                    {
                        "id": image_id,
                        "episode_id": ep_id,
                        "frame_index": local_f_idx,
                        "step_index": frame.step_index,
                        "file_name": img_file_ref,
                        "width": 64,
                        "height": 64,
                    }
                )
                for box in frame.bboxes_2d_tight:
                    if box["semantic_id"] <= 1:
                        continue
                    coco_annotations.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": int(box["semantic_id"]),
                            "category_name": box["semantic_class"],
                            "prim_name": box["prim_name"],
                            "bbox": box["bbox_xywh"],
                            "area": box["area_px"],
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1

                pose_lines.append(
                    json.dumps(
                        {
                            "image_id": image_id,
                            "episode_id": ep_id,
                            "frame_index": local_f_idx,
                            "timestamp_s": frame.timestamp_s,
                            "camera_intrinsics": intrinsics,
                            "objects": list(frame.poses_6d),
                        }
                    )
                )

                obs_state = (
                    [float(v) for v in frame.joint_positions_rad]
                    + [float(v) for v in frame.imu_accel_mps2]
                    + [float(v) for v in frame.imu_gyro_rps]
                    + [float(v) for v in frame.tof_ranges_m]
                    + [round(payload_g, 4), round(frame.floor_friction_mu, 4)]
                )
                is_last = local_f_idx == (len(sampled_frames) - 1)
                reward = 1.0 if (is_last and ep_res.reached_target_dock and ep_res.safety_invariants_satisfied) else 0.0
                lerobot_lines.append(
                    json.dumps(
                        {
                            "episode_index": ep_idx,
                            "frame_index": local_f_idx,
                            "timestamp_s": frame.timestamp_s,
                            "task": f"Transport sealed assay vial from {intent.source_station} to {intent.target_station}",
                            "observation.state": [round(val, 5) for val in obs_state],
                            "action": [round(val, 5) for val in frame.shield_verdict.safe_action],
                            "next.reward": reward,
                            "next.done": is_last,
                            "tensor_ref": img_file_ref,
                        }
                    )
                )
                image_id += 1

        coco_path = self.output_dir / "bbox_2d_tight_coco.json"
        coco_path.write_text(
            json.dumps(
                {
                    "info": {
                        "description": "Auto-Lab Microduck SimReady Wet-Lab Replicator Synthetic Dataset",
                        "version": "1.0",
                    },
                    "images": coco_images,
                    "annotations": coco_annotations,
                    "categories": coco_categories,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        poses_path = self.output_dir / "poses_6d.jsonl"
        poses_path.write_text("\n".join(pose_lines) + ("\n" if pose_lines else ""), encoding="utf-8")

        lerobot_path = self.output_dir / "lerobot_episodes.jsonl"
        lerobot_path.write_text("\n".join(lerobot_lines) + ("\n" if lerobot_lines else ""), encoding="utf-8")

        manifest_path = self.output_dir / "manifest.json"
        manifest_payload = {
            "schema": "autolab.isaac_replicator_synthetic.v1",
            "robot": "microduck_autolab_14dof",
            "resolution_hwc": [64, 64, 3],
            "num_episodes": num_episodes,
            "total_exported_frames": total_exported_frames,
            "total_coco_2d_bboxes": len(coco_annotations),
            "total_6d_pose_frames": len(pose_lines),
            "all_episodes_safe_and_docked": all_ok,
            "domain_randomization_ranges": {
                "floor_friction_mu": [0.45, 0.95],
                "lighting_intensity_lux": [380.0, 1120.0],
                "lighting_color_temp_k": [3900.0, 6400.0],
                "vial_payload_mass_g": [0.0, 15.0],
                "camera_extrinsics_jitter_mm_deg": [1.8, 1.15],
            },
            "semantic_id_to_class": {str(k): v for k, v in sorted(sem_map.items())},
            "domain_randomization_samples": domain_rand_records,
            "episodes": episode_summaries,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        return ReplicatorDatasetSummary(
            output_dir=self.output_dir,
            num_episodes=num_episodes,
            total_frames=total_exported_frames,
            total_coco_annotations=len(coco_annotations),
            total_6d_pose_records=len(pose_lines),
            all_episodes_safe_and_docked=all_ok,
            manifest_path=manifest_path,
            coco_json_path=coco_path,
            poses_6d_jsonl_path=poses_path,
            lerobot_jsonl_path=lerobot_path,
            episode_npz_paths=tuple(npz_paths),
        )
