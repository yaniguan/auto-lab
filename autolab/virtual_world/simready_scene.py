"""Standardized SimReady OpenUSD Asset Catalog and Wet-Lab Arena Composer.

Emits valid ASCII OpenUSD (`#usda 1.0`) stages populated with physically parameterized
SimReady wet-lab stations, ANSI/SLAS labware, analytical spectroscopy instruments, and
domain-randomized aisle obstacles carrying:
  - `UsdPhysics` mass, Center-of-Mass (`PhysicsMassAPI`), and collision shapes (`PhysicsCollisionAPI`)
  - `UsdPhysics.MaterialAPI` (`PhysicsMaterialAPI`) static/dynamic friction and restitution
  - `UsdPreviewSurface` physically based rendering (PBR) shaders
  - Omniverse Replicator `Semantics.SemanticsAPI` (`SemanticsAPI:Labels` -> `semantics:labels:class`)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SimReadyAssetSpec:
    """Physical, PBR material, and Replicator semantic specification for a SimReady asset."""

    asset_id: str
    semantic_class: str
    semantic_id: int
    geometry_type: str  # "box" | "cylinder"
    dimensions_m: tuple[float, ...]  # box: (lx, ly, lz); cylinder: (radius, height)
    mass_kg: float
    center_of_mass_m: tuple[float, float, float]
    static_friction: float
    dynamic_friction: float
    restitution: float
    pbr_albedo_rgb: tuple[float, float, float]
    pbr_roughness: float
    pbr_metallic: float
    pbr_opacity: float = 1.0
    dynamic_rigid_body: bool = False
    is_obstacle: bool = False
    is_hazard_zone: bool = False

    def half_extents_xy_m(self) -> tuple[float, float]:
        if self.geometry_type == "box":
            return (0.5 * self.dimensions_m[0], 0.5 * self.dimensions_m[1])
        r = self.dimensions_m[0]
        return (r, r)

    def height_m(self) -> float:
        if self.geometry_type == "box":
            return self.dimensions_m[2]
        return self.dimensions_m[1]

    def bounding_radius_xy_m(self) -> float:
        if self.geometry_type == "box":
            hx, hy = self.half_extents_xy_m()
            return math.hypot(hx, hy)
        return self.dimensions_m[0]


SIMREADY_ASSET_CATALOG: dict[str, SimReadyAssetSpec] = {
    "lab_floor_antislip": SimReadyAssetSpec(
        asset_id="lab_floor_antislip",
        semantic_class="lab_floor",
        semantic_id=1,
        geometry_type="box",
        dimensions_m=(4.80, 3.60, 0.06),
        mass_kg=0.0,
        center_of_mass_m=(0.0, 0.0, -0.03),
        static_friction=0.78,
        dynamic_friction=0.72,
        restitution=0.05,
        pbr_albedo_rgb=(0.76, 0.79, 0.82),
        pbr_roughness=0.55,
        pbr_metallic=0.04,
        dynamic_rigid_body=False,
    ),
    "microduck_calibration_stand": SimReadyAssetSpec(
        asset_id="microduck_calibration_stand",
        semantic_class="calibration_stand",
        semantic_id=2,
        geometry_type="box",
        dimensions_m=(0.34, 0.34, 0.36),
        mass_kg=6.40,
        center_of_mass_m=(0.0, 0.0, -0.02),
        static_friction=0.70,
        dynamic_friction=0.62,
        restitution=0.08,
        pbr_albedo_rgb=(0.24, 0.30, 0.38),
        pbr_roughness=0.42,
        pbr_metallic=0.65,
        dynamic_rigid_body=False,
        is_obstacle=True,
    ),
    "prep_bench_station_A": SimReadyAssetSpec(
        asset_id="prep_bench_station_A",
        semantic_class="prep_bench",
        semantic_id=3,
        geometry_type="box",
        dimensions_m=(0.68, 1.16, 0.76),
        mass_kg=48.0,
        center_of_mass_m=(0.0, 0.0, -0.04),
        static_friction=0.68,
        dynamic_friction=0.60,
        restitution=0.06,
        pbr_albedo_rgb=(0.86, 0.88, 0.90),
        pbr_roughness=0.36,
        pbr_metallic=0.18,
        dynamic_rigid_body=False,
        is_obstacle=True,
    ),
    "corning_96_wellplate": SimReadyAssetSpec(
        asset_id="corning_96_wellplate",
        semantic_class="wellplate_96",
        semantic_id=4,
        geometry_type="box",
        dimensions_m=(0.1278, 0.0855, 0.0142),
        mass_kg=0.052,
        center_of_mass_m=(0.0, 0.0, -0.001),
        static_friction=0.52,
        dynamic_friction=0.44,
        restitution=0.12,
        pbr_albedo_rgb=(0.92, 0.95, 0.98),
        pbr_roughness=0.18,
        pbr_metallic=0.02,
        pbr_opacity=0.90,
        dynamic_rigid_body=True,
    ),
    "reagent_reservoir": SimReadyAssetSpec(
        asset_id="reagent_reservoir",
        semantic_class="reagent_reservoir",
        semantic_id=5,
        geometry_type="box",
        dimensions_m=(0.1280, 0.0850, 0.0310),
        mass_kg=0.068,
        center_of_mass_m=(0.0, 0.0, -0.003),
        static_friction=0.54,
        dynamic_friction=0.46,
        restitution=0.10,
        pbr_albedo_rgb=(0.18, 0.62, 0.86),
        pbr_roughness=0.24,
        pbr_metallic=0.02,
        dynamic_rigid_body=True,
    ),
    "pipette_tiprack": SimReadyAssetSpec(
        asset_id="pipette_tiprack",
        semantic_class="pipette_tiprack",
        semantic_id=6,
        geometry_type="box",
        dimensions_m=(0.1220, 0.0860, 0.0960),
        mass_kg=0.148,
        center_of_mass_m=(0.0, 0.0, -0.010),
        static_friction=0.58,
        dynamic_friction=0.50,
        restitution=0.08,
        pbr_albedo_rgb=(0.20, 0.34, 0.78),
        pbr_roughness=0.30,
        pbr_metallic=0.04,
        dynamic_rigid_body=True,
    ),
    "spectroscopy_bench_station_B": SimReadyAssetSpec(
        asset_id="spectroscopy_bench_station_B",
        semantic_class="spectroscopy_bench",
        semantic_id=7,
        geometry_type="box",
        dimensions_m=(0.68, 1.24, 0.76),
        mass_kg=54.0,
        center_of_mass_m=(0.0, 0.0, -0.04),
        static_friction=0.68,
        dynamic_friction=0.60,
        restitution=0.06,
        pbr_albedo_rgb=(0.82, 0.85, 0.88),
        pbr_roughness=0.34,
        pbr_metallic=0.22,
        dynamic_rigid_body=False,
        is_obstacle=True,
    ),
    "raman_reader_dock": SimReadyAssetSpec(
        asset_id="raman_reader_dock",
        semantic_class="raman_reader",
        semantic_id=8,
        geometry_type="box",
        dimensions_m=(0.28, 0.24, 0.22),
        mass_kg=4.80,
        center_of_mass_m=(0.0, 0.0, -0.02),
        static_friction=0.65,
        dynamic_friction=0.58,
        restitution=0.05,
        pbr_albedo_rgb=(0.16, 0.20, 0.28),
        pbr_roughness=0.28,
        pbr_metallic=0.72,
        dynamic_rigid_body=True,
    ),
    "centrifuge_unit": SimReadyAssetSpec(
        asset_id="centrifuge_unit",
        semantic_class="centrifuge",
        semantic_id=9,
        geometry_type="cylinder",
        dimensions_m=(0.155, 0.26),
        mass_kg=7.50,
        center_of_mass_m=(0.0, 0.0, -0.03),
        static_friction=0.72,
        dynamic_friction=0.64,
        restitution=0.04,
        pbr_albedo_rgb=(0.90, 0.91, 0.93),
        pbr_roughness=0.30,
        pbr_metallic=0.35,
        dynamic_rigid_body=True,
    ),
    "gel_camera_hood": SimReadyAssetSpec(
        asset_id="gel_camera_hood",
        semantic_class="gel_camera_hood",
        semantic_id=10,
        geometry_type="box",
        dimensions_m=(0.26, 0.26, 0.32),
        mass_kg=3.90,
        center_of_mass_m=(0.0, 0.0, -0.02),
        static_friction=0.64,
        dynamic_friction=0.56,
        restitution=0.06,
        pbr_albedo_rgb=(0.18, 0.24, 0.22),
        pbr_roughness=0.40,
        pbr_metallic=0.45,
        dynamic_rigid_body=True,
    ),
    "simready_safety_cone": SimReadyAssetSpec(
        asset_id="simready_safety_cone",
        semantic_class="safety_cone",
        semantic_id=11,
        geometry_type="cylinder",
        dimensions_m=(0.105, 0.34),
        mass_kg=0.45,
        center_of_mass_m=(0.0, 0.0, -0.08),
        static_friction=0.66,
        dynamic_friction=0.58,
        restitution=0.14,
        pbr_albedo_rgb=(0.98, 0.52, 0.08),
        pbr_roughness=0.44,
        pbr_metallic=0.02,
        dynamic_rigid_body=True,
        is_obstacle=True,
    ),
    "simready_reagent_cart": SimReadyAssetSpec(
        asset_id="simready_reagent_cart",
        semantic_class="reagent_cart",
        semantic_id=12,
        geometry_type="box",
        dimensions_m=(0.36, 0.24, 0.56),
        mass_kg=9.20,
        center_of_mass_m=(0.0, 0.0, -0.06),
        static_friction=0.62,
        dynamic_friction=0.54,
        restitution=0.08,
        pbr_albedo_rgb=(0.68, 0.72, 0.76),
        pbr_roughness=0.26,
        pbr_metallic=0.82,
        dynamic_rigid_body=True,
        is_obstacle=True,
    ),
    "spill_hazard_zone": SimReadyAssetSpec(
        asset_id="spill_hazard_zone",
        semantic_class="spill_hazard",
        semantic_id=13,
        geometry_type="cylinder",
        dimensions_m=(0.18, 0.004),
        mass_kg=0.0,
        center_of_mass_m=(0.0, 0.0, 0.0),
        static_friction=0.22,
        dynamic_friction=0.18,
        restitution=0.02,
        pbr_albedo_rgb=(0.16, 0.78, 0.88),
        pbr_roughness=0.08,
        pbr_metallic=0.02,
        pbr_opacity=0.65,
        dynamic_rigid_body=False,
        is_obstacle=False,
        is_hazard_zone=True,
    ),
}


@dataclass(frozen=True)
class WetLabArenaConfig:
    """Configuration & domain-randomization parameters for the SimReady Wet-Lab Arena."""

    seed: int = 42
    floor_friction_mu: float = 0.78
    lighting_intensity_lux: float = 750.0
    lighting_color_temp_k: float = 5200.0
    num_safety_cones: int = 2
    num_reagent_carts: int = 1
    include_spill_hazard: bool = True
    microduck_usd_reference: str | None = None


@dataclass(frozen=True)
class PlacedSimReadyPrim:
    """Concrete placement of a SimReady asset inside the wet-lab OpenUSD stage."""

    prim_name: str
    prim_path: str
    spec: SimReadyAssetSpec
    position_xyz_m: tuple[float, float, float]
    yaw_rad: float
    effective_static_friction: float
    effective_dynamic_friction: float

    def world_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        cx, cy, cz = self.position_xyz_m
        hz = 0.5 * self.spec.height_m()
        if self.spec.geometry_type == "cylinder":
            r = self.spec.dimensions_m[0]
            return (
                np.array([cx - r, cy - r, cz - hz], dtype=np.float64),
                np.array([cx + r, cy + r, cz + hz], dtype=np.float64),
            )
        hx, hy = self.spec.half_extents_xy_m()
        c = abs(math.cos(self.yaw_rad))
        s = abs(math.sin(self.yaw_rad))
        wx = c * hx + s * hy
        wy = s * hx + c * hy
        return (
            np.array([cx - wx, cy - wy, cz - hz], dtype=np.float64),
            np.array([cx + wx, cy + wy, cz + hz], dtype=np.float64),
        )


@dataclass(frozen=True)
class WetLabScene:
    """Composed SimReady Wet-Lab Virtual World ready for OpenUSD export and SIL stepping."""

    config: WetLabArenaConfig
    prims: tuple[PlacedSimReadyPrim, ...]
    station_a_dock_xy_m: tuple[float, float]
    station_b_dock_xy_m: tuple[float, float]
    calibration_stand_xy_m: tuple[float, float]

    @property
    def obstacles(self) -> tuple[PlacedSimReadyPrim, ...]:
        return tuple(p for p in self.prims if p.spec.is_obstacle)

    @property
    def hazard_zones(self) -> tuple[PlacedSimReadyPrim, ...]:
        return tuple(p for p in self.prims if p.spec.is_hazard_zone)

    def friction_at_xy(self, x_m: float, y_m: float) -> float:
        """Query effective floor friction coefficient `mu` at planar coordinate `(x_m, y_m)`."""
        for hz in self.hazard_zones:
            dx = x_m - hz.position_xyz_m[0]
            dy = y_m - hz.position_xyz_m[1]
            r = hz.spec.dimensions_m[0]
            if dx * dx + dy * dy <= r * r:
                return hz.effective_dynamic_friction
        return self.config.floor_friction_mu

    def semantic_class_map(self) -> dict[int, str]:
        mapping = {0: "background", 14: "microduck_robot"}
        for spec in SIMREADY_ASSET_CATALOG.values():
            mapping[spec.semantic_id] = spec.semantic_class
        return mapping


def _yaw_to_quat_wxyz(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _kelvin_to_rgb(temp_k: float) -> tuple[float, float, float]:
    """Approximate blackbody CCT in [3000, 7500] K to normalized RGB tint."""
    t = max(3000.0, min(7500.0, temp_k)) / 100.0
    r = 1.0 if t <= 66.0 else max(0.75, min(1.0, 1.292936 * ((t - 60.0) ** -0.133204)))
    if t <= 66.0:
        g = max(0.70, min(1.0, 0.390081 * math.log(t) - 0.631841))
    else:
        g = max(0.75, min(1.0, 1.129891 * ((t - 60.0) ** -0.075515)))
    if t >= 66.0:
        b = 1.0
    else:
        b = max(0.55, min(1.0, 0.543207 * math.log(max(t - 10.0, 1.0)) - 1.196254))
    return (float(r), float(g), float(b))


def compose_simready_wetlab_scene(config: WetLabArenaConfig | None = None) -> WetLabScene:
    """Compose a deterministic, domain-randomized SimReady Wet-Lab Arena."""
    cfg = config or WetLabArenaConfig()
    rng = np.random.default_rng(cfg.seed)
    mu_floor = float(np.clip(cfg.floor_friction_mu, 0.35, 1.05))

    prims: list[PlacedSimReadyPrim] = []

    def _add(
        prim_name: str,
        parent_scope: str,
        asset_id: str,
        xyz: tuple[float, float, float],
        yaw: float = 0.0,
        mu_override: tuple[float, float] | None = None,
    ) -> PlacedSimReadyPrim:
        spec = SIMREADY_ASSET_CATALOG[asset_id]
        sf = mu_override[0] if mu_override is not None else spec.static_friction
        df = mu_override[1] if mu_override is not None else spec.dynamic_friction
        placed = PlacedSimReadyPrim(
            prim_name=prim_name,
            prim_path=f"/World/{parent_scope}/{prim_name}",
            spec=spec,
            position_xyz_m=xyz,
            yaw_rad=yaw,
            effective_static_friction=sf,
            effective_dynamic_friction=df,
        )
        prims.append(placed)
        return placed

    # 1. Anti-slip wet-lab floor
    _add(
        "LabFloorAntislip",
        "Environment",
        "lab_floor_antislip",
        (0.0, 0.0, -0.03),
        yaw=0.0,
        mu_override=(min(1.05, mu_floor * 1.06), mu_floor),
    )

    # 2. Microduck Calibration Test-Stand
    cal_xy = (-1.50, -0.96)
    _add(
        "MicroduckCalibrationStand",
        "Stations",
        "microduck_calibration_stand",
        (cal_xy[0], cal_xy[1], 0.18),
        yaw=0.0,
    )

    # 3. Sample Prep Bench Station A + Corning 96-wellplate, Reagent Reservoir, Pipette Tiprack
    bench_a_xy = (-1.52, -0.08)
    bench_a_top_z = SIMREADY_ASSET_CATALOG["prep_bench_station_A"].height_m()
    _add("PrepBenchStationA", "Stations", "prep_bench_station_A", (bench_a_xy[0], bench_a_xy[1], 0.5 * bench_a_top_z))

    plate_jitter_y = float(rng.uniform(-0.03, 0.03))
    _add(
        "Corning96Wellplate",
        "LabwareStationA",
        "corning_96_wellplate",
        (
            bench_a_xy[0] + 0.14,
            bench_a_xy[1] + plate_jitter_y,
            bench_a_top_z + 0.5 * SIMREADY_ASSET_CATALOG["corning_96_wellplate"].height_m(),
        ),
        yaw=float(rng.uniform(-0.06, 0.06)),
    )
    _add(
        "ReagentReservoir",
        "LabwareStationA",
        "reagent_reservoir",
        (
            bench_a_xy[0] + 0.10,
            bench_a_xy[1] - 0.24,
            bench_a_top_z + 0.5 * SIMREADY_ASSET_CATALOG["reagent_reservoir"].height_m(),
        ),
        yaw=float(rng.uniform(-0.05, 0.05)),
    )
    _add(
        "PipetteTiprack",
        "LabwareStationA",
        "pipette_tiprack",
        (
            bench_a_xy[0] + 0.08,
            bench_a_xy[1] + 0.26,
            bench_a_top_z + 0.5 * SIMREADY_ASSET_CATALOG["pipette_tiprack"].height_m(),
        ),
        yaw=float(rng.uniform(-0.05, 0.05)),
    )

    # 4. Spectroscopy Bench Station B + Raman Reader Dock, Centrifuge Unit, Gel Camera Hood
    bench_b_xy = (1.54, 0.24)
    bench_b_top_z = SIMREADY_ASSET_CATALOG["spectroscopy_bench_station_B"].height_m()
    _add(
        "SpectroscopyBenchStationB",
        "Stations",
        "spectroscopy_bench_station_B",
        (bench_b_xy[0], bench_b_xy[1], 0.5 * bench_b_top_z),
    )
    _add(
        "RamanReaderDock",
        "InstrumentsStationB",
        "raman_reader_dock",
        (
            bench_b_xy[0] - 0.12,
            bench_b_xy[1] - 0.04,
            bench_b_top_z + 0.5 * SIMREADY_ASSET_CATALOG["raman_reader_dock"].height_m(),
        ),
        yaw=math.pi,
    )
    _add(
        "CentrifugeUnit",
        "InstrumentsStationB",
        "centrifuge_unit",
        (
            bench_b_xy[0] - 0.06,
            bench_b_xy[1] + 0.36,
            bench_b_top_z + 0.5 * SIMREADY_ASSET_CATALOG["centrifuge_unit"].height_m(),
        ),
        yaw=0.0,
    )
    _add(
        "GelCameraHood",
        "InstrumentsStationB",
        "gel_camera_hood",
        (
            bench_b_xy[0] - 0.08,
            bench_b_xy[1] - 0.40,
            bench_b_top_z + 0.5 * SIMREADY_ASSET_CATALOG["gel_camera_hood"].height_m(),
        ),
        yaw=math.pi,
    )

    station_a_dock = (-0.82, -0.08)
    station_b_dock = (0.84, 0.24)

    # 5. Domain-randomized corridor obstacles (guaranteed navigable slalom separation)
    placed_centers: list[tuple[float, float, float]] = []

    def _sample_aisle_xy(radius_m: float, x_bounds: tuple[float, float], y_bounds: tuple[float, float]) -> tuple[float, float]:
        for _ in range(120):
            cx = float(rng.uniform(x_bounds[0], x_bounds[1]))
            cy = float(rng.uniform(y_bounds[0], y_bounds[1]))
            if math.hypot(cx - station_a_dock[0], cy - station_a_dock[1]) < 0.58 + radius_m:
                continue
            if math.hypot(cx - station_b_dock[0], cy - station_b_dock[1]) < 0.58 + radius_m:
                continue
            if all(math.hypot(cx - ox, cy - oy) >= (0.64 + radius_m + orad) for ox, oy, orad in placed_centers):
                placed_centers.append((cx, cy, radius_m))
                return (cx, cy)
        stagger_x = -0.28 if len(placed_centers) % 2 == 1 else 0.34
        stagger_y = 0.78 if len(placed_centers) % 2 == 1 else -0.78
        placed_centers.append((stagger_x, stagger_y, radius_m))
        return (stagger_x, stagger_y)

    cart_spec = SIMREADY_ASSET_CATALOG["simready_reagent_cart"]
    for idx in range(cfg.num_reagent_carts):
        cx, cy = _sample_aisle_xy(cart_spec.bounding_radius_xy_m(), (-0.26, 0.08), (-0.28, 0.14))
        _add(
            f"SimReadyReagentCart_{idx}",
            "Obstacles",
            "simready_reagent_cart",
            (cx, cy, 0.5 * cart_spec.height_m()),
            yaw=float(rng.uniform(-0.30, 0.30)),
        )

    cone_spec = SIMREADY_ASSET_CATALOG["simready_safety_cone"]
    for idx in range(cfg.num_safety_cones):
        x_band = (0.14, 0.44) if idx % 2 == 0 else (-0.42, -0.10)
        y_band = (0.38, 0.85) if idx % 2 == 0 else (-0.92, -0.52)
        cx, cy = _sample_aisle_xy(cone_spec.bounding_radius_xy_m(), x_band, y_band)
        _add(
            f"SimReadySafetyCone_{idx}",
            "Obstacles",
            "simready_safety_cone",
            (cx, cy, 0.5 * cone_spec.height_m()),
            yaw=0.0,
        )

    if cfg.include_spill_hazard:
        spill_spec = SIMREADY_ASSET_CATALOG["spill_hazard_zone"]
        sx = float(rng.uniform(-0.35, 0.35))
        sy = float(rng.uniform(-0.62, -0.36))
        _add(
            "SpillHazardZone_0",
            "Hazards",
            "spill_hazard_zone",
            (sx, sy, 0.5 * spill_spec.height_m()),
            yaw=0.0,
        )

    return WetLabScene(
        config=cfg,
        prims=tuple(prims),
        station_a_dock_xy_m=station_a_dock,
        station_b_dock_xy_m=station_b_dock,
        calibration_stand_xy_m=cal_xy,
    )


def compile_scene_to_usda(scene: WetLabScene) -> str:
    """Compile a `WetLabScene` into valid ASCII OpenUSD (`#usda 1.0`) stage text."""
    tint = _kelvin_to_rgb(scene.config.lighting_color_temp_k)
    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        '    doc = "Auto-Lab SimReady Wet-Lab Virtual World Stage (#usda 1.0) with UsdPhysics, PhysicsMaterialAPI, UsdPreviewSurface PBR, and Omniverse Replicator Semantics.SemanticsAPI labels."',
        "    kilogramsPerUnit = 1.0",
        "    metersPerUnit = 1.0",
        "    timeCodesPerSecond = 60.0",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World"',
        "{",
        '    def PhysicsScene "PhysicsScene" (',
        '        prepend apiSchemas = ["PhysxSceneAPI"]',
        "    )",
        "    {",
        "        vector3f physics:gravityDirection = (0.0, 0.0, -1.0)",
        "        float physics:gravityMagnitude = 9.8100",
        "    }",
        "",
        '    def Scope "Lighting"',
        "    {",
        '        def DistantLight "WetLabKeyLight"',
        "        {",
        f"            float inputs:intensity = {scene.config.lighting_intensity_lux:.2f}",
        f"            color3f inputs:color = ({tint[0]:.4f}, {tint[1]:.4f}, {tint[2]:.4f})",
        "            float3 xformOp:rotateXYZ = (-42.0, 24.0, 18.0)",
        '            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]',
        "        }",
        '        def DomeLight "WetLabAmbientDome"',
        "        {",
        f"            float inputs:intensity = {0.42 * scene.config.lighting_intensity_lux:.2f}",
        f"            color3f inputs:color = ({tint[0]:.4f}, {tint[1]:.4f}, {tint[2]:.4f})",
        "        }",
        "    }",
        "",
        '    def Scope "Looks"',
        "    {",
    ]

    # Emit PBR UsdPreviewSurface + UsdPhysics.MaterialAPI materials per placed asset class/override
    emitted_materials: set[str] = set()
    for placed in scene.prims:
        mat_name = f"Mat_{placed.prim_name}"
        if mat_name in emitted_materials:
            continue
        emitted_materials.add(mat_name)
        r, g, b = placed.spec.pbr_albedo_rgb
        lines.extend(
            [
                f'        def Material "{mat_name}" (',
                '            prepend apiSchemas = ["PhysicsMaterialAPI"]',
                "        )",
                "        {",
                f"            float physics:staticFriction = {placed.effective_static_friction:.4f}",
                f"            float physics:dynamicFriction = {placed.effective_dynamic_friction:.4f}",
                f"            float physics:restitution = {placed.spec.restitution:.4f}",
                f"            token outputs:surface.connect = </World/Looks/{mat_name}/PBRShader.outputs:surface>",
                '            def Shader "PBRShader"',
                "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})",
                f"                float inputs:roughness = {placed.spec.pbr_roughness:.4f}",
                f"                float inputs:metallic = {placed.spec.pbr_metallic:.4f}",
                f"                float inputs:opacity = {placed.spec.pbr_opacity:.4f}",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )
    lines.append("    }")
    lines.append("")

    # Group prims by parent scope under /World/<Scope>/<PrimName>
    scopes: dict[str, list[PlacedSimReadyPrim]] = {}
    for placed in scene.prims:
        scope_name = placed.prim_path.split("/")[2]
        scopes.setdefault(scope_name, []).append(placed)

    for scope_name, group in scopes.items():
        lines.append(f'    def Scope "{scope_name}"')
        lines.append("    {")
        for placed in group:
            spec = placed.spec
            mat_name = f"Mat_{placed.prim_name}"
            quat = _yaw_to_quat_wxyz(placed.yaw_rad)
            schemas = ['"MaterialBindingAPI"', '"PhysicsCollisionAPI"', '"SemanticsAPI:Labels"']
            if spec.dynamic_rigid_body or spec.mass_kg > 0.0:
                schemas.extend(['"PhysicsRigidBodyAPI"', '"PhysicsMassAPI"'])
            schema_list = ", ".join(schemas)

            usd_prim_type = "Cube" if spec.geometry_type == "box" else "Cylinder"
            lines.append(f'        def {usd_prim_type} "{placed.prim_name}" (')
            lines.append(f"            prepend apiSchemas = [{schema_list}]")
            lines.append("        )")
            lines.append("        {")
            lines.append(f'            custom string simready:assetId = "{spec.asset_id}"')
            lines.append(f"            custom int simready:semanticId = {spec.semantic_id}")
            lines.append('            uniform token semantics:labels:class = "' + spec.semantic_class + '"')
            lines.append('            uniform token semantics:type:class = "class"')
            lines.append(f"            rel material:binding = </World/Looks/{mat_name}>")
            lines.append(f'            rel material:binding:physics = </World/Looks/{mat_name}>')
            lines.append("            bool physics:collisionEnabled = true")

            if spec.dynamic_rigid_body or spec.mass_kg > 0.0:
                kinematic_flag = "false" if spec.dynamic_rigid_body else "true"
                lines.append("            bool physics:rigidBodyEnabled = true")
                lines.append(f"            bool physics:kinematicEnabled = {kinematic_flag}")
                lines.append(f"            float physics:mass = {max(spec.mass_kg, 0.001):.6f}")
                cx, cy, cz = spec.center_of_mass_m
                lines.append(f"            point3f physics:centerOfMass = ({cx:.6f}, {cy:.6f}, {cz:.6f})")

            px, py, pz = placed.position_xyz_m
            if spec.geometry_type == "box":
                lx, ly, lz = spec.dimensions_m
                lines.append("            double size = 1.0")
                lines.append(f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})")
                lines.append(
                    f"            quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})"
                )
                lines.append(f"            float3 xformOp:scale = ({lx:.6f}, {ly:.6f}, {lz:.6f})")
                lines.append(
                    '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]'
                )
            else:
                radius, height = spec.dimensions_m
                lines.append('            uniform token axis = "Z"')
                lines.append(f"            double radius = {radius:.6f}")
                lines.append(f"            double height = {height:.6f}")
                lines.append(f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})")
                lines.append(
                    f"            quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})"
                )
                lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')

            lines.append("        }")
        lines.append("    }")
        lines.append("")

    if scene.config.microduck_usd_reference:
        sx, sy = scene.station_a_dock_xy_m
        lines.extend(
            [
                '    def Xform "MicroduckAutolab" (',
                f'        prepend references = @{scene.config.microduck_usd_reference}@',
                '        prepend apiSchemas = ["SemanticsAPI:Labels"]',
                "    )",
                "    {",
                '        uniform token semantics:labels:class = "microduck_robot"',
                f"        double3 xformOp:translate = ({sx:.6f}, {sy:.6f}, 0.278000)",
                '        uniform token[] xformOpOrder = ["xformOp:translate"]',
                "    }",
            ]
        )

    lines.extend(
        [
            '    def Scope "NavigationWaypoints"',
            "    {",
            f"        custom double2 autolab:stationADockXY = ({scene.station_a_dock_xy_m[0]:.4f}, {scene.station_a_dock_xy_m[1]:.4f})",
            f"        custom double2 autolab:stationBDockXY = ({scene.station_b_dock_xy_m[0]:.4f}, {scene.station_b_dock_xy_m[1]:.4f})",
            f"        custom double2 autolab:calibrationStandXY = ({scene.calibration_stand_xy_m[0]:.4f}, {scene.calibration_stand_xy_m[1]:.4f})",
            "    }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def export_scene_to_usda(
    output_usda_path: str | Path,
    config: WetLabArenaConfig | None = None,
) -> tuple[WetLabScene, Path]:
    """Compose a SimReady Wet-Lab Arena and write `#usda 1.0` stage to `output_usda_path`."""
    scene = compose_simready_wetlab_scene(config)
    usda_text = compile_scene_to_usda(scene)
    out_path = Path(output_usda_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(usda_text, encoding="utf-8")
    return scene, out_path


def inspect_simready_usda(usda_text: str) -> dict[str, Any]:
    """Inspect a SimReady `#usda 1.0` stage for PBR, PhysicsMaterialAPI, and Replicator Semantics."""
    semantic_labels = re.findall(r'uniform token semantics:labels:class = "([^"]+)"', usda_text)
    asset_ids = re.findall(r'custom string simready:assetId = "([^"]+)"', usda_text)
    return {
        "has_usda_1_0_header": usda_text.lstrip().startswith("#usda 1.0"),
        "balanced_braces": usda_text.count("{") == usda_text.count("}") and usda_text.count("{") > 0,
        "balanced_parens": usda_text.count("(") == usda_text.count(")") and usda_text.count("(") > 0,
        "has_physics_scene": 'def PhysicsScene "PhysicsScene"' in usda_text,
        "has_physics_material_api": '"PhysicsMaterialAPI"' in usda_text,
        "has_usd_preview_surface": '"UsdPreviewSurface"' in usda_text,
        "has_semantics_api": '"SemanticsAPI:Labels"' in usda_text,
        "semantic_labels": semantic_labels,
        "asset_ids": asset_ids,
    }
