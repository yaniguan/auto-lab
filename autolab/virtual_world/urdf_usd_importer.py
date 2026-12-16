"""URDF-to-OpenUSD (#usda 1.0) Articulation Importer and Isaac Sim Test-Stand Validator.

Parses the 14-DoF Microduck Wet-Lab Courier URDF XML (`assets/robots/microduck_autolab.urdf`),
compiles it into valid ASCII OpenUSD (`#usda 1.0`) annotated with `UsdPhysics` and `PhysxSchema`
APIs (`UsdPhysics.Scene`, `UsdPhysics.ArticulationRootAPI`, `PhysxSchema.PhysxArticulationAPI`,
`UsdPhysics.RigidBodyAPI`, `UsdPhysics.MassAPI`, `UsdPhysics.CollisionAPI`,
`UsdPhysics.RevoluteJoint`, and `UsdPhysics.DriveAPI`), and runs an Isaac Sim Test-Stand
"Snap-to-Limits", CoM support-polygon, collision-clearance, and onboard-sensor validator.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MICRODUCK_URDF_PATH = REPO_ROOT / "assets" / "robots" / "microduck_autolab.urdf"

REQUIRED_MICRODUCK_REVOLUTE_JOINTS: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "neck_pitch",
    "head_pan",
    "head_tilt",
    "beak_yaw",
)

REQUIRED_SENSOR_FRAMES: tuple[str, ...] = (
    "head_rgbd_tof_camera",
    "torso_imu_6axis",
    "left_foot_contact",
    "right_foot_contact",
)

DEFAULT_STANDING_JOINT_TARGETS_RAD: dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.22,
    "left_knee_pitch": 0.44,
    "left_ankle_pitch": -0.22,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_pitch": -0.22,
    "right_knee_pitch": 0.44,
    "right_ankle_pitch": -0.22,
    "neck_pitch": 0.05,
    "head_pan": 0.0,
    "head_tilt": 0.08,
    "beak_yaw": 0.0,
}


@dataclass(frozen=True)
class URDFGeometry:
    """Visual or collision primitive parsed from URDF XML."""

    shape: str  # "box" | "cylinder" | "sphere"
    params: tuple[float, ...]  # box: (sx, sy, sz); cylinder: (radius, length); sphere: (radius,)
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material_name: str = "default"
    rgba: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)

    def bounding_radius(self) -> float:
        if self.shape == "box":
            sx, sy, sz = self.params
            return 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)
        if self.shape == "cylinder":
            radius, length = self.params
            return math.sqrt(radius * radius + 0.25 * length * length)
        if self.shape == "sphere":
            return self.params[0]
        raise ValueError(f"Unsupported geometry shape: {self.shape}")

    def half_extents_local(self) -> tuple[float, float, float]:
        if self.shape == "box":
            return (0.5 * self.params[0], 0.5 * self.params[1], 0.5 * self.params[2])
        if self.shape == "cylinder":
            r, length = self.params
            return (r, r, 0.5 * length)
        if self.shape == "sphere":
            r = self.params[0]
            return (r, r, r)
        raise ValueError(f"Unsupported geometry shape: {self.shape}")


@dataclass(frozen=True)
class URDFInertial:
    """Rigid-body inertial properties of a URDF link."""

    mass_kg: float
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    ixx: float
    ixy: float
    ixz: float
    iyy: float
    iyz: float
    izz: float

    def matrix_3x3(self) -> np.ndarray:
        return np.array(
            [
                [self.ixx, self.ixy, self.ixz],
                [self.ixy, self.iyy, self.iyz],
                [self.ixz, self.iyz, self.izz],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class URDFLink:
    """Single rigid link in a URDF robot model."""

    name: str
    inertial: URDFInertial | None
    visuals: tuple[URDFGeometry, ...]
    collisions: tuple[URDFGeometry, ...]


@dataclass(frozen=True)
class URDFJoint:
    """Kinematic joint connecting parent and child URDF links."""

    name: str
    joint_type: str  # "revolute" | "fixed" | "prismatic" | "continuous"
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis_xyz: tuple[float, float, float]
    lower_rad: float
    upper_rad: float
    effort_nm: float
    velocity_rad_s: float
    damping: float = 0.1
    friction: float = 0.01


@dataclass(frozen=True)
class URDFModel:
    """Parsed URDF articulation with link/joint lookup helpers."""

    name: str
    root_link: str
    links: dict[str, URDFLink]
    joints: tuple[URDFJoint, ...]

    @property
    def actuated_joints(self) -> tuple[URDFJoint, ...]:
        return tuple(j for j in self.joints if j.joint_type in ("revolute", "prismatic", "continuous"))

    @property
    def revolute_joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints if j.joint_type == "revolute")

    def total_mass_kg(self) -> float:
        return float(sum(link.inertial.mass_kg for link in self.links.values() if link.inertial is not None))


@dataclass(frozen=True)
class USDImportConfig:
    """Configuration for compiling URDF into an Isaac Sim / OpenUSD stage."""

    root_prim_name: str = "MicroduckAutolab"
    gravity_mps2: float = 9.81
    up_axis: str = "Z"
    meters_per_unit: float = 1.0
    kilograms_per_unit: float = 1.0
    enable_self_collisions: bool = False
    solver_position_iterations: int = 16
    solver_velocity_iterations: int = 4
    leg_drive_stiffness: float = 42.0
    leg_drive_damping: float = 2.8
    ankle_drive_stiffness: float = 32.0
    ankle_drive_damping: float = 2.2
    head_drive_stiffness: float = 14.0
    head_drive_damping: float = 1.1
    base_spawn_xyz: tuple[float, float, float] = (0.0, 0.0, 0.278)


@dataclass(frozen=True)
class ArticulationValidationReport:
    """Preflight validation verdict from the Isaac Sim Test-Stand validator."""

    passed: bool
    robot_name: str
    root_link: str
    actuated_dof_count: int
    total_mass_kg: float
    standing_com_xyz_m: tuple[float, float, float]
    com_inside_support_polygon: bool
    com_support_margin_m: float
    snap_to_limits_poses_checked: int
    snap_to_limits_all_valid: bool
    all_inertias_positive_definite: bool
    min_nonadjacent_clearance_m: float
    mounted_sensors_verified: tuple[str, ...]
    usda_schema_checks_passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "robot_name": self.robot_name,
            "root_link": self.root_link,
            "actuated_dof_count": self.actuated_dof_count,
            "total_mass_kg": round(self.total_mass_kg, 6),
            "standing_com_xyz_m": [round(v, 6) for v in self.standing_com_xyz_m],
            "com_inside_support_polygon": self.com_inside_support_polygon,
            "com_support_margin_m": round(self.com_support_margin_m, 6),
            "snap_to_limits_poses_checked": self.snap_to_limits_poses_checked,
            "snap_to_limits_all_valid": self.snap_to_limits_all_valid,
            "all_inertias_positive_definite": self.all_inertias_positive_definite,
            "min_nonadjacent_clearance_m": round(self.min_nonadjacent_clearance_m, 6),
            "mounted_sensors_verified": list(self.mounted_sensors_verified),
            "usda_schema_checks_passed": self.usda_schema_checks_passed,
            "violations": list(self.violations),
        }


def default_microduck_urdf_path() -> Path:
    """Return the canonical Microduck Wet-Lab Courier URDF path."""
    return DEFAULT_MICRODUCK_URDF_PATH


def _parse_float_triple(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not text:
        return default
    parts = [float(tok) for tok in text.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _parse_rgba(text: str | None, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if not text:
        return default
    parts = [float(tok) for tok in text.strip().split()]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 RGBA floats, got {text!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _matrix_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 orthonormal rotation matrix to unit quaternion (w, x, y, z)."""
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (float(w / norm), float(x / norm), float(y / norm), float(z / norm))


def _axis_angle_to_matrix(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = ax / norm
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return np.array(
        [
            [c + ux * ux * one_c, ux * uy * one_c - uz * s, ux * uz * one_c + uy * s],
            [uy * ux * one_c + uz * s, c + uy * uy * one_c, uy * uz * one_c - ux * s],
            [uz * ux * one_c - uy * s, uz * uy * one_c + ux * s, c + uz * uz * one_c],
        ],
        dtype=np.float64,
    )


def _se3(xyz: tuple[float, float, float], rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def _parse_geometry_block(
    elem: ET.Element,
    materials: dict[str, tuple[float, float, float, float]],
) -> URDFGeometry:
    origin_el = elem.find("origin")
    origin_xyz = _parse_float_triple(origin_el.get("xyz") if origin_el is not None else None, (0.0, 0.0, 0.0))
    origin_rpy = _parse_float_triple(origin_el.get("rpy") if origin_el is not None else None, (0.0, 0.0, 0.0))

    mat_name = "default"
    rgba = (0.78, 0.78, 0.80, 1.0)
    mat_el = elem.find("material")
    if mat_el is not None:
        mat_name = mat_el.get("name", "default")
        color_el = mat_el.find("color")
        if color_el is not None and color_el.get("rgba"):
            rgba = _parse_rgba(color_el.get("rgba"), rgba)
        elif mat_name in materials:
            rgba = materials[mat_name]

    geom_el = elem.find("geometry")
    if geom_el is None:
        raise ValueError("Missing <geometry> element inside visual/collision block")

    box_el = geom_el.find("box")
    if box_el is not None:
        sx, sy, sz = _parse_float_triple(box_el.get("size"), (0.01, 0.01, 0.01))
        return URDFGeometry("box", (sx, sy, sz), origin_xyz, origin_rpy, mat_name, rgba)

    cyl_el = geom_el.find("cylinder")
    if cyl_el is not None:
        radius = float(cyl_el.get("radius", "0.01"))
        length = float(cyl_el.get("length", "0.01"))
        return URDFGeometry("cylinder", (radius, length), origin_xyz, origin_rpy, mat_name, rgba)

    sph_el = geom_el.find("sphere")
    if sph_el is not None:
        radius = float(sph_el.get("radius", "0.01"))
        return URDFGeometry("sphere", (radius,), origin_xyz, origin_rpy, mat_name, rgba)

    raise ValueError("Unsupported URDF geometry primitive; expected box, cylinder, or sphere")


def parse_urdf_xml(xml_text: str) -> URDFModel:
    """Parse URDF XML text into an immutable `URDFModel`."""
    root = ET.fromstring(xml_text)
    if root.tag != "robot":
        raise ValueError(f"Expected root <robot> tag, found <{root.tag}>")
    robot_name = root.get("name", "unnamed_robot")

    materials: dict[str, tuple[float, float, float, float]] = {}
    for mat_el in root.findall("material"):
        mname = mat_el.get("name")
        color_el = mat_el.find("color")
        if mname and color_el is not None:
            materials[mname] = _parse_rgba(color_el.get("rgba"), (0.8, 0.8, 0.8, 1.0))

    links: dict[str, URDFLink] = {}
    for link_el in root.findall("link"):
        lname = link_el.get("name")
        if not lname:
            raise ValueError("Encountered <link> without a name attribute")
        if lname in links:
            raise ValueError(f"Duplicate link name in URDF: {lname}")

        inertial: URDFInertial | None = None
        in_el = link_el.find("inertial")
        if in_el is not None:
            orig_el = in_el.find("origin")
            in_xyz = _parse_float_triple(orig_el.get("xyz") if orig_el is not None else None, (0.0, 0.0, 0.0))
            in_rpy = _parse_float_triple(orig_el.get("rpy") if orig_el is not None else None, (0.0, 0.0, 0.0))
            mass_el = in_el.find("mass")
            mass_kg = float(mass_el.get("value", "0.0")) if mass_el is not None else 0.0
            imat_el = in_el.find("inertia")
            if imat_el is None:
                raise ValueError(f"Link {lname!r} has <inertial> without <inertia>")
            inertial = URDFInertial(
                mass_kg=mass_kg,
                origin_xyz=in_xyz,
                origin_rpy=in_rpy,
                ixx=float(imat_el.get("ixx", "0.0")),
                ixy=float(imat_el.get("ixy", "0.0")),
                ixz=float(imat_el.get("ixz", "0.0")),
                iyy=float(imat_el.get("iyy", "0.0")),
                iyz=float(imat_el.get("iyz", "0.0")),
                izz=float(imat_el.get("izz", "0.0")),
            )

        visuals = tuple(_parse_geometry_block(v_el, materials) for v_el in link_el.findall("visual"))
        collisions = tuple(_parse_geometry_block(c_el, materials) for c_el in link_el.findall("collision"))
        links[lname] = URDFLink(name=lname, inertial=inertial, visuals=visuals, collisions=collisions)

    joints: list[URDFJoint] = []
    child_links: set[str] = set()
    for j_el in root.findall("joint"):
        jname = j_el.get("name")
        jtype = j_el.get("type", "fixed")
        if not jname:
            raise ValueError("Encountered <joint> without name")
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            raise ValueError(f"Joint {jname!r} missing <parent> or <child>")
        parent_name = parent_el.get("link", "")
        child_name = child_el.get("link", "")
        if parent_name not in links or child_name not in links:
            raise ValueError(f"Joint {jname!r} references unknown parent={parent_name!r} or child={child_name!r}")
        if child_name in child_links:
            raise ValueError(f"Kinematic loop detected: link {child_name!r} has multiple parent joints")
        child_links.add(child_name)

        orig_el = j_el.find("origin")
        orig_xyz = _parse_float_triple(orig_el.get("xyz") if orig_el is not None else None, (0.0, 0.0, 0.0))
        orig_rpy = _parse_float_triple(orig_el.get("rpy") if orig_el is not None else None, (0.0, 0.0, 0.0))

        axis_el = j_el.find("axis")
        axis_xyz = _parse_float_triple(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))

        lim_el = j_el.find("limit")
        lower = float(lim_el.get("lower", "0.0")) if lim_el is not None else 0.0
        upper = float(lim_el.get("upper", "0.0")) if lim_el is not None else 0.0
        effort = float(lim_el.get("effort", "0.0")) if lim_el is not None else 0.0
        velocity = float(lim_el.get("velocity", "0.0")) if lim_el is not None else 0.0

        dyn_el = j_el.find("dynamics")
        damping = float(dyn_el.get("damping", "0.1")) if dyn_el is not None else 0.1
        friction = float(dyn_el.get("friction", "0.01")) if dyn_el is not None else 0.01

        joints.append(
            URDFJoint(
                name=jname,
                joint_type=jtype,
                parent=parent_name,
                child=child_name,
                origin_xyz=orig_xyz,
                origin_rpy=orig_rpy,
                axis_xyz=axis_xyz,
                lower_rad=lower,
                upper_rad=upper,
                effort_nm=effort,
                velocity_rad_s=velocity,
                damping=damping,
                friction=friction,
            )
        )

    roots = [lname for lname in links if lname not in child_links]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 kinematic root link, found {roots}")

    return URDFModel(name=robot_name, root_link=roots[0], links=links, joints=tuple(joints))


def parse_urdf_file(urdf_path: str | Path | None = None) -> URDFModel:
    """Parse a URDF XML file from disk (defaults to `assets/robots/microduck_autolab.urdf`)."""
    path = Path(urdf_path) if urdf_path is not None else DEFAULT_MICRODUCK_URDF_PATH
    return parse_urdf_xml(path.read_text(encoding="utf-8"))


def compute_forward_kinematics(
    model: URDFModel,
    joint_positions: dict[str, float] | None = None,
    base_transform: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute world-frame 4x4 SE(3) transforms for all links in topological tree order."""
    q_map = joint_positions or {}
    transforms: dict[str, np.ndarray] = {
        model.root_link: np.array(base_transform, dtype=np.float64)
        if base_transform is not None
        else np.eye(4, dtype=np.float64)
    }

    children_by_parent: dict[str, list[URDFJoint]] = {}
    for joint in model.joints:
        children_by_parent.setdefault(joint.parent, []).append(joint)

    queue = [model.root_link]
    while queue:
        parent_name = queue.pop(0)
        parent_tf = transforms[parent_name]
        for joint in children_by_parent.get(parent_name, []):
            t_origin = _se3(joint.origin_xyz, _rpy_to_matrix(joint.origin_rpy))
            q_val = float(q_map.get(joint.name, 0.0))
            if joint.joint_type in ("revolute", "continuous"):
                t_motion = _se3((0.0, 0.0, 0.0), _axis_angle_to_matrix(joint.axis_xyz, q_val))
            elif joint.joint_type == "prismatic":
                ax = np.asarray(joint.axis_xyz, dtype=np.float64)
                norm = float(np.linalg.norm(ax)) or 1.0
                disp = tuple(float(v) for v in (ax / norm) * q_val)
                t_motion = _se3((disp[0], disp[1], disp[2]), np.eye(3, dtype=np.float64))
            else:
                t_motion = np.eye(4, dtype=np.float64)
            transforms[joint.child] = parent_tf @ t_origin @ t_motion
            queue.append(joint.child)

    return transforms


def compute_whole_body_com(
    model: URDFModel,
    link_transforms: dict[str, np.ndarray],
) -> tuple[float, np.ndarray]:
    """Return `(total_mass_kg, com_world_xyz)` for the given link poses."""
    total_mass = 0.0
    weighted_pos = np.zeros(3, dtype=np.float64)
    for lname, link in model.links.items():
        if link.inertial is None or link.inertial.mass_kg <= 0.0:
            continue
        tf = link_transforms[lname]
        local_com = np.array([*link.inertial.origin_xyz, 1.0], dtype=np.float64)
        world_com = (tf @ local_com)[:3]
        total_mass += link.inertial.mass_kg
        weighted_pos += link.inertial.mass_kg * world_com
    if total_mass <= 0.0:
        return 0.0, np.zeros(3, dtype=np.float64)
    return total_mass, weighted_pos / total_mass


def _usd_axis_token(axis_xyz: tuple[float, float, float]) -> tuple[str, float]:
    """Map a principal URDF axis vector to OpenUSD `("X"|"Y"|"Z", sign)`."""
    ax = np.asarray(axis_xyz, dtype=np.float64)
    idx = int(np.argmax(np.abs(ax)))
    token = ("X", "Y", "Z")[idx]
    sign = 1.0 if ax[idx] >= 0.0 else -1.0
    return token, sign


def _drive_gains_for_joint(joint_name: str, cfg: USDImportConfig) -> tuple[float, float]:
    if "ankle" in joint_name:
        return cfg.ankle_drive_stiffness, cfg.ankle_drive_damping
    if any(tag in joint_name for tag in ("hip", "knee")):
        return cfg.leg_drive_stiffness, cfg.leg_drive_damping
    return cfg.head_drive_stiffness, cfg.head_drive_damping


def _sanitize_usd_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"prim_{cleaned}"
    return cleaned


def _format_geom_usda(geom: URDFGeometry, prim_name: str, is_collision: bool, indent: str) -> list[str]:
    quat = _matrix_to_quat_wxyz(_rpy_to_matrix(geom.origin_rpy))
    api_line = ' (\n' + indent + '    prepend apiSchemas = ["PhysicsCollisionAPI"]\n' + indent + ')' if is_collision else ""
    lines: list[str] = []
    if geom.shape == "box":
        sx, sy, sz = geom.params
        lines.append(f'{indent}def Cube "{prim_name}"{api_line}')
        lines.append(f"{indent}{{")
        lines.append(f"{indent}    double size = 1.0")
        lines.append(f"{indent}    double3 xformOp:translate = ({geom.origin_xyz[0]:.6f}, {geom.origin_xyz[1]:.6f}, {geom.origin_xyz[2]:.6f})")
        lines.append(f"{indent}    quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})")
        lines.append(f"{indent}    float3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})")
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]')
    elif geom.shape == "cylinder":
        radius, length = geom.params
        lines.append(f'{indent}def Cylinder "{prim_name}"{api_line}')
        lines.append(f"{indent}{{")
        lines.append(f'{indent}    uniform token axis = "Z"')
        lines.append(f"{indent}    double radius = {radius:.6f}")
        lines.append(f"{indent}    double height = {length:.6f}")
        lines.append(f"{indent}    double3 xformOp:translate = ({geom.origin_xyz[0]:.6f}, {geom.origin_xyz[1]:.6f}, {geom.origin_xyz[2]:.6f})")
        lines.append(f"{indent}    quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})")
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')
    else:
        radius = geom.params[0]
        lines.append(f'{indent}def Sphere "{prim_name}"{api_line}')
        lines.append(f"{indent}{{")
        lines.append(f"{indent}    double radius = {radius:.6f}")
        lines.append(f"{indent}    double3 xformOp:translate = ({geom.origin_xyz[0]:.6f}, {geom.origin_xyz[1]:.6f}, {geom.origin_xyz[2]:.6f})")
        lines.append(f"{indent}    quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})")
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')

    if not is_collision:
        r, g, b, a = geom.rgba
        lines.append(f"{indent}    color3f[] primvars:displayColor = [({r:.4f}, {g:.4f}, {b:.4f})]")
        lines.append(f"{indent}    float[] primvars:displayOpacity = [{a:.4f}]")
    else:
        lines.append(f'{indent}    uniform token purpose = "guide"')
        lines.append(f"{indent}    bool physics:collisionEnabled = true")
    lines.append(f"{indent}}}")
    return lines


def compile_urdf_to_usda(
    model: URDFModel,
    config: USDImportConfig | None = None,
    joint_targets_rad: dict[str, float] | None = None,
) -> str:
    """Compile a `URDFModel` into valid ASCII OpenUSD (`#usda 1.0`) stage text."""
    cfg = config or USDImportConfig()
    targets = dict(DEFAULT_STANDING_JOINT_TARGETS_RAD)
    if joint_targets_rad:
        targets.update(joint_targets_rad)

    root_prim = _sanitize_usd_name(cfg.root_prim_name)
    base_tf = _se3(cfg.base_spawn_xyz, np.eye(3, dtype=np.float64))
    fk_world = compute_forward_kinematics(model, joint_positions={}, base_transform=base_tf)

    lines: list[str] = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root_prim}"',
        '    doc = "Auto-Lab Microduck 14-DoF Wet-Lab Courier Articulation compiled from URDF to OpenUSD (#usda 1.0). Schemas: UsdPhysics.Scene, UsdPhysics.ArticulationRootAPI, PhysxSchema.PhysxArticulationAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, UsdPhysics.CollisionAPI, UsdPhysics.RevoluteJoint, UsdPhysics.DriveAPI."',
        f"    kilogramsPerUnit = {cfg.kilograms_per_unit:.4f}",
        f"    metersPerUnit = {cfg.meters_per_unit:.4f}",
        "    timeCodesPerSecond = 60.0",
        f'    upAxis = "{cfg.up_axis}"',
        ")",
        "",
        'def PhysicsScene "PhysicsScene" (',
        '    prepend apiSchemas = ["PhysxSceneAPI"]',
        ")",
        "{",
        "    vector3f physics:gravityDirection = (0.0, 0.0, -1.0)",
        f"    float physics:gravityMagnitude = {cfg.gravity_mps2:.4f}",
        "    uint physxScene:timeStepsPerSecond = 240",
        "}",
        "",
        f'def Xform "{root_prim}" (',
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]',
        ")",
        "{",
        f'    custom string autolab:robotName = "{model.name}"',
        f"    custom int autolab:actuatedDofCount = {len(model.actuated_joints)}",
        f"    bool physxArticulation:enabledSelfCollisions = {'true' if cfg.enable_self_collisions else 'false'}",
        f"    int physxArticulation:solverPositionIterationCount = {cfg.solver_position_iterations}",
        f"    int physxArticulation:solverVelocityIterationCount = {cfg.solver_velocity_iterations}",
        "",
        '    def Scope "Links"',
        "    {",
    ]

    for lname, link in model.links.items():
        lprim = _sanitize_usd_name(lname)
        tf = fk_world[lname]
        pos = tf[:3, 3]
        quat = _matrix_to_quat_wxyz(tf[:3, :3])

        lines.append(f'        def Xform "{lprim}" (')
        lines.append('            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]')
        lines.append("        )")
        lines.append("        {")
        lines.append("            bool physics:rigidBodyEnabled = true")
        lines.append(f"            double3 xformOp:translate = ({pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f})")
        lines.append(f"            quatf xformOp:orient = ({quat[0]:.6f}, {quat[1]:.6f}, {quat[2]:.6f}, {quat[3]:.6f})")
        lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')

        if link.inertial is not None:
            eigvals, eigvecs = np.linalg.eigh(link.inertial.matrix_3x3())
            if np.linalg.det(eigvecs) < 0.0:
                eigvecs[:, 0] *= -1.0
            p_quat = _matrix_to_quat_wxyz(eigvecs)
            com = link.inertial.origin_xyz
            lines.append(f"            float physics:mass = {link.inertial.mass_kg:.6f}")
            lines.append(f"            point3f physics:centerOfMass = ({com[0]:.6f}, {com[1]:.6f}, {com[2]:.6f})")
            lines.append(
                f"            float3 physics:diagonalInertia = ({max(eigvals[0], 1e-8):.8f}, "
                f"{max(eigvals[1], 1e-8):.8f}, {max(eigvals[2], 1e-8):.8f})"
            )
            lines.append(
                f"            quatf physics:principalAxes = ({p_quat[0]:.6f}, {p_quat[1]:.6f}, "
                f"{p_quat[2]:.6f}, {p_quat[3]:.6f})"
            )

        if lname == "head_rgbd_tof_camera":
            lines.append('            custom token isaac:sensorType = "RGBD_TOF"')
            lines.append('            def Camera "RGBDTofSensor"')
            lines.append("            {")
            lines.append("                float focalLength = 18.0")
            lines.append("                float horizontalAperture = 20.955")
            lines.append("                float verticalAperture = 20.955")
            lines.append("                float2 clippingRange = (0.04, 12.0)")
            lines.append("            }")
        elif lname == "torso_imu_6axis":
            lines.append('            custom token isaac:sensorType = "IMU_6AXIS"')
        elif lname in ("left_foot_contact", "right_foot_contact"):
            lines.append('            custom token isaac:sensorType = "FOOT_CONTACT_PAD"')
        elif lname == "vial_backpack_link":
            lines.append("            custom int autolab:courierVialSlots = 4")
            lines.append("            custom bool autolab:hermeticSealLatch = true")

        if link.visuals:
            lines.append('            def Scope "Visuals"')
            lines.append("            {")
            for idx, v_geom in enumerate(link.visuals):
                lines.extend(_format_geom_usda(v_geom, f"Visual_{idx}", is_collision=False, indent="                "))
            lines.append("            }")

        if link.collisions:
            lines.append('            def Scope "Collisions"')
            lines.append("            {")
            for idx, c_geom in enumerate(link.collisions):
                lines.extend(_format_geom_usda(c_geom, f"Collider_{idx}", is_collision=True, indent="                "))
            lines.append("            }")

        lines.append("        }")

    lines.append("    }")
    lines.append("")
    lines.append('    def Scope "Joints"')
    lines.append("    {")

    for joint in model.joints:
        jprim = _sanitize_usd_name(joint.name)
        pprim = _sanitize_usd_name(joint.parent)
        cprim = _sanitize_usd_name(joint.child)
        q_local = _matrix_to_quat_wxyz(_rpy_to_matrix(joint.origin_rpy))

        if joint.joint_type == "fixed":
            lines.append(f'        def PhysicsFixedJoint "{jprim}"')
            lines.append("        {")
            lines.append(f"            rel physics:body0 = </{root_prim}/Links/{pprim}>")
            lines.append(f"            rel physics:body1 = </{root_prim}/Links/{cprim}>")
            lines.append(
                f"            point3f physics:localPos0 = ({joint.origin_xyz[0]:.6f}, "
                f"{joint.origin_xyz[1]:.6f}, {joint.origin_xyz[2]:.6f})"
            )
            lines.append(
                f"            quatf physics:localRot0 = ({q_local[0]:.6f}, {q_local[1]:.6f}, "
                f"{q_local[2]:.6f}, {q_local[3]:.6f})"
            )
            lines.append("            point3f physics:localPos1 = (0.0, 0.0, 0.0)")
            lines.append("            quatf physics:localRot1 = (1.0, 0.0, 0.0, 0.0)")
            lines.append("        }")
        elif joint.joint_type == "revolute":
            axis_token, sign = _usd_axis_token(joint.axis_xyz)
            if sign >= 0.0:
                lower_deg = math.degrees(joint.lower_rad)
                upper_deg = math.degrees(joint.upper_rad)
                target_deg = math.degrees(float(targets.get(joint.name, 0.0)))
            else:
                lower_deg = math.degrees(-joint.upper_rad)
                upper_deg = math.degrees(-joint.lower_rad)
                target_deg = math.degrees(-float(targets.get(joint.name, 0.0)))

            kp, kd = _drive_gains_for_joint(joint.name, cfg)
            lines.append(f'        def PhysicsRevoluteJoint "{jprim}" (')
            lines.append('            prepend apiSchemas = ["PhysicsDriveAPI:angular"]')
            lines.append("        )")
            lines.append("        {")
            lines.append(f'            uniform token physics:axis = "{axis_token}"')
            lines.append(f"            rel physics:body0 = </{root_prim}/Links/{pprim}>")
            lines.append(f"            rel physics:body1 = </{root_prim}/Links/{cprim}>")
            lines.append(
                f"            point3f physics:localPos0 = ({joint.origin_xyz[0]:.6f}, "
                f"{joint.origin_xyz[1]:.6f}, {joint.origin_xyz[2]:.6f})"
            )
            lines.append(
                f"            quatf physics:localRot0 = ({q_local[0]:.6f}, {q_local[1]:.6f}, "
                f"{q_local[2]:.6f}, {q_local[3]:.6f})"
            )
            lines.append("            point3f physics:localPos1 = (0.0, 0.0, 0.0)")
            lines.append("            quatf physics:localRot1 = (1.0, 0.0, 0.0, 0.0)")
            lines.append(f"            float physics:lowerLimit = {lower_deg:.4f}")
            lines.append(f"            float physics:upperLimit = {upper_deg:.4f}")
            lines.append('            uniform token drive:angular:physics:type = "force"')
            lines.append(f"            float drive:angular:physics:stiffness = {kp:.4f}")
            lines.append(f"            float drive:angular:physics:damping = {kd:.4f}")
            lines.append(f"            float drive:angular:physics:maxForce = {joint.effort_nm:.4f}")
            lines.append(f"            float drive:angular:physics:targetPosition = {target_deg:.4f}")
            lines.append(f"            custom float urdf:maxVelocityRadPerSec = {joint.velocity_rad_s:.4f}")
            lines.append("        }")
        else:
            raise ValueError(f"Unsupported joint type for OpenUSD export: {joint.joint_type}")

    lines.append("    }")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def export_urdf_to_usda(
    output_usda_path: str | Path,
    urdf_path: str | Path | None = None,
    config: USDImportConfig | None = None,
) -> tuple[URDFModel, Path]:
    """Parse URDF from disk and write compiled `#usda 1.0` OpenUSD stage to `output_usda_path`."""
    model = parse_urdf_file(urdf_path)
    usda_text = compile_urdf_to_usda(model, config=config)
    out_path = Path(output_usda_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(usda_text, encoding="utf-8")
    return model, out_path


def inspect_usda_stage_text(usda_text: str) -> dict[str, Any]:
    """Perform structural syntax and schema inspection on ASCII OpenUSD (`#usda 1.0`) text."""
    stripped = usda_text.lstrip()
    has_header = stripped.startswith("#usda 1.0")
    open_curly = usda_text.count("{")
    close_curly = usda_text.count("}")
    open_paren = usda_text.count("(")
    close_paren = usda_text.count(")")
    revolute_joints = re.findall(r'def PhysicsRevoluteJoint "([^"]+)"', usda_text)
    fixed_joints = re.findall(r'def PhysicsFixedJoint "([^"]+)"', usda_text)
    lower_limits = {
        m.group(1): float(m.group(2))
        for m in re.finditer(
            r'def PhysicsRevoluteJoint "([^"]+)".*?float physics:lowerLimit = ([-+0-9.]+)',
            usda_text,
            flags=re.DOTALL,
        )
    }
    upper_limits = {
        m.group(1): float(m.group(2))
        for m in re.finditer(
            r'def PhysicsRevoluteJoint "([^"]+)".*?float physics:upperLimit = ([-+0-9.]+)',
            usda_text,
            flags=re.DOTALL,
        )
    }
    return {
        "has_usda_1_0_header": has_header,
        "balanced_braces": open_curly == close_curly and open_curly > 0,
        "balanced_parens": open_paren == close_paren and open_paren > 0,
        "has_physics_scene": 'def PhysicsScene "PhysicsScene"' in usda_text,
        "has_articulation_root_api": '"PhysicsArticulationRootAPI"' in usda_text,
        "has_physx_articulation_api": '"PhysxArticulationAPI"' in usda_text,
        "has_rigid_body_api": '"PhysicsRigidBodyAPI"' in usda_text,
        "has_mass_api": '"PhysicsMassAPI"' in usda_text,
        "has_collision_api": '"PhysicsCollisionAPI"' in usda_text,
        "has_drive_api": '"PhysicsDriveAPI:angular"' in usda_text,
        "revolute_joint_names": revolute_joints,
        "fixed_joint_names": fixed_joints,
        "revolute_lower_limits_deg": lower_limits,
        "revolute_upper_limits_deg": upper_limits,
    }


def _compute_world_aabb(
    link_tf: np.ndarray,
    geom: URDFGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space axis-aligned bounding box `(min_xyz, max_xyz)` of a link collider."""
    g_tf = link_tf @ _se3(geom.origin_xyz, _rpy_to_matrix(geom.origin_rpy))
    center = g_tf[:3, 3]
    rot_abs = np.abs(g_tf[:3, :3])
    half_local = np.asarray(geom.half_extents_local(), dtype=np.float64)
    half_world = rot_abs @ half_local
    return center - half_world, center + half_world


def _aabb_signed_clearance(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> float:
    """Euclidean separation (> 0) or penetration depth (< 0) between two 3D AABBs."""
    sep = np.maximum(0.0, np.maximum(a_min - b_max, b_min - a_max))
    if float(np.any(sep > 0.0)):
        return float(np.linalg.norm(sep))
    overlap = np.minimum(a_max, b_max) - np.maximum(a_min, b_min)
    return -float(np.min(overlap))


def validate_imported_articulation(
    model: URDFModel,
    usda_text: str | None = None,
    standing_pose_rad: dict[str, float] | None = None,
    required_sensors: tuple[str, ...] = REQUIRED_SENSOR_FRAMES,
) -> ArticulationValidationReport:
    """Run Isaac Sim Test-Stand 'Snap-to-Limits', inertia, CoM, clearance, and sensor checks."""
    violations: list[str] = []
    compiled_usda = usda_text if usda_text is not None else compile_urdf_to_usda(model)
    usda_info = inspect_usda_stage_text(compiled_usda)

    schema_ok = all(
        [
            usda_info["has_usda_1_0_header"],
            usda_info["balanced_braces"],
            usda_info["balanced_parens"],
            usda_info["has_physics_scene"],
            usda_info["has_articulation_root_api"],
            usda_info["has_physx_articulation_api"],
            usda_info["has_rigid_body_api"],
            usda_info["has_mass_api"],
            usda_info["has_collision_api"],
            usda_info["has_drive_api"],
        ]
    )
    if not schema_ok:
        violations.append("OpenUSD stage missing required UsdPhysics/PhysxSchema headers or unbalanced blocks")

    # 1. Positive-definite link masses & inertia tensors + triangle inequalities
    inertias_ok = True
    for lname, link in model.links.items():
        if link.inertial is None:
            inertias_ok = False
            violations.append(f"Link {lname!r} missing <inertial> definition")
            continue
        if link.inertial.mass_kg <= 0.0 or not math.isfinite(link.inertial.mass_kg):
            inertias_ok = False
            violations.append(f"Link {lname!r} has non-positive mass {link.inertial.mass_kg}")
        imat = link.inertial.matrix_3x3()
        eigvals = np.linalg.eigvalsh(imat)
        if float(np.min(eigvals)) <= 0.0 or not np.all(np.isfinite(eigvals)):
            inertias_ok = False
            violations.append(f"Link {lname!r} inertia tensor is not positive-definite: eigvals={eigvals.tolist()}")
        else:
            e0, e1, e2 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
            if (e0 + e1) <= e2 * 0.999:
                inertias_ok = False
                violations.append(
                    f"Link {lname!r} violates rigid-body principal inertia triangle inequality ({e0} + {e1} <= {e2})"
                )

    # 2. Joint limit non-degeneracy & Isaac Sim Test-Stand "Snap-to-Limits" FK sweep
    q_stand = dict(DEFAULT_STANDING_JOINT_TARGETS_RAD)
    if standing_pose_rad:
        q_stand.update(standing_pose_rad)

    snap_valid = True
    poses_checked = 0
    for joint in model.actuated_joints:
        if joint.lower_rad >= joint.upper_rad or not (
            math.isfinite(joint.lower_rad) and math.isfinite(joint.upper_rad)
        ):
            snap_valid = False
            violations.append(
                f"Joint {joint.name!r} has degenerate limits [{joint.lower_rad}, {joint.upper_rad}]"
            )
        if joint.effort_nm <= 0.0 or joint.velocity_rad_s <= 0.0:
            snap_valid = False
            violations.append(
                f"Joint {joint.name!r} has non-positive effort={joint.effort_nm} or velocity={joint.velocity_rad_s}"
            )

        jprim = _sanitize_usd_name(joint.name)
        if jprim in usda_info["revolute_lower_limits_deg"]:
            usd_lo = usda_info["revolute_lower_limits_deg"][jprim]
            usd_hi = usda_info["revolute_upper_limits_deg"][jprim]
            if usd_lo >= usd_hi or abs((usd_hi - usd_lo) - math.degrees(joint.upper_rad - joint.lower_rad)) > 1e-2:
                snap_valid = False
                violations.append(f"USD degree limits mismatch URDF radian range on joint {joint.name!r}")

        mid = 0.5 * (joint.lower_rad + joint.upper_rad)
        for snap_angle in (joint.lower_rad, mid, joint.upper_rad):
            test_q = dict(q_stand)
            test_q[joint.name] = snap_angle
            tfs = compute_forward_kinematics(model, test_q)
            poses_checked += 1
            for lname, tf in tfs.items():
                if not np.all(np.isfinite(tf)):
                    snap_valid = False
                    violations.append(f"Non-finite FK transform at {joint.name}={snap_angle:.3f} on {lname}")
                    break
                rot = tf[:3, :3]
                ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
                det_err = abs(float(np.linalg.det(rot)) - 1.0)
                if ortho_err > 1e-6 or det_err > 1e-6:
                    snap_valid = False
                    violations.append(f"SO(3) drift at {joint.name}={snap_angle:.3f} on {lname}")
                    break

    # 3. Standing CoM & bipedal foot support-polygon check
    fk_stand_raw = compute_forward_kinematics(model, q_stand)
    # Shift base vertically so foot contact frames rest on z = 0.0 m
    foot_z_vals = [
        float(fk_stand_raw[sname][2, 3])
        for sname in ("left_foot_contact", "right_foot_contact")
        if sname in fk_stand_raw
    ]
    z_shift = -min(foot_z_vals) if foot_z_vals else 0.0
    fk_stand = compute_forward_kinematics(
        model,
        q_stand,
        base_transform=_se3((0.0, 0.0, z_shift), np.eye(3, dtype=np.float64)),
    )
    total_mass, com_vec = compute_whole_body_com(model, fk_stand)

    # Support polygon from left & right foot colliders
    foot_aabbs: list[tuple[np.ndarray, np.ndarray]] = []
    for foot_name in ("left_foot_link", "right_foot_link"):
        if foot_name in model.links and model.links[foot_name].collisions:
            for c_geom in model.links[foot_name].collisions:
                foot_aabbs.append(_compute_world_aabb(fk_stand[foot_name], c_geom))

    if foot_aabbs:
        sup_min_x = min(float(b[0][0]) for b in foot_aabbs)
        sup_max_x = max(float(b[1][0]) for b in foot_aabbs)
        sup_min_y = min(float(b[0][1]) for b in foot_aabbs)
        sup_max_y = max(float(b[1][1]) for b in foot_aabbs)
        margins = (
            float(com_vec[0]) - sup_min_x,
            sup_max_x - float(com_vec[0]),
            float(com_vec[1]) - sup_min_y,
            sup_max_y - float(com_vec[1]),
        )
        com_margin = min(margins)
        com_inside = com_margin > 0.0
        if not com_inside:
            violations.append(
                f"Standing CoM ({com_vec[0]:.4f}, {com_vec[1]:.4f}) falls outside foot support polygon "
                f"[{sup_min_x:.4f}, {sup_max_x:.4f}] x [{sup_min_y:.4f}, {sup_max_y:.4f}]"
            )
    else:
        com_margin = -1.0
        com_inside = False
        violations.append("Missing foot collision geometry for support-polygon evaluation")

    # 4. Non-adjacent link collision clearance in standing pose
    adjacent_pairs: set[frozenset[str]] = set()
    parent_of: dict[str, str] = {}
    for joint in model.joints:
        adjacent_pairs.add(frozenset((joint.parent, joint.child)))
        parent_of[joint.child] = joint.parent
    # Two-hop kinematic neighbors around compact spherical/universal hip & head wrists
    for child, par in parent_of.items():
        if par in parent_of:
            adjacent_pairs.add(frozenset((child, parent_of[par])))

    collider_links = [lname for lname, lk in model.links.items() if lk.collisions]
    min_clearance = float("inf")
    for i, la in enumerate(collider_links):
        for lb in collider_links[i + 1 :]:
            if frozenset((la, lb)) in adjacent_pairs:
                continue
            for ga in model.links[la].collisions:
                a_min, a_max = _compute_world_aabb(fk_stand[la], ga)
                for gb in model.links[lb].collisions:
                    b_min, b_max = _compute_world_aabb(fk_stand[lb], gb)
                    clr = _aabb_signed_clearance(a_min, a_max, b_min, b_max)
                    if clr < min_clearance:
                        min_clearance = clr
                    if clr <= 0.0:
                        violations.append(
                            f"Self-collision overlap ({clr:.5f} m) between non-adjacent links {la!r} and {lb!r}"
                        )
    if not math.isfinite(min_clearance):
        min_clearance = 0.0

    # 5. Onboard sensor mounts check
    verified_sensors: list[str] = []
    for sname in required_sensors:
        if sname in model.links and sname in fk_stand and np.all(np.isfinite(fk_stand[sname])):
            verified_sensors.append(sname)
        else:
            violations.append(f"Missing or disconnected required onboard sensor frame: {sname!r}")

    passed = (
        len(violations) == 0
        and schema_ok
        and inertias_ok
        and snap_valid
        and com_inside
        and min_clearance > 0.0
        and len(verified_sensors) == len(required_sensors)
    )
    return ArticulationValidationReport(
        passed=passed,
        robot_name=model.name,
        root_link=model.root_link,
        actuated_dof_count=len(model.actuated_joints),
        total_mass_kg=float(total_mass),
        standing_com_xyz_m=(float(com_vec[0]), float(com_vec[1]), float(com_vec[2])),
        com_inside_support_polygon=com_inside,
        com_support_margin_m=float(com_margin),
        snap_to_limits_poses_checked=poses_checked,
        snap_to_limits_all_valid=snap_valid,
        all_inertias_positive_definite=inertias_ok,
        min_nonadjacent_clearance_m=float(min_clearance),
        mounted_sensors_verified=tuple(verified_sensors),
        usda_schema_checks_passed=schema_ok,
        violations=tuple(violations),
    )
