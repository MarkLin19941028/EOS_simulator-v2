"""Domain data models for wafer geometry, dispense arms, machine configs, fluids, and recipes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.units import (
    SpinDirection,
    mm_to_m,
    mms_to_ms,
    mn_per_m_to_n_per_m,
    mpa_s_to_pa_s,
    um_to_m,
)

SpinMode = Literal["Simple", "Speed Ramp"]
Point2D = tuple[float, float]


def normalize_angle_diff_rad(target_rad: float, source_rad: float) -> float:
    """Return the signed shortest angular difference (target - source) in [-pi, pi)."""
    return (target_rad - source_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class WaferGeometrySI:
    """SI-unit wafer geometry passed into physics kernels."""

    diameter_m: float
    radius_m: float
    notch_depth_m: float
    notch_half_width_m: float


@dataclass(frozen=True)
class WaferGeometry:
    """Physical geometry of the rotating silicon wafer (engineering units: mm)."""

    diameter_mm: float = 300.0
    notch_depth_mm: float = 15.0
    notch_half_width_mm: float = 7.5

    def __post_init__(self) -> None:
        if self.diameter_mm <= 0.0:
            raise ValueError(f"diameter_mm must be > 0, got {self.diameter_mm}")
        if self.notch_depth_mm < 0.0:
            raise ValueError(f"notch_depth_mm must be >= 0, got {self.notch_depth_mm}")
        if self.notch_half_width_mm < 0.0:
            raise ValueError(f"notch_half_width_mm must be >= 0, got {self.notch_half_width_mm}")

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def radius_m(self) -> float:
        return mm_to_m(self.radius_mm)

    def to_si(self) -> WaferGeometrySI:
        """Convert wafer geometry into SI units (meters)."""
        return WaferGeometrySI(
            diameter_m=mm_to_m(self.diameter_mm),
            radius_m=mm_to_m(self.radius_mm),
            notch_depth_m=mm_to_m(self.notch_depth_mm),
            notch_half_width_m=mm_to_m(self.notch_half_width_mm),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaferGeometry:
        defaults = cls()
        return cls(
            diameter_mm=float(data.get("diameter_mm", defaults.diameter_mm)),
            notch_depth_mm=float(data.get("notch_depth_mm", defaults.notch_depth_mm)),
            notch_half_width_mm=float(
                data.get("notch_half_width_mm", defaults.notch_half_width_mm)
            ),
        )

    def valid_radius_mm(self, edge_exclusion_mm: float = 0.0) -> float:
        """Return effective valid wafer radius after subtracting edge exclusion (mm)."""
        return max(0.0, self.radius_mm - float(edge_exclusion_mm))

    def valid_radius_m(self, edge_exclusion_mm: float = 0.0) -> float:
        """Return effective valid wafer radius in meters."""
        return mm_to_m(self.valid_radius_mm(edge_exclusion_mm))

    def notch_coords_mm(self, wafer_angle_rad: float = 0.0) -> NDArray[np.float64]:
        """Return the 3 notch triangle vertices in chamber coordinates (mm)."""
        r = self.radius_mm
        d = self.notch_depth_mm
        hw = self.notch_half_width_mm
        base = np.array([[r, 0.0], [r - d, hw], [r - d, -hw]], dtype=np.float64)
        c = math.cos(wafer_angle_rad)
        s = math.sin(wafer_angle_rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return base @ rot.T


@dataclass(frozen=True)
class FluidPropertiesSI:
    """SI-unit fluid properties passed to continuum physics kernels."""

    name: str
    density_kg_m3: float
    viscosity_pa_s: float
    surface_tension_n_m: float
    evaporation_rate_m_s: float
    conductivity_s_m: float
    relative_permittivity: float


@dataclass
class FluidProperties:
    """Per-process fluid physical properties in engineering/UI units."""

    name: str = "DIW"
    density_kg_m3: float = 998.0
    viscosity_mpa_s: float = 1.0
    surface_tension_mn_m: float = 72.8
    evaporation_rate_um_s: float = 0.3
    conductivity_s_m: float = 5.0e-12
    relative_permittivity: float = 80.0

    def __post_init__(self) -> None:
        if self.density_kg_m3 <= 0.0:
            raise ValueError(f"density_kg_m3 must be > 0, got {self.density_kg_m3}")
        if self.viscosity_mpa_s <= 0.0:
            raise ValueError(f"viscosity_mpa_s must be > 0, got {self.viscosity_mpa_s}")
        if self.surface_tension_mn_m < 0.0:
            raise ValueError(f"surface_tension_mn_m must be >= 0, got {self.surface_tension_mn_m}")
        if self.evaporation_rate_um_s < 0.0:
            raise ValueError(
                f"evaporation_rate_um_s must be >= 0, got {self.evaporation_rate_um_s}"
            )
        if self.conductivity_s_m < 0.0:
            raise ValueError(f"conductivity_s_m must be >= 0, got {self.conductivity_s_m}")
        if self.relative_permittivity < 1.0:
            raise ValueError(
                f"relative_permittivity must be >= 1.0, got {self.relative_permittivity}"
            )

    def copy(self) -> FluidProperties:
        return replace(self)

    def cache_key(self) -> tuple[Any, ...]:
        """Return a hashable key capturing all physical fluid properties."""
        return (
            self.name,
            self.density_kg_m3,
            self.viscosity_mpa_s,
            self.surface_tension_mn_m,
            self.evaporation_rate_um_s,
            self.conductivity_s_m,
            self.relative_permittivity,
        )

    def to_si(self) -> FluidPropertiesSI:
        """Convert fluid properties into SI units."""
        return FluidPropertiesSI(
            name=self.name,
            density_kg_m3=float(self.density_kg_m3),
            viscosity_pa_s=mpa_s_to_pa_s(self.viscosity_mpa_s),
            surface_tension_n_m=mn_per_m_to_n_per_m(self.surface_tension_mn_m),
            evaporation_rate_m_s=um_to_m(self.evaporation_rate_um_s),
            conductivity_s_m=float(self.conductivity_s_m),
            relative_permittivity=float(self.relative_permittivity),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FluidProperties:
        defaults = cls()
        return cls(
            name=str(data.get("name", defaults.name)),
            density_kg_m3=float(data.get("density_kg_m3", defaults.density_kg_m3)),
            viscosity_mpa_s=float(data.get("viscosity_mpa_s", defaults.viscosity_mpa_s)),
            surface_tension_mn_m=float(
                data.get("surface_tension_mn_m", defaults.surface_tension_mn_m)
            ),
            evaporation_rate_um_s=float(
                data.get("evaporation_rate_um_s", defaults.evaporation_rate_um_s)
            ),
            conductivity_s_m=float(data.get("conductivity_s_m", defaults.conductivity_s_m)),
            relative_permittivity=float(
                data.get("relative_permittivity", defaults.relative_permittivity)
            ),
        )

    @classmethod
    def diw(cls) -> FluidProperties:
        """Deionized water preset at ~20 C."""
        return cls(
            name="DIW",
            density_kg_m3=998.0,
            viscosity_mpa_s=1.0,
            surface_tension_mn_m=72.8,
            evaporation_rate_um_s=0.3,
            conductivity_s_m=5.0e-12,
            relative_permittivity=80.0,
        )

    @classmethod
    def ipa(cls) -> FluidProperties:
        """Isopropyl alcohol preset (low surface tension, volatile)."""
        return cls(
            name="IPA",
            density_kg_m3=786.0,
            viscosity_mpa_s=2.4,
            surface_tension_mn_m=21.7,
            evaporation_rate_um_s=3.0,
            conductivity_s_m=6.0e-6,
            relative_permittivity=18.0,
        )

    @classmethod
    def dhf(cls) -> FluidProperties:
        """Dilute hydrofluoric acid preset (aqueous etch chemical)."""
        return cls(
            name="DHF",
            density_kg_m3=1005.0,
            viscosity_mpa_s=1.05,
            surface_tension_mn_m=72.0,
            evaporation_rate_um_s=0.3,
            conductivity_s_m=1.0e-2,
            relative_permittivity=80.0,
        )


@dataclass(frozen=True)
class DispenseArm:
    """Circular-arc dispense arm geometry in the stationary chamber frame (mm)."""

    arm_id: int
    pivot_mm: Point2D
    home_mm: Point2D
    arm_length_mm: float
    p_start_mm: Point2D
    p_end_mm: Point2D

    def __post_init__(self) -> None:
        if self.arm_id not in (1, 2, 3):
            raise ValueError(f"arm_id must be 1, 2, or 3, got {self.arm_id}")
        if self.arm_length_mm <= 0.0:
            raise ValueError(f"arm_length_mm must be > 0, got {self.arm_length_mm}")

    @property
    def pivot_np(self) -> NDArray[np.float64]:
        return np.array(self.pivot_mm, dtype=np.float64)

    @property
    def home_np(self) -> NDArray[np.float64]:
        return np.array(self.home_mm, dtype=np.float64)

    @property
    def theta_start_rad(self) -> float:
        return math.atan2(
            self.p_start_mm[1] - self.pivot_mm[1],
            self.p_start_mm[0] - self.pivot_mm[0],
        )

    @property
    def theta_end_rad(self) -> float:
        return math.atan2(
            self.p_end_mm[1] - self.pivot_mm[1],
            self.p_end_mm[0] - self.pivot_mm[0],
        )

    @property
    def sweep_angle_diff_rad(self) -> float:
        return normalize_angle_diff_rad(self.theta_end_rad, self.theta_start_rad)

    @property
    def arc_length_mm(self) -> float:
        return self.arm_length_mm * abs(self.sweep_angle_diff_rad)

    @property
    def home_angle_rad(self) -> float:
        return math.atan2(
            self.home_mm[1] - self.pivot_mm[1],
            self.home_mm[0] - self.pivot_mm[0],
        )

    @property
    def center_angle_rad(self) -> float:
        return math.atan2(-self.pivot_mm[1], -self.pivot_mm[0])

    @property
    def center_coords_mm(self) -> NDArray[np.float64]:
        return self.angle_to_coords_mm(self.center_angle_rad)

    @property
    def center_pos_percent(self) -> float:
        angle_diff = self.sweep_angle_diff_rad
        if abs(angle_diff) < 1e-12:
            return 0.0
        center_offset = normalize_angle_diff_rad(self.center_angle_rad, self.theta_start_rad)
        ratio = max(0.0, min(1.0, center_offset / angle_diff))
        return ratio * 200.0 - 100.0

    def max_percent_speed(self, max_nozzle_speed_mms: float) -> float:
        """Return max sweep speed in arc-percent per second for a nozzle linear speed limit."""
        arc_len = self.arc_length_mm
        if arc_len <= 0.0:
            return 0.0
        return (float(max_nozzle_speed_mms) / arc_len) * 200.0

    def angle_to_coords_mm(self, angle_rad: float) -> NDArray[np.float64]:
        """Convert an arm pivot angle (rad) to chamber coordinates (mm)."""
        x = self.pivot_mm[0] + self.arm_length_mm * math.cos(angle_rad)
        y = self.pivot_mm[1] + self.arm_length_mm * math.sin(angle_rad)
        return np.array([x, y], dtype=np.float64)

    def coords_to_angle_rad(self, coords_mm: NDArray[np.float64] | Point2D) -> float:
        """Compute the pivot angle (rad) for chamber coordinates (mm)."""
        return math.atan2(
            float(coords_mm[1]) - self.pivot_mm[1],
            float(coords_mm[0]) - self.pivot_mm[0],
        )

    def percent_to_angle_rad(self, percent: float) -> float:
        """Map arc percent in [-100, 100] linearly in angle between p_start and p_end."""
        ratio = (float(percent) + 100.0) / 200.0
        return self.theta_start_rad + ratio * self.sweep_angle_diff_rad

    def percent_to_coords_mm(self, percent: float) -> NDArray[np.float64]:
        """Map arc percent in [-100, 100] to chamber coordinates (mm) on the arm arc."""
        return self.angle_to_coords_mm(self.percent_to_angle_rad(percent))

    def interpolate_angle_coords_mm(
        self, start_angle_rad: float, end_angle_rad: float, progress_ratio: float
    ) -> NDArray[np.float64]:
        """Interpolate along the circular arc between two pivot angles."""
        ratio = max(0.0, min(1.0, float(progress_ratio)))
        angle_diff = normalize_angle_diff_rad(end_angle_rad, start_angle_rad)
        return self.angle_to_coords_mm(start_angle_rad + ratio * angle_diff)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "pivot_mm": list(self.pivot_mm),
            "home_mm": list(self.home_mm),
            "arm_length_mm": self.arm_length_mm,
            "p_start_mm": list(self.p_start_mm),
            "p_end_mm": list(self.p_end_mm),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DispenseArm:
        pivot = data["pivot_mm"]
        home = data["home_mm"]
        p_start = data["p_start_mm"]
        p_end = data["p_end_mm"]
        return cls(
            arm_id=int(data["arm_id"]),
            pivot_mm=(float(pivot[0]), float(pivot[1])),
            home_mm=(float(home[0]), float(home[1])),
            arm_length_mm=float(data["arm_length_mm"]),
            p_start_mm=(float(p_start[0]), float(p_start[1])),
            p_end_mm=(float(p_end[0]), float(p_end[1])),
        )


def _default_arms() -> dict[int, DispenseArm]:
    return {
        1: DispenseArm(
            arm_id=1,
            pivot_mm=(-278.0, -220.5),
            home_mm=(-248.309, 133.086),
            arm_length_mm=354.83,
            p_start_mm=(-115.948, 95.163),
            p_end_mm=(66.267, -134.568),
        ),
        2: DispenseArm(
            arm_id=2,
            pivot_mm=(278.0, -220.5),
            home_mm=(248.926, 133.137),
            arm_length_mm=354.83,
            p_start_mm=(115.948, 95.163),
            p_end_mm=(-66.267, -134.568),
        ),
        3: DispenseArm(
            arm_id=3,
            pivot_mm=(185.3, -326.0),
            home_mm=(-150.0, -158.075),
            arm_length_mm=375.0,
            p_start_mm=(-112.95720518685695, -98.69483165989139),
            p_end_mm=(142.59091432950606, 46.55997369710882),
        ),
    }


@dataclass(frozen=True)
class MachineConfigSI:
    """SI-unit machine geometry and speed limits passed to physics kernels."""

    name: str
    max_nozzle_speed_ms: float
    wafer: WaferGeometrySI
    nozzle_radius_m: float
    nozzle_z_height_m: float


@dataclass(frozen=True)
class MachineConfig:
    """Hardware geometry and speed limits for a single-wafer wet-processing tool."""

    name: str = "EOS"
    max_nozzle_speed_mms: float = 250.0
    wafer: WaferGeometry = field(default_factory=WaferGeometry)
    arms: dict[int, DispenseArm] = field(default_factory=_default_arms)
    nozzle_radius_mm: float = 2.0
    nozzle_z_height_mm: float = 15.0

    def __post_init__(self) -> None:
        if self.max_nozzle_speed_mms <= 0.0:
            raise ValueError(
                f"max_nozzle_speed_mms must be > 0, got {self.max_nozzle_speed_mms}"
            )
        if self.nozzle_radius_mm <= 0.0:
            raise ValueError(f"nozzle_radius_mm must be > 0, got {self.nozzle_radius_mm}")
        if self.nozzle_z_height_mm < 0.0:
            raise ValueError(f"nozzle_z_height_mm must be >= 0, got {self.nozzle_z_height_mm}")
        for arm_id, arm in self.arms.items():
            if arm.arm_id != arm_id:
                raise ValueError(
                    f"Arm key {arm_id} does not match DispenseArm.arm_id {arm.arm_id}"
                )

    @classmethod
    def eos(cls) -> MachineConfig:
        """Default EOS tool preset (250 mm/s max nozzle speed)."""
        return cls(name="EOS", max_nozzle_speed_mms=250.0)

    @classmethod
    def dns(cls) -> MachineConfig:
        """Default DNS tool preset (366 mm/s max nozzle speed)."""
        return cls(name="DNS", max_nozzle_speed_mms=366.0)

    def with_max_nozzle_speed(
        self, max_nozzle_speed_mms: float, name: str | None = None
    ) -> MachineConfig:
        """Return a copy of this MachineConfig with an updated speed limit."""
        return replace(
            self,
            name=name if name is not None else self.name,
            max_nozzle_speed_mms=float(max_nozzle_speed_mms),
        )

    def to_si(self) -> MachineConfigSI:
        """Convert machine geometry and speed limits into SI units."""
        return MachineConfigSI(
            name=self.name,
            max_nozzle_speed_ms=mms_to_ms(self.max_nozzle_speed_mms),
            wafer=self.wafer.to_si(),
            nozzle_radius_m=mm_to_m(self.nozzle_radius_mm),
            nozzle_z_height_m=mm_to_m(self.nozzle_z_height_mm),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_nozzle_speed_mms": self.max_nozzle_speed_mms,
            "wafer": asdict(self.wafer),
            "nozzle_radius_mm": self.nozzle_radius_mm,
            "nozzle_z_height_mm": self.nozzle_z_height_mm,
            "arms": {str(arm_id): arm.to_dict() for arm_id, arm in self.arms.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MachineConfig:
        wafer_data = data.get("wafer", {})
        arms_raw = data.get("arms")
        if arms_raw is not None:
            arms = {int(k): DispenseArm.from_dict(v) for k, v in arms_raw.items()}
        else:
            arms = _default_arms()
        return cls(
            name=str(data.get("name", "EOS")),
            max_nozzle_speed_mms=float(data.get("max_nozzle_speed_mms", 250.0)),
            wafer=WaferGeometry.from_dict(wafer_data),
            arms=arms,
            nozzle_radius_mm=float(data.get("nozzle_radius_mm", 2.0)),
            nozzle_z_height_mm=float(data.get("nozzle_z_height_mm", 15.0)),
        )


@dataclass(frozen=True)
class Step:
    """Single waypoint along a DispenseArm sweep arc."""

    pos: float
    speed: float

    def __post_init__(self) -> None:
        if not (-100.0 <= self.pos <= 100.0):
            raise ValueError(f"Step pos must be in [-100, 100], got {self.pos}")
        if not (0.0 <= self.speed <= 100.0):
            raise ValueError(f"Step speed must be in [0, 100], got {self.speed}")


@dataclass(frozen=True)
class SpinParams:
    """Wafer spin profile within a Process ('Simple' constant RPM or 'Speed Ramp')."""

    mode: SpinMode = "Simple"
    rpm: float = 300.0
    start_rpm: float = 0.0
    end_rpm: float = 300.0

    def __post_init__(self) -> None:
        if self.mode not in ("Simple", "Speed Ramp"):
            raise ValueError(f"SpinParams mode must be 'Simple' or 'Speed Ramp', got {self.mode!r}")
        if self.rpm < 0.0 or self.start_rpm < 0.0 or self.end_rpm < 0.0:
            raise ValueError("RPM values must be >= 0")

    def rpm_at_time(self, time_in_proc_s: float, total_duration_s: float) -> float:
        """Evaluate wafer spin speed (RPM) at elapsed time within the process."""
        if self.mode == "Simple":
            return float(self.rpm)
        if total_duration_s <= 0.0:
            return float(self.start_rpm)
        frac = max(0.0, min(1.0, float(time_in_proc_s) / float(total_duration_s)))
        return float(self.start_rpm) + (float(self.end_rpm) - float(self.start_rpm)) * frac

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpinParams:
        defaults = cls()
        return cls(
            mode=data.get("mode", defaults.mode),
            rpm=float(data.get("rpm", defaults.rpm)),
            start_rpm=float(data.get("start_rpm", defaults.start_rpm)),
            end_rpm=float(data.get("end_rpm", defaults.end_rpm)),
        )


@dataclass
class Process:
    """A single process segment inside a Recipe with its own FluidProperties."""

    arm_id: int
    flow_rate_ml_min: float
    total_duration_s: float
    spin_params: SpinParams = field(default_factory=SpinParams)
    start_from_center: bool = False
    steps: list[Step] = field(default_factory=list)
    fluid: FluidProperties = field(default_factory=FluidProperties.diw)

    def __post_init__(self) -> None:
        if self.arm_id not in (0, 1, 2, 3):
            raise ValueError(f"arm_id must be 0 (None/Dry) or 1, 2, 3, got {self.arm_id}")
        if self.flow_rate_ml_min < 0.0:
            raise ValueError(f"flow_rate_ml_min must be >= 0, got {self.flow_rate_ml_min}")
        if self.total_duration_s <= 0.0:
            raise ValueError(f"total_duration_s must be > 0, got {self.total_duration_s}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "flow_rate_ml_min": self.flow_rate_ml_min,
            "total_duration_s": self.total_duration_s,
            "spin_params": asdict(self.spin_params),
            "start_from_center": self.start_from_center,
            "steps": [asdict(s) for s in self.steps],
            "fluid": self.fluid.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Process:
        sp = data.get("spin_params", {})
        return cls(
            arm_id=int(data["arm_id"]),
            flow_rate_ml_min=float(data["flow_rate_ml_min"]),
            total_duration_s=float(data["total_duration_s"]),
            spin_params=SpinParams.from_dict(sp),
            start_from_center=bool(data.get("start_from_center", False)),
            steps=[Step(pos=float(s["pos"]), speed=float(s["speed"])) for s in data.get("steps", [])],
            fluid=FluidProperties.from_dict(data["fluid"]) if "fluid" in data else FluidProperties.diw(),
        )


@dataclass
class Recipe:
    """Ordered sequence of Process segments sharing a global wafer spin direction."""

    processes: list[Process]
    spin_dir: SpinDirection = "ccw"
    name: str = "Untitled"

    def __post_init__(self) -> None:
        if not self.processes:
            raise ValueError("Recipe must contain at least one Process (processes cannot be empty)")
        normalized = self.spin_dir.strip().lower()
        if normalized not in ("ccw", "cw"):
            raise ValueError(f"spin_dir must be 'ccw' or 'cw', got {self.spin_dir!r}")
        self.spin_dir = "ccw" if normalized == "ccw" else "cw"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "spin_dir": self.spin_dir,
            "processes": [p.to_dict() for p in self.processes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        return cls(
            name=str(data.get("name", "Untitled")),
            spin_dir=data.get("spin_dir", "ccw"),
            processes=[Process.from_dict(p) for p in data.get("processes", [])],
        )
