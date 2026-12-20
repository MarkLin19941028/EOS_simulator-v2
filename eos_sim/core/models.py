"""Domain data models for wafer geometry, dispense arms, machine configs, fluids, and recipes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.units import (
    SpinDirection,
    c_to_k,
    deg_to_rad,
    mm_to_m,
    mms_to_ms,
    mn_per_m_to_n_per_m,
    mpa_s_to_pa_s,
    nm_to_m,
    um_to_m,
)

SpinMode = Literal["Simple", "Speed Ramp"]
SolventType = Literal["aqueous", "organic"]
Point2D = tuple[float, float]

EPSILON_0: float = 8.8541878128e-12
REF_TEMP_C: float = 23.0
REF_TEMP_K: float = 296.15
REF_HUMIDITY_PCT: float = 45.0
ANDRADE_B_MU_K: dict[SolventType, float] = {
    "aqueous": 1950.0,
    "organic": 2650.0,
}
CLAUSIUS_B_VAP_K: dict[SolventType, float] = {
    "aqueous": 5200.0,
    "organic": 5400.0,
}
ARRHENIUS_B_ETCH_K: float = 4000.0
EOTVOS_DSIGMA_DT_MN_M_K: dict[SolventType, float] = {
    "aqueous": 0.155,
    "organic": 0.080,
}


def vapor_pressure_driving_factor(
    solvent_type: SolventType,
    fluid_temp_k: float,
    auto_temp_scaling: bool,
    *,
    ambient_temp_k: float | None = None,
    relative_humidity_frac: float | None = None,
) -> float:
    """Return dimensionless vapor-pressure evaporation driving factor relative to 23 C / 45% RH."""
    if not auto_temp_scaling:
        if solvent_type == "aqueous" and relative_humidity_frac is not None:
            rh_denom = 1.0 - REF_HUMIDITY_PCT / 100.0
            return max(0.0, 1.0 - float(relative_humidity_frac)) / rh_denom
        return 1.0
    b_vap = CLAUSIUS_B_VAP_K[solvent_type]
    p_sat_f = math.exp(b_vap * (1.0 / REF_TEMP_K - 1.0 / float(fluid_temp_k)))
    if (
        solvent_type == "aqueous"
        and ambient_temp_k is not None
        and relative_humidity_frac is not None
    ):
        p_sat_amb = math.exp(b_vap * (1.0 / REF_TEMP_K - 1.0 / float(ambient_temp_k)))
        rh_denom = 1.0 - REF_HUMIDITY_PCT / 100.0
        return max(0.0, p_sat_f - float(relative_humidity_frac) * p_sat_amb) / rh_denom
    return p_sat_f


def normalize_angle_diff_rad(target_rad: float, source_rad: float) -> float:
    """Return the signed shortest angular difference (target - source) in [-pi, pi)."""
    return (target_rad - source_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class WaferGeometrySI:
    """SI-unit wafer geometry and surface properties passed into physics kernels."""

    diameter_m: float
    radius_m: float
    notch_depth_m: float
    notch_half_width_m: float
    name: str = "Thermal SiO2 / TEOS (100nm, 25°)"
    edge_exclusion_m: float = 0.003
    contact_angle_rad: float = math.radians(25.0)
    oxide_thickness_m: float = 100.0e-9
    oxide_rel_permittivity: float = 3.9
    surface_charge_polarity: float = -1.0

    @property
    def kpfm_capacitance_f_m2(self) -> float:
        """Equivalent areal oxide capacitance C_kpfm = eps_0 * eps_ox / d_ox (F/m^2)."""
        return EPSILON_0 * self.oxide_rel_permittivity / self.oxide_thickness_m


@dataclass(frozen=True)
class WaferGeometry:
    """Physical geometry and surface properties of the rotating silicon wafer (engineering units)."""

    diameter_mm: float = 300.0
    notch_depth_mm: float = 15.0
    notch_half_width_mm: float = 7.5
    name: str = "Thermal SiO2 / TEOS (100nm, 25°)"
    edge_exclusion_mm: float = 3.0
    contact_angle_deg: float = 25.0
    oxide_thickness_nm: float = 100.0
    oxide_rel_permittivity: float = 3.9
    surface_charge_polarity: float = -1.0

    def __post_init__(self) -> None:
        if self.diameter_mm <= 0.0:
            raise ValueError(f"diameter_mm must be > 0, got {self.diameter_mm}")
        if self.notch_depth_mm < 0.0:
            raise ValueError(f"notch_depth_mm must be >= 0, got {self.notch_depth_mm}")
        if not (math.isfinite(self.surface_charge_polarity) and abs(self.surface_charge_polarity) <= 1.0):
            raise ValueError(
                f"surface_charge_polarity must be finite in [-1, 1], got {self.surface_charge_polarity}"
            )
        if self.notch_half_width_mm < 0.0:
            raise ValueError(f"notch_half_width_mm must be >= 0, got {self.notch_half_width_mm}")
        if self.edge_exclusion_mm < 0.0 or self.edge_exclusion_mm >= self.radius_mm:
            raise ValueError(
                f"edge_exclusion_mm must be in [0, {self.radius_mm}), got {self.edge_exclusion_mm}"
            )
        if not (0.0 <= self.contact_angle_deg <= 180.0):
            raise ValueError(
                f"contact_angle_deg must be in [0, 180], got {self.contact_angle_deg}"
            )
        if self.oxide_thickness_nm <= 0.0:
            raise ValueError(f"oxide_thickness_nm must be > 0, got {self.oxide_thickness_nm}")
        if self.oxide_rel_permittivity < 1.0:
            raise ValueError(
                f"oxide_rel_permittivity must be >= 1.0, got {self.oxide_rel_permittivity}"
            )

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def radius_m(self) -> float:
        return mm_to_m(self.radius_mm)

    @property
    def kpfm_capacitance_f_m2(self) -> float:
        """Equivalent areal oxide capacitance C_kpfm = eps_0 * eps_ox / d_ox (F/m^2)."""
        return EPSILON_0 * self.oxide_rel_permittivity / nm_to_m(self.oxide_thickness_nm)

    def cache_key(self) -> tuple[Any, ...]:
        """Return a hashable key capturing all physical wafer properties."""
        return (
            self.name,
            self.diameter_mm,
            self.edge_exclusion_mm,
            self.notch_depth_mm,
            self.notch_half_width_mm,
            self.contact_angle_deg,
            self.oxide_thickness_nm,
            self.oxide_rel_permittivity,
            self.surface_charge_polarity,
        )

    def to_si(self) -> WaferGeometrySI:
        """Convert wafer geometry and surface properties into SI units."""
        return WaferGeometrySI(
            name=self.name,
            diameter_m=mm_to_m(self.diameter_mm),
            radius_m=mm_to_m(self.radius_mm),
            edge_exclusion_m=mm_to_m(self.edge_exclusion_mm),
            notch_depth_m=mm_to_m(self.notch_depth_mm),
            notch_half_width_m=mm_to_m(self.notch_half_width_mm),
            contact_angle_rad=deg_to_rad(self.contact_angle_deg),
            oxide_thickness_m=nm_to_m(self.oxide_thickness_nm),
            oxide_rel_permittivity=float(self.oxide_rel_permittivity),
            surface_charge_polarity=float(self.surface_charge_polarity),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaferGeometry:
        defaults = cls()
        return cls(
            name=str(data.get("name", defaults.name)),
            diameter_mm=float(data.get("diameter_mm", defaults.diameter_mm)),
            edge_exclusion_mm=float(data.get("edge_exclusion_mm", defaults.edge_exclusion_mm)),
            notch_depth_mm=float(data.get("notch_depth_mm", defaults.notch_depth_mm)),
            notch_half_width_mm=float(
                data.get("notch_half_width_mm", defaults.notch_half_width_mm)
            ),
            contact_angle_deg=float(data.get("contact_angle_deg", defaults.contact_angle_deg)),
            oxide_thickness_nm=float(data.get("oxide_thickness_nm", defaults.oxide_thickness_nm)),
            oxide_rel_permittivity=float(
                data.get("oxide_rel_permittivity", defaults.oxide_rel_permittivity)
            ),
            surface_charge_polarity=float(
                data.get("surface_charge_polarity", defaults.surface_charge_polarity)
            ),
        )

    def valid_radius_mm(self, edge_exclusion_mm: float | None = None) -> float:
        """Return effective valid wafer radius after subtracting edge exclusion (mm)."""
        ee = self.edge_exclusion_mm if edge_exclusion_mm is None else float(edge_exclusion_mm)
        return max(0.0, self.radius_mm - ee)

    def valid_radius_m(self, edge_exclusion_mm: float | None = None) -> float:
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


WaferProperties = WaferGeometry
WaferPropertiesSI = WaferGeometrySI


@dataclass(frozen=True)
class EnvironmentPropertiesSI:
    """SI-unit chamber environment conditions passed into physics kernels."""

    name: str
    ambient_temp_k: float
    relative_humidity_frac: float
    exhaust_airflow_m_s: float


@dataclass(frozen=True)
class EnvironmentProperties:
    """Chamber environment conditions in engineering/UI units."""

    name: str = "Cleanroom Air"
    ambient_temp_c: float = 23.0
    relative_humidity_pct: float = 45.0
    exhaust_airflow_m_s: float = 0.5

    def __post_init__(self) -> None:
        if self.ambient_temp_c <= -273.15:
            raise ValueError(f"ambient_temp_c must be > -273.15, got {self.ambient_temp_c}")
        if not (0.0 <= self.relative_humidity_pct <= 100.0):
            raise ValueError(
                f"relative_humidity_pct must be in [0, 100], got {self.relative_humidity_pct}"
            )
        if self.exhaust_airflow_m_s < 0.0:
            raise ValueError(
                f"exhaust_airflow_m_s must be >= 0, got {self.exhaust_airflow_m_s}"
            )

    def cache_key(self) -> tuple[Any, ...]:
        """Return a hashable key capturing all chamber environment properties."""
        return (
            self.name,
            self.ambient_temp_c,
            self.relative_humidity_pct,
            self.exhaust_airflow_m_s,
        )

    def to_si(self) -> EnvironmentPropertiesSI:
        """Convert chamber environment properties into SI units."""
        return EnvironmentPropertiesSI(
            name=self.name,
            ambient_temp_k=c_to_k(self.ambient_temp_c),
            relative_humidity_frac=float(self.relative_humidity_pct) / 100.0,
            exhaust_airflow_m_s=float(self.exhaust_airflow_m_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentProperties:
        defaults = cls()
        return cls(
            name=str(data.get("name", defaults.name)),
            ambient_temp_c=float(data.get("ambient_temp_c", defaults.ambient_temp_c)),
            relative_humidity_pct=float(
                data.get("relative_humidity_pct", defaults.relative_humidity_pct)
            ),
            exhaust_airflow_m_s=float(
                data.get("exhaust_airflow_m_s", defaults.exhaust_airflow_m_s)
            ),
        )

    @classmethod
    def cleanroom_air(cls) -> EnvironmentProperties:
        return cls(
            name="Cleanroom Air",
            ambient_temp_c=23.0,
            relative_humidity_pct=45.0,
            exhaust_airflow_m_s=0.5,
        )

    @classmethod
    def dry_n2_purge(cls) -> EnvironmentProperties:
        return cls(
            name="Dry N2 Purge",
            ambient_temp_c=23.0,
            relative_humidity_pct=5.0,
            exhaust_airflow_m_s=1.5,
        )

    @classmethod
    def high_humidity_rinse(cls) -> EnvironmentProperties:
        return cls(
            name="High Humidity Rinse",
            ambient_temp_c=23.0,
            relative_humidity_pct=75.0,
            exhaust_airflow_m_s=0.3,
        )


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
    temperature_k: float = REF_TEMP_K
    solvent_type: SolventType = "aqueous"
    auto_temp_scaling: bool = True
    etch_activity: float = 0.0
    ph: float = 7.0


@dataclass
class FluidProperties:
    """Per-process fluid physical properties in engineering/UI units."""

    name: str = "DIW"
    density_kg_m3: float = 998.0
    viscosity_mpa_s: float = 1.0
    surface_tension_mn_m: float = 72.3
    evaporation_rate_um_s: float = 0.3
    conductivity_s_m: float = 5.5e-6
    relative_permittivity: float = 80.0
    temperature_c: float = 23.0
    solvent_type: SolventType = "aqueous"
    auto_temp_scaling: bool = True
    etch_activity: float = 0.0
    ph: float = 7.0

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
        if self.temperature_c <= -273.15:
            raise ValueError(f"temperature_c must be > -273.15, got {self.temperature_c}")
        if self.solvent_type not in ("aqueous", "organic"):
            raise ValueError(
                f"solvent_type must be 'aqueous' or 'organic', got {self.solvent_type!r}"
            )
        if self.etch_activity < 0.0:
            raise ValueError(f"etch_activity must be >= 0, got {self.etch_activity}")
        if not (0.0 <= self.ph <= 14.0):
            raise ValueError(f"ph must be in [0.0, 14.0], got {self.ph}")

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
            self.temperature_c,
            self.solvent_type,
            self.auto_temp_scaling,
            self.etch_activity,
            self.ph,
        )

    def effective_viscosity_mpa_s(self) -> float:
        """Return dynamic viscosity (mPa*s), applying Andrade thermal scaling if enabled."""
        if not self.auto_temp_scaling:
            return float(self.viscosity_mpa_s)
        t_k = c_to_k(self.temperature_c)
        b_mu = ANDRADE_B_MU_K[self.solvent_type]
        return float(self.viscosity_mpa_s) * math.exp(b_mu * (1.0 / t_k - 1.0 / REF_TEMP_K))

    def effective_evaporation_rate_um_s(
        self, env: EnvironmentProperties | None = None
    ) -> float:
        """Return evaporation rate (um/s) via vapor-pressure driving force and aqueous RH% scaling."""
        evap = float(self.evaporation_rate_um_s)
        if evap <= 0.0:
            return 0.0
        amb_k = c_to_k(env.ambient_temp_c) if env is not None else None
        rh_frac = env.relative_humidity_pct / 100.0 if env is not None else None
        driving = vapor_pressure_driving_factor(
            self.solvent_type,
            c_to_k(self.temperature_c),
            self.auto_temp_scaling,
            ambient_temp_k=amb_k,
            relative_humidity_frac=rh_frac,
        )
        return max(0.0, evap * driving)

    def effective_etch_activity(self) -> float:
        """Return effective etch activity with Arrhenius thermal scaling if enabled."""
        if self.etch_activity <= 0.0:
            return 0.0
        if not self.auto_temp_scaling:
            return float(self.etch_activity)
        t_k = c_to_k(self.temperature_c)
        return float(self.etch_activity) * math.exp(
            ARRHENIUS_B_ETCH_K * (1.0 / REF_TEMP_K - 1.0 / t_k)
        )

    def effective_surface_tension_mn_m(self) -> float:
        """Return surface tension (mN/m), applying linear Eotvos thermal scaling if enabled."""
        sigma = float(self.surface_tension_mn_m)
        if not self.auto_temp_scaling:
            return sigma
        slope = EOTVOS_DSIGMA_DT_MN_M_K[self.solvent_type]
        return max(0.0, sigma - slope * (float(self.temperature_c) - REF_TEMP_C))

    def dlvo_repulsion_factor(self) -> float:
        """Return dimensionless DLVO anti-redeposition repulsion factor in [0, 1] (0 for organics)."""
        if self.solvent_type != "aqueous":
            return 0.0
        return 1.0 / (1.0 + math.exp(-(float(self.ph) - 7.0) / 1.5))

    def effective_properties(self, env: EnvironmentProperties | None = None) -> FluidProperties:
        """Return a FluidProperties copy with effective thermally/RH-scaled values applied."""
        return replace(
            self,
            viscosity_mpa_s=self.effective_viscosity_mpa_s(),
            surface_tension_mn_m=self.effective_surface_tension_mn_m(),
            evaporation_rate_um_s=self.effective_evaporation_rate_um_s(env),
            etch_activity=self.effective_etch_activity(),
            auto_temp_scaling=False,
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
            temperature_k=c_to_k(self.temperature_c),
            solvent_type=self.solvent_type,
            auto_temp_scaling=self.auto_temp_scaling,
            etch_activity=float(self.etch_activity),
            ph=float(self.ph),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FluidProperties:
        defaults = cls()
        raw_solvent = str(data.get("solvent_type", defaults.solvent_type)).strip().lower()
        solvent: SolventType = "organic" if raw_solvent == "organic" else "aqueous"
        if raw_solvent not in ("aqueous", "organic"):
            raise ValueError(f"solvent_type must be 'aqueous' or 'organic', got {raw_solvent!r}")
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
            temperature_c=float(data.get("temperature_c", defaults.temperature_c)),
            solvent_type=solvent,
            auto_temp_scaling=bool(data.get("auto_temp_scaling", defaults.auto_temp_scaling)),
            etch_activity=float(data.get("etch_activity", defaults.etch_activity)),
            ph=float(data.get("ph", defaults.ph)),
        )

    @classmethod
    def diw(cls) -> FluidProperties:
        """Deionized water preset at ~23 C."""
        return cls(
            name="DIW",
            density_kg_m3=998.0,
            viscosity_mpa_s=1.0,
            surface_tension_mn_m=72.3,
            evaporation_rate_um_s=0.3,
            conductivity_s_m=5.5e-6,
            relative_permittivity=80.0,
            temperature_c=23.0,
            solvent_type="aqueous",
            auto_temp_scaling=True,
            etch_activity=0.0,
            ph=7.0,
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
            temperature_c=23.0,
            solvent_type="organic",
            auto_temp_scaling=True,
            etch_activity=0.0,
            ph=7.0,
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
            temperature_c=23.0,
            solvent_type="aqueous",
            auto_temp_scaling=True,
            etch_activity=1.0,
            ph=2.5,
        )


DEFAULT_SIDE_NOZZLE_LENGTH_MM: float = 77.8
DEFAULT_SIDE_NOZZLE_ANGLE_OFFSET_DEG: float = 60.0
DEFAULT_SIDE_NOZZLE_BRANCH_DIST_MM: float = 215.5


@dataclass(frozen=True)
class SideNozzleSpec:
    """Bundled geometry for an optional secondary side nozzle on a dispense arm."""

    length_mm: float
    angle_offset_deg: float
    branch_dist_mm: float


def make_default_dispense_arm(arm_id: int) -> DispenseArm:
    """Create a default left-side dispense arm (TREOS Arm 1 geometry) for ``arm_id``."""
    return DispenseArm(
        arm_id=arm_id,
        pivot_mm=(-264.1, -189.41),
        home_mm=(-264.1, 135.59),
        arm_length_mm=325.0,
        p_start_mm=(-113.18938170697878, 98.4284708242073),
        p_end_mm=(56.931475989428506, -138.7761040008873),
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
    side_arm_length_mm: float | None = None
    side_arm_angle_offset_deg: float | None = None
    side_arm_branch_dist_mm: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.arm_id, bool) or self.arm_id < 1:
            raise ValueError(f"arm_id must be >= 1, got {self.arm_id}")
        if self.arm_length_mm <= 0.0:
            raise ValueError(f"arm_length_mm must be > 0, got {self.arm_length_mm}")
        side_fields = (
            self.side_arm_length_mm,
            self.side_arm_angle_offset_deg,
            self.side_arm_branch_dist_mm,
        )
        if any(v is not None for v in side_fields):
            spec = self.side_nozzle
            if spec is None:
                raise ValueError(
                    "All three side-nozzle parameters (side_arm_length_mm, "
                    "side_arm_angle_offset_deg, side_arm_branch_dist_mm) must be set together"
                )
            if not (math.isfinite(spec.length_mm) and spec.length_mm > 0.0):
                raise ValueError(
                    f"side_arm_length_mm must be finite and > 0, got {spec.length_mm}"
                )
            if not math.isfinite(spec.angle_offset_deg):
                raise ValueError(
                    f"side_arm_angle_offset_deg must be finite, got {spec.angle_offset_deg}"
                )
            if not (
                math.isfinite(spec.branch_dist_mm)
                and 0.0 <= spec.branch_dist_mm <= self.arm_length_mm
            ):
                raise ValueError(
                    f"side_arm_branch_dist_mm must be in [0, {self.arm_length_mm}], "
                    f"got {spec.branch_dist_mm}"
                )

    @property
    def side_nozzle(self) -> SideNozzleSpec | None:
        """Return bundled side-nozzle geometry when all three parameters are set."""
        if (
            self.side_arm_length_mm is None
            or self.side_arm_angle_offset_deg is None
            or self.side_arm_branch_dist_mm is None
        ):
            return None
        return SideNozzleSpec(
            length_mm=self.side_arm_length_mm,
            angle_offset_deg=self.side_arm_angle_offset_deg,
            branch_dist_mm=self.side_arm_branch_dist_mm,
        )

    @property
    def has_side_nozzle(self) -> bool:
        return self.side_nozzle is not None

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

    def side_nozzle_coords_mm(
        self, angle_rad: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Return (branch_mm, side_tip_mm) in chamber coordinates (mm) for arm angle theta."""
        spec = self.side_nozzle
        if spec is None:
            return None
        bx = self.pivot_mm[0] + spec.branch_dist_mm * math.cos(angle_rad)
        by = self.pivot_mm[1] + spec.branch_dist_mm * math.sin(angle_rad)
        side_angle = angle_rad + deg_to_rad(spec.angle_offset_deg)
        tx = bx + spec.length_mm * math.cos(side_angle)
        ty = by + spec.length_mm * math.sin(side_angle)
        return (
            np.array([bx, by], dtype=np.float64),
            np.array([tx, ty], dtype=np.float64),
        )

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
        payload: dict[str, Any] = {
            "arm_id": self.arm_id,
            "pivot_mm": list(self.pivot_mm),
            "home_mm": list(self.home_mm),
            "arm_length_mm": self.arm_length_mm,
            "p_start_mm": list(self.p_start_mm),
            "p_end_mm": list(self.p_end_mm),
        }
        if self.has_side_nozzle:
            payload["side_arm_length_mm"] = self.side_arm_length_mm
            payload["side_arm_angle_offset_deg"] = self.side_arm_angle_offset_deg
            payload["side_arm_branch_dist_mm"] = self.side_arm_branch_dist_mm
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DispenseArm:
        pivot = data["pivot_mm"]
        home = data["home_mm"]
        p_start = data["p_start_mm"]
        p_end = data["p_end_mm"]
        raw_len = data.get("side_arm_length_mm")
        raw_off = data.get("side_arm_angle_offset_deg")
        raw_br = data.get("side_arm_branch_dist_mm")
        return cls(
            arm_id=int(data["arm_id"]),
            pivot_mm=(float(pivot[0]), float(pivot[1])),
            home_mm=(float(home[0]), float(home[1])),
            arm_length_mm=float(data["arm_length_mm"]),
            p_start_mm=(float(p_start[0]), float(p_start[1])),
            p_end_mm=(float(p_end[0]), float(p_end[1])),
            side_arm_length_mm=float(raw_len) if raw_len is not None else None,
            side_arm_angle_offset_deg=float(raw_off) if raw_off is not None else None,
            side_arm_branch_dist_mm=float(raw_br) if raw_br is not None else None,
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
    transition_arm_speed_ratio: float = 0.8
    arm_change_pause_s: float = 1.0
    center_pause_s: float = 0.8

    def impingement_radius_m(self, k_spread: float = 0.2) -> float:
        """Return first-order impingement footprint r_imp = r_nozzle + k_spread * z_nozzle (m)."""
        if k_spread < 0.0:
            raise ValueError(f"k_spread must be >= 0, got {k_spread}")
        return self.nozzle_radius_m + float(k_spread) * self.nozzle_z_height_m


@dataclass(frozen=True)
class MachineConfig:
    """Hardware geometry and speed limits for a single-wafer wet-processing tool."""

    name: str = "EOS"
    max_nozzle_speed_mms: float = 250.0
    wafer: WaferGeometry = field(default_factory=WaferGeometry)
    arms: dict[int, DispenseArm] = field(default_factory=_default_arms)
    nozzle_radius_mm: float = 2.0
    nozzle_z_height_mm: float = 15.0
    transition_arm_speed_ratio: float = 0.8
    arm_change_pause_s: float = 1.0
    center_pause_s: float = 0.8

    def __post_init__(self) -> None:
        if self.max_nozzle_speed_mms <= 0.0:
            raise ValueError(
                f"max_nozzle_speed_mms must be > 0, got {self.max_nozzle_speed_mms}"
            )
        if self.nozzle_radius_mm <= 0.0:
            raise ValueError(f"nozzle_radius_mm must be > 0, got {self.nozzle_radius_mm}")
        if self.nozzle_z_height_mm < 0.0:
            raise ValueError(f"nozzle_z_height_mm must be >= 0, got {self.nozzle_z_height_mm}")
        if self.transition_arm_speed_ratio <= 0.0:
            raise ValueError(
                f"transition_arm_speed_ratio must be > 0, got {self.transition_arm_speed_ratio}"
            )
        if self.arm_change_pause_s < 0.0:
            raise ValueError(f"arm_change_pause_s must be >= 0, got {self.arm_change_pause_s}")
        if self.center_pause_s < 0.0:
            raise ValueError(f"center_pause_s must be >= 0, got {self.center_pause_s}")
        for arm_id, arm in self.arms.items():
            if arm.arm_id != arm_id:
                raise ValueError(
                    f"Arm key {arm_id} does not match DispenseArm.arm_id {arm.arm_id}"
                )

    def impingement_radius_mm(self, k_spread: float = 0.2) -> float:
        """Return first-order impingement footprint r_imp = r_nozzle + k_spread * z_nozzle (mm)."""
        if k_spread < 0.0:
            raise ValueError(f"k_spread must be >= 0, got {k_spread}")
        return self.nozzle_radius_mm + float(k_spread) * self.nozzle_z_height_mm

    @classmethod
    def eos(cls) -> MachineConfig:
        """Default EOS tool preset (250 mm/s max nozzle speed)."""
        return cls(name="EOS", max_nozzle_speed_mms=250.0)

    @classmethod
    def dns(cls) -> MachineConfig:
        """Default DNS tool preset (366 mm/s max nozzle speed)."""
        return cls(name="DNS", max_nozzle_speed_mms=366.0)

    @classmethod
    def treos(cls) -> MachineConfig:
        """Default TREOS 2-arm tool preset with side nozzle on Arm 2."""
        return cls(
            name="TREOS",
            max_nozzle_speed_mms=250.0,
            arms={
                1: make_default_dispense_arm(1),
                2: DispenseArm(
                    arm_id=2,
                    pivot_mm=(264.1, -189.41),
                    home_mm=(264.1, 135.59),
                    arm_length_mm=325.0,
                    p_start_mm=(113.18938170697878, 98.4284708242073),
                    p_end_mm=(-56.931475989428506, -138.7761040008873),
                    side_arm_length_mm=DEFAULT_SIDE_NOZZLE_LENGTH_MM,
                    side_arm_angle_offset_deg=DEFAULT_SIDE_NOZZLE_ANGLE_OFFSET_DEG,
                    side_arm_branch_dist_mm=DEFAULT_SIDE_NOZZLE_BRANCH_DIST_MM,
                ),
            },
        )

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
            transition_arm_speed_ratio=float(self.transition_arm_speed_ratio),
            arm_change_pause_s=float(self.arm_change_pause_s),
            center_pause_s=float(self.center_pause_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_nozzle_speed_mms": self.max_nozzle_speed_mms,
            "wafer": asdict(self.wafer),
            "nozzle_radius_mm": self.nozzle_radius_mm,
            "nozzle_z_height_mm": self.nozzle_z_height_mm,
            "transition_arm_speed_ratio": self.transition_arm_speed_ratio,
            "arm_change_pause_s": self.arm_change_pause_s,
            "center_pause_s": self.center_pause_s,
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
            transition_arm_speed_ratio=float(data.get("transition_arm_speed_ratio", 0.8)),
            arm_change_pause_s=float(data.get("arm_change_pause_s", 1.0)),
            center_pause_s=float(data.get("center_pause_s", 0.8)),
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
    side_flow_rate_ml_min: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.arm_id, bool) or self.arm_id < 0:
            raise ValueError(f"arm_id must be >= 0 (0 for Dry Spin), got {self.arm_id}")
        if not (math.isfinite(self.flow_rate_ml_min) and self.flow_rate_ml_min >= 0.0):
            raise ValueError(
                f"flow_rate_ml_min must be finite and >= 0, got {self.flow_rate_ml_min}"
            )
        if not (math.isfinite(self.side_flow_rate_ml_min) and self.side_flow_rate_ml_min >= 0.0):
            raise ValueError(
                f"side_flow_rate_ml_min must be finite and >= 0, got {self.side_flow_rate_ml_min}"
            )
        if not (math.isfinite(self.total_duration_s) and self.total_duration_s > 0.0):
            raise ValueError(
                f"total_duration_s must be finite and > 0, got {self.total_duration_s}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "flow_rate_ml_min": self.flow_rate_ml_min,
            "side_flow_rate_ml_min": self.side_flow_rate_ml_min,
            "total_duration_s": self.total_duration_s,
            "spin_params": asdict(self.spin_params),
            "start_from_center": self.start_from_center,
            "steps": [asdict(s) for s in self.steps],
            "fluid": self.fluid.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Process:
        sp = data.get("spin_params", {})
        if "side_flow_rate_ml_min" in data:
            raw_side = data["side_flow_rate_ml_min"]
            if raw_side is None or isinstance(raw_side, bool):
                raise ValueError(
                    f"side_flow_rate_ml_min must be a number >= 0, got {raw_side!r}"
                )
            try:
                side_flow = float(raw_side)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"side_flow_rate_ml_min must be a number >= 0, got {raw_side!r}"
                ) from exc
        else:
            side_flow = 0.0
        return cls(
            arm_id=int(data["arm_id"]),
            flow_rate_ml_min=float(data["flow_rate_ml_min"]),
            side_flow_rate_ml_min=side_flow,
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


def resolve_physics_context(
    machine_config: MachineConfig,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> tuple[MachineConfig, EnvironmentProperties]:
    """Return the effective (machine, environment) after applying optional Wafer/Environment overrides.

    Single source of truth shared by run_simulation, the Liquid cache key, trajectory
    computation, and replay so all paths agree on the defaulting rules.
    """
    eff_machine = replace(machine_config, wafer=wafer) if wafer is not None else machine_config
    eff_env = environment if environment is not None else EnvironmentProperties.cleanroom_air()
    return eff_machine, eff_env


def clone_environment(
    environment: EnvironmentProperties | None,
) -> EnvironmentProperties | None:
    """Return an isolated copy of ``environment`` when present, else ``None``."""
    return (
        EnvironmentProperties.from_dict(environment.to_dict())
        if environment is not None
        else None
    )
