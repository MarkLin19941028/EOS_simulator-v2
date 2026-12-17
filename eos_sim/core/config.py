"""Canonical simulation configuration schema and parameter metadata registry.

This module is the single source of truth for all simulation and physics defaults,
eliminating the v1 split between constants.py and simulation_config_def.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from eos_sim.core.units import ml_per_min_to_m3_per_s, mm_to_m, per_mm_to_per_m, um_to_m

ParamType = Literal["float", "int"]


@dataclass(frozen=True)
class ParameterMeta:
    """Metadata describing a single canonical simulation parameter."""

    name: str
    label: str
    category: str
    default: float | int
    param_type: ParamType
    unit: str
    bounds: tuple[float, float]
    is_tunable: bool = False
    log_scale: bool = False
    description: str = ""


PARAMETER_REGISTRY: dict[str, ParameterMeta] = {
    # --- General / Grid / Time ---
    "grid_resolution": ParameterMeta(
        name="grid_resolution",
        label="Grid Resolution",
        category="General",
        default=128,
        param_type="int",
        unit="cells",
        bounds=(50, 600),
        description="Uniform wafer-frame Cartesian grid cells per side (N x N).",
    ),
    "cfl_max": ParameterMeta(
        name="cfl_max",
        label="CFL Limit",
        category="General",
        default=0.25,
        param_type="float",
        unit="-",
        bounds=(0.01, 1.0),
        description="Maximum Courant-Friedrichs-Lewy number for adaptive sub-stepping.",
    ),
    "output_fps": ParameterMeta(
        name="output_fps",
        label="Output FPS",
        category="General",
        default=30.0,
        param_type="float",
        unit="Hz",
        bounds=(1.0, 240.0),
        description="Frame sampling rate for streaming video export.",
    ),
    "keyframe_fps": ParameterMeta(
        name="keyframe_fps",
        label="Keyframe FPS",
        category="General",
        default=10.0,
        param_type="float",
        unit="Hz",
        bounds=(1.0, 60.0),
        description="Sampling rate for interactive Time Scrubber snapshots.",
    ),
    "report_interval_mm": ParameterMeta(
        name="report_interval_mm",
        label="Report Interval (mm)",
        category="General",
        default=2.0,
        param_type="float",
        unit="mm",
        bounds=(0.1, 50.0),
        description="Radial binning interval for 1D radial profile reporting.",
    ),
    "report_log_interval_s": ParameterMeta(
        name="report_log_interval_s",
        label="Report Log Interval (s)",
        category="General",
        default=0.01,
        param_type="float",
        unit="s",
        bounds=(0.001, 5.0),
        description="Time logging interval for scalar time-series diagnostics.",
    ),
    "edge_exclusion_mm": ParameterMeta(
        name="edge_exclusion_mm",
        label="Edge Exclusion (mm)",
        category="General",
        default=3.0,
        param_type="float",
        unit="mm",
        bounds=(0.0, 50.0),
        description="Outer radial margin excluded from metrology and calibration.",
    ),
    # --- Kinematics Timing ---
    "transition_arm_speed_ratio": ParameterMeta(
        name="transition_arm_speed_ratio",
        label="Trans. Speed Ratio",
        category="Kinematics",
        default=0.8,
        param_type="float",
        unit="-",
        bounds=(0.1, 2.0),
        description="Speed ratio relative to max_nozzle_speed_mms during non-spraying arm transitions.",
    ),
    "arm_change_pause_s": ParameterMeta(
        name="arm_change_pause_s",
        label="Arm Change Pause (s)",
        category="Kinematics",
        default=1.0,
        param_type="float",
        unit="s",
        bounds=(0.0, 10.0),
        description="Dwell time between switching dispense arms.",
    ),
    "center_pause_s": ParameterMeta(
        name="center_pause_s",
        label="Center Pause (s)",
        category="Kinematics",
        default=0.8,
        param_type="float",
        unit="s",
        bounds=(0.0, 10.0),
        description="Dwell time at wafer center when start_from_center is enabled.",
    ),
    # --- Thin-Film Continuum Solver ---
    "critical_dewetting_thickness_um": ParameterMeta(
        name="critical_dewetting_thickness_um",
        label="Critical Dewetting Thickness (um)",
        category="Thin Film",
        default=3.0,
        param_type="float",
        unit="um",
        bounds=(0.01, 50.0),
        is_tunable=True,
        log_scale=True,
        description="Threshold film thickness h_crit below which a wafer cell is classified as dry.",
    ),
    "nozzle_impact_radius_mm": ParameterMeta(
        name="nozzle_impact_radius_mm",
        label="Nozzle Impact Radius (mm)",
        category="Thin Film",
        default=5.0,
        param_type="float",
        unit="mm",
        bounds=(0.5, 50.0),
        description="Gaussian impingement radius for mass-conserving nozzle fluid injection.",
    ),
    "leveling_coeff": ParameterMeta(
        name="leveling_coeff",
        label="Leveling Coefficient",
        category="Thin Film",
        default=1.0,
        param_type="float",
        unit="-",
        bounds=(0.0, 100.0),
        is_tunable=True,
        description="Multiplier for capillary/hydrostatic film leveling flux.",
    ),
    "rpm_evap_coeff": ParameterMeta(
        name="rpm_evap_coeff",
        label="RPM Evap Coeff",
        category="Thin Film",
        default=0.005,
        param_type="float",
        unit="s/rad",
        bounds=(0.0, 0.1),
        is_tunable=True,
        description="Angular-velocity enhancement coefficient for convective evaporation.",
    ),
    "dry_out_threshold_pct": ParameterMeta(
        name="dry_out_threshold_pct",
        label="Dry-out Threshold (%)",
        category="Thin Film",
        default=1.0,
        param_type="float",
        unit="%",
        bounds=(0.0, 10.0),
        description="Wet coverage percentage threshold defining dry-out completion.",
    ),
    # --- Etching Amount ---
    "etching_global_scale": ParameterMeta(
        name="etching_global_scale",
        label="Global Scale",
        category="Etching Amount",
        default=1.0,
        param_type="float",
        unit="-",
        bounds=(1e-4, 100.0),
        is_tunable=True,
        log_scale=True,
        description="Global scaling factor for predicted etching amount.",
    ),
    "etching_tau_s": ParameterMeta(
        name="etching_tau_s",
        label="Etching Tau (s)",
        category="Etching Amount",
        default=0.3,
        param_type="float",
        unit="s",
        bounds=(1e-3, 50.0),
        is_tunable=True,
        log_scale=True,
        description="Chemical freshness aging time constant tau_chem.",
    ),
    "etching_saturation_thickness_um": ParameterMeta(
        name="etching_saturation_thickness_um",
        label="Saturation Thickness (um)",
        category="Etching Amount",
        default=20.0,
        param_type="float",
        unit="um",
        bounds=(0.1, 1000.0),
        is_tunable=True,
        log_scale=True,
        description="Characteristic film thickness for diffusion-limited reaction saturation.",
    ),
    "etching_impingement_bonus": ParameterMeta(
        name="etching_impingement_bonus",
        label="Impingement Bonus",
        category="Etching Amount",
        default=1.2,
        param_type="float",
        unit="-",
        bounds=(1.0, 50.0),
        is_tunable=True,
        description="Mass-transfer enhancement multiplier in the direct nozzle impingement zone.",
    ),
    "etching_shear_coeff": ParameterMeta(
        name="etching_shear_coeff",
        label="Shear Coeff",
        category="Etching Amount",
        default=0.01,
        param_type="float",
        unit="Pa^-1/3",
        bounds=(0.0, 1.0),
        is_tunable=True,
        description="Lévêque laminar boundary-layer wall shear stress (tau_w^(1/3)) mass-transfer enhancement coefficient.",
    ),
    # --- Particle Removal Efficiency (PRE) ---
    "pre_alpha": ParameterMeta(
        name="pre_alpha",
        label="Alpha (Shear)",
        category="Particle Removal",
        default=0.05,
        param_type="float",
        unit="1/(Pa*s)",
        bounds=(1e-6, 10.0),
        is_tunable=True,
        log_scale=True,
        description="Hydrodynamic wall-shear detachment coefficient.",
    ),
    "pre_beta": ParameterMeta(
        name="pre_beta",
        label="Beta (Jet Pressure)",
        category="Particle Removal",
        default=1.0e-3,
        param_type="float",
        unit="1/(Pa*s)",
        bounds=(0.0, 0.1),
        is_tunable=True,
        description="Nozzle jet dynamic pressure detachment coefficient.",
    ),
    "pre_grid_size_mm": ParameterMeta(
        name="pre_grid_size_mm",
        label="PRE Grid Size (mm)",
        category="Particle Removal",
        default=5.0,
        param_type="float",
        unit="mm",
        bounds=(1.0, 30.0),
        description="Characteristic cleaning impact radius.",
    ),
    "pre_q_ref_ml_min": ParameterMeta(
        name="pre_q_ref_ml_min",
        label="Q Ref (mL/min)",
        category="Particle Removal",
        default=1000.0,
        param_type="float",
        unit="mL/min",
        bounds=(100.0, 5000.0),
        description="Reference volumetric flow rate for jet impingement normalization.",
    ),
    "pre_gamma_base": ParameterMeta(
        name="pre_gamma_base",
        label="Gamma Base",
        category="Particle Removal",
        default=0.001,
        param_type="float",
        unit="1/mm",
        bounds=(1e-6, 1.0),
        is_tunable=False,
        log_scale=True,
        description="Deprecated legacy base re-deposition attenuation coefficient.",
    ),
    "pre_defect_count": ParameterMeta(
        name="pre_defect_count",
        label="Initial Defect Count",
        category="Particle Removal",
        default=10000,
        param_type="int",
        unit="particles",
        bounds=(10, 100000),
        description="Initial number of surface defect particles for Defect Map simulation.",
    ),
    "pre_defect_cali": ParameterMeta(
        name="pre_defect_cali",
        label="Defect Map Cali",
        category="Particle Removal",
        default=10.0,
        param_type="float",
        unit="-",
        bounds=(0.01, 10000.0),
        is_tunable=False,
        log_scale=True,
        description="Deprecated legacy calibration factor for defect removal rate.",
    ),
    "pre_trans_sensitivity": ParameterMeta(
        name="pre_trans_sensitivity",
        label="Transport Sensitivity",
        category="Particle Removal",
        default=100.0,
        param_type="float",
        unit="-",
        bounds=(0.0, 1000.0),
        is_tunable=False,
        description="Deprecated legacy sensitivity of detached particle transport to local fluid velocity.",
    ),
    "pre_redep_coeff": ParameterMeta(
        name="pre_redep_coeff",
        label="Re-deposition Coeff",
        category="Particle Removal",
        default=0.2,
        param_type="float",
        unit="1/s",
        bounds=(0.0, 5.0),
        is_tunable=True,
        description="Rate constant for secondary particle re-deposition.",
    ),
    "pre_undercut_coeff": ParameterMeta(
        name="pre_undercut_coeff",
        label="Undercut Coeff",
        category="Particle Removal",
        default=0.5,
        param_type="float",
        unit="1/s",
        bounds=(0.0, 20.0),
        is_tunable=True,
        description="Chemical undercut desorption rate coefficient coupled to advected activity.",
    ),
    "pre_defect_size_nm": ParameterMeta(
        name="pre_defect_size_nm",
        label="Median Defect Size (nm)",
        category="Particle Removal",
        default=30.0,
        param_type="float",
        unit="nm",
        bounds=(5.0, 500.0),
        description="Median log-normal initial defect particle diameter.",
    ),
    "pre_seed": ParameterMeta(
        name="pre_seed",
        label="PRE Random Seed",
        category="Particle Removal",
        default=42,
        param_type="int",
        unit="-",
        bounds=(0, 2_000_000_000),
        description="Deterministic RNG seed for reproducible PRE Defect Map results.",
    ),
    # --- Charging (KPFM) ---
    "charging_efficiency": ParameterMeta(
        name="charging_efficiency",
        label="Charging Efficiency",
        category="Charging Simulation",
        default=1.0e-4,
        param_type="float",
        unit="A/(m^2*Pa)",
        bounds=(1.0e-8, 1.0),
        is_tunable=True,
        log_scale=True,
        description="Non-negative Helmholtz-Smoluchowski charge separation efficiency (polarity governed solely by Wafer surface_charge_polarity).",
    ),
    "charging_interfacial_relax_coeff": ParameterMeta(
        name="charging_interfacial_relax_coeff",
        label="Interfacial Relax Coeff",
        category="Charging Simulation",
        default=1.0e-4,
        param_type="float",
        unit="-",
        bounds=(1.0e-7, 1.0),
        is_tunable=True,
        log_scale=True,
        description="Solid-liquid interfacial trap discharge barrier multiplier on Maxwell relaxation.",
    ),
    "charging_rpm_factor": ParameterMeta(
        name="charging_rpm_factor",
        label="RPM Scaling Factor",
        category="Charging Simulation",
        default=5.0,
        param_type="float",
        unit="-",
        bounds=(0.0, 50.0),
        is_tunable=False,
        description="Deprecated legacy shear-enhanced nonlinear charge separation multiplier.",
    ),
    "surface_diffusion_coeff": ParameterMeta(
        name="surface_diffusion_coeff",
        label="Surface Diffusion",
        category="Charging Simulation",
        default=0.1,
        param_type="float",
        unit="mm^2/s",
        bounds=(0.0, 100.0),
        is_tunable=True,
        description="Lateral surface charge diffusivity at 45% RH (scaled by chamber relative humidity).",
    ),
    "charging_diffusion_stability_limit": ParameterMeta(
        name="charging_diffusion_stability_limit",
        label="Stability Limit (alpha)",
        category="Charging Simulation",
        default=0.25,
        param_type="float",
        unit="-",
        bounds=(0.05, 0.25),
        description="Explicit diffusion Fourier number stability limit (<= 0.25).",
    ),
    "charging_spray_radius_mm": ParameterMeta(
        name="charging_spray_radius_mm",
        label="Spray Radius (mm)",
        category="Charging Simulation",
        default=2.0,
        param_type="float",
        unit="mm",
        bounds=(0.5, 10.0),
        description="Effective radius of nozzle-impact charge separation.",
    ),
    "charging_base_spin_decay_per_s": ParameterMeta(
        name="charging_base_spin_decay_per_s",
        label="Liquid Spin Decay (1/s)",
        category="Charging Simulation",
        default=2.0,
        param_type="float",
        unit="1/s",
        bounds=(1e-3, 10.0),
        is_tunable=False,
        log_scale=True,
        description="Deprecated legacy spin-off loss rate for mobile liquid charge.",
    ),
    "kpfm_capacitance": ParameterMeta(
        name="kpfm_capacitance",
        label="KPFM Equiv. Cap",
        category="Charging Simulation",
        default=1.0e-10,
        param_type="float",
        unit="F/m^2",
        bounds=(1e-12, 1e-8),
        is_tunable=False,
        log_scale=True,
        description="Deprecated legacy equivalent areal capacitance (replaced by Wafer oxide stack capacitance).",
    ),
}


def _default(name: str) -> Any:
    return PARAMETER_REGISTRY[name].default


@dataclass(frozen=True)
class SimConfigSI:
    """Internal SI-unit snapshot passed into physics kernels."""

    grid_resolution: int
    cfl_max: float
    output_fps: float
    keyframe_fps: float
    report_interval_m: float
    report_log_interval_s: float
    edge_exclusion_m: float

    transition_arm_speed_ratio: float
    arm_change_pause_s: float
    center_pause_s: float

    critical_dewetting_thickness_m: float
    nozzle_impact_radius_m: float
    leveling_coeff: float
    rpm_evap_coeff: float
    dry_out_threshold_pct: float

    etching_global_scale: float
    etching_tau_s: float
    etching_saturation_thickness_m: float
    etching_impingement_bonus: float
    etching_shear_coeff: float

    pre_alpha: float
    pre_beta: float
    pre_grid_size_m: float
    pre_q_ref_m3_s: float
    pre_gamma_base_per_m: float
    pre_defect_count: int
    pre_defect_cali: float
    pre_trans_sensitivity: float
    pre_redep_coeff: float
    pre_undercut_coeff: float
    pre_defect_size_m: float
    pre_seed: int

    charging_efficiency: float
    charging_interfacial_relax_coeff: float
    charging_rpm_factor: float
    surface_diffusion_coeff_m2_s: float
    charging_diffusion_stability_limit: float
    charging_spray_radius_m: float
    charging_base_spin_decay_per_s: float
    kpfm_capacitance: float

    # True => the config value always wins over the Wafer-derived baseline,
    # even when it equals the registry default.
    critical_dewetting_override: bool = False
    edge_exclusion_override: bool = False


@dataclass
class SimConfig:
    """Canonical simulation configuration in engineering/UI units."""

    grid_resolution: int = field(default_factory=lambda: int(_default("grid_resolution")))
    cfl_max: float = field(default_factory=lambda: float(_default("cfl_max")))
    output_fps: float = field(default_factory=lambda: float(_default("output_fps")))
    keyframe_fps: float = field(default_factory=lambda: float(_default("keyframe_fps")))
    report_interval_mm: float = field(default_factory=lambda: float(_default("report_interval_mm")))
    report_log_interval_s: float = field(
        default_factory=lambda: float(_default("report_log_interval_s"))
    )
    edge_exclusion_mm: float = field(default_factory=lambda: float(_default("edge_exclusion_mm")))

    transition_arm_speed_ratio: float = field(
        default_factory=lambda: float(_default("transition_arm_speed_ratio"))
    )
    arm_change_pause_s: float = field(default_factory=lambda: float(_default("arm_change_pause_s")))
    center_pause_s: float = field(default_factory=lambda: float(_default("center_pause_s")))

    critical_dewetting_thickness_um: float = field(
        default_factory=lambda: float(_default("critical_dewetting_thickness_um"))
    )
    nozzle_impact_radius_mm: float = field(
        default_factory=lambda: float(_default("nozzle_impact_radius_mm"))
    )
    leveling_coeff: float = field(default_factory=lambda: float(_default("leveling_coeff")))
    rpm_evap_coeff: float = field(default_factory=lambda: float(_default("rpm_evap_coeff")))
    dry_out_threshold_pct: float = field(
        default_factory=lambda: float(_default("dry_out_threshold_pct"))
    )

    etching_global_scale: float = field(
        default_factory=lambda: float(_default("etching_global_scale"))
    )
    etching_tau_s: float = field(default_factory=lambda: float(_default("etching_tau_s")))
    etching_saturation_thickness_um: float = field(
        default_factory=lambda: float(_default("etching_saturation_thickness_um"))
    )
    etching_impingement_bonus: float = field(
        default_factory=lambda: float(_default("etching_impingement_bonus"))
    )
    etching_shear_coeff: float = field(
        default_factory=lambda: float(_default("etching_shear_coeff"))
    )

    pre_alpha: float = field(default_factory=lambda: float(_default("pre_alpha")))
    pre_beta: float = field(default_factory=lambda: float(_default("pre_beta")))
    pre_grid_size_mm: float = field(default_factory=lambda: float(_default("pre_grid_size_mm")))
    pre_q_ref_ml_min: float = field(default_factory=lambda: float(_default("pre_q_ref_ml_min")))
    pre_gamma_base: float = field(default_factory=lambda: float(_default("pre_gamma_base")))
    pre_defect_count: int = field(default_factory=lambda: int(_default("pre_defect_count")))
    pre_defect_cali: float = field(default_factory=lambda: float(_default("pre_defect_cali")))
    pre_trans_sensitivity: float = field(
        default_factory=lambda: float(_default("pre_trans_sensitivity"))
    )
    pre_redep_coeff: float = field(default_factory=lambda: float(_default("pre_redep_coeff")))
    pre_undercut_coeff: float = field(default_factory=lambda: float(_default("pre_undercut_coeff")))
    pre_defect_size_nm: float = field(default_factory=lambda: float(_default("pre_defect_size_nm")))
    pre_seed: int = field(default_factory=lambda: int(_default("pre_seed")))

    charging_efficiency: float = field(
        default_factory=lambda: float(_default("charging_efficiency"))
    )
    charging_interfacial_relax_coeff: float = field(
        default_factory=lambda: float(_default("charging_interfacial_relax_coeff"))
    )
    charging_rpm_factor: float = field(
        default_factory=lambda: float(_default("charging_rpm_factor"))
    )
    surface_diffusion_coeff: float = field(
        default_factory=lambda: float(_default("surface_diffusion_coeff"))
    )
    charging_diffusion_stability_limit: float = field(
        default_factory=lambda: float(_default("charging_diffusion_stability_limit"))
    )
    charging_spray_radius_mm: float = field(
        default_factory=lambda: float(_default("charging_spray_radius_mm"))
    )
    charging_base_spin_decay_per_s: float = field(
        default_factory=lambda: float(_default("charging_base_spin_decay_per_s"))
    )
    kpfm_capacitance: float = field(default_factory=lambda: float(_default("kpfm_capacitance")))

    # Explicit-override flags (not registry parameters). When False, a value equal to the
    # registry default is treated as "auto" and the Wafer-derived baseline is used instead.
    critical_dewetting_override: bool = False
    edge_exclusion_override: bool = False

    def __post_init__(self) -> None:
        if self.grid_resolution <= 0:
            raise ValueError(f"grid_resolution must be > 0, got {self.grid_resolution}")
        if not (0.0 < self.cfl_max <= 1.0):
            raise ValueError(f"cfl_max must be in (0, 1.0], got {self.cfl_max}")
        if self.output_fps <= 0.0:
            raise ValueError(f"output_fps must be > 0, got {self.output_fps}")
        if self.keyframe_fps <= 0.0:
            raise ValueError(f"keyframe_fps must be > 0, got {self.keyframe_fps}")
        if self.report_interval_mm <= 0.0:
            raise ValueError(f"report_interval_mm must be > 0, got {self.report_interval_mm}")
        if self.report_log_interval_s <= 0.0:
            raise ValueError(
                f"report_log_interval_s must be > 0, got {self.report_log_interval_s}"
            )
        if self.edge_exclusion_mm < 0.0:
            raise ValueError(f"edge_exclusion_mm must be >= 0, got {self.edge_exclusion_mm}")
        if self.transition_arm_speed_ratio <= 0.0:
            raise ValueError(
                f"transition_arm_speed_ratio must be > 0, got {self.transition_arm_speed_ratio}"
            )
        if self.arm_change_pause_s < 0.0:
            raise ValueError(f"arm_change_pause_s must be >= 0, got {self.arm_change_pause_s}")
        if self.center_pause_s < 0.0:
            raise ValueError(f"center_pause_s must be >= 0, got {self.center_pause_s}")
        if self.critical_dewetting_thickness_um <= 0.0:
            raise ValueError(
                "critical_dewetting_thickness_um must be > 0, "
                f"got {self.critical_dewetting_thickness_um}"
            )
        if self.nozzle_impact_radius_mm <= 0.0:
            raise ValueError(
                f"nozzle_impact_radius_mm must be > 0, got {self.nozzle_impact_radius_mm}"
            )
        if self.etching_tau_s <= 0.0:
            raise ValueError(f"etching_tau_s must be > 0, got {self.etching_tau_s}")
        if self.pre_defect_count <= 0:
            raise ValueError(f"pre_defect_count must be > 0, got {self.pre_defect_count}")
        if self.pre_redep_coeff < 0.0:
            raise ValueError(f"pre_redep_coeff must be >= 0, got {self.pre_redep_coeff}")
        if self.pre_undercut_coeff < 0.0:
            raise ValueError(f"pre_undercut_coeff must be >= 0, got {self.pre_undercut_coeff}")
        if self.pre_defect_size_nm <= 0.0:
            raise ValueError(f"pre_defect_size_nm must be > 0, got {self.pre_defect_size_nm}")
        if self.kpfm_capacitance <= 0.0:
            raise ValueError(f"kpfm_capacitance must be > 0, got {self.kpfm_capacitance}")
        if self.charging_efficiency < 0.0:
            raise ValueError(
                f"charging_efficiency must be >= 0, got {self.charging_efficiency}"
            )
        if self.charging_interfacial_relax_coeff < 0.0:
            raise ValueError(
                "charging_interfacial_relax_coeff must be >= 0, "
                f"got {self.charging_interfacial_relax_coeff}"
            )
        if self.surface_diffusion_coeff < 0.0:
            raise ValueError(
                f"surface_diffusion_coeff must be >= 0, got {self.surface_diffusion_coeff}"
            )

    def to_si(self) -> SimConfigSI:
        """Convert engineering-unit parameters to internal SI units."""
        return SimConfigSI(
            grid_resolution=self.grid_resolution,
            cfl_max=float(self.cfl_max),
            output_fps=float(self.output_fps),
            keyframe_fps=float(self.keyframe_fps),
            report_interval_m=mm_to_m(self.report_interval_mm),
            report_log_interval_s=float(self.report_log_interval_s),
            edge_exclusion_m=mm_to_m(self.edge_exclusion_mm),
            transition_arm_speed_ratio=float(self.transition_arm_speed_ratio),
            arm_change_pause_s=float(self.arm_change_pause_s),
            center_pause_s=float(self.center_pause_s),
            critical_dewetting_thickness_m=um_to_m(self.critical_dewetting_thickness_um),
            nozzle_impact_radius_m=mm_to_m(self.nozzle_impact_radius_mm),
            leveling_coeff=float(self.leveling_coeff),
            rpm_evap_coeff=float(self.rpm_evap_coeff),
            dry_out_threshold_pct=float(self.dry_out_threshold_pct),
            etching_global_scale=float(self.etching_global_scale),
            etching_tau_s=float(self.etching_tau_s),
            etching_saturation_thickness_m=um_to_m(self.etching_saturation_thickness_um),
            etching_impingement_bonus=float(self.etching_impingement_bonus),
            etching_shear_coeff=float(self.etching_shear_coeff),
            pre_alpha=float(self.pre_alpha),
            pre_beta=float(self.pre_beta),
            pre_grid_size_m=mm_to_m(self.pre_grid_size_mm),
            pre_q_ref_m3_s=ml_per_min_to_m3_per_s(self.pre_q_ref_ml_min),
            pre_gamma_base_per_m=per_mm_to_per_m(self.pre_gamma_base),
            pre_defect_count=self.pre_defect_count,
            pre_defect_cali=float(self.pre_defect_cali),
            pre_trans_sensitivity=float(self.pre_trans_sensitivity),
            pre_redep_coeff=float(self.pre_redep_coeff),
            pre_undercut_coeff=float(self.pre_undercut_coeff),
            pre_defect_size_m=float(self.pre_defect_size_nm) * 1.0e-9,
            pre_seed=self.pre_seed,
            charging_efficiency=float(self.charging_efficiency),
            charging_interfacial_relax_coeff=float(self.charging_interfacial_relax_coeff),
            charging_rpm_factor=float(self.charging_rpm_factor),
            surface_diffusion_coeff_m2_s=float(self.surface_diffusion_coeff) * 1.0e-6,
            charging_diffusion_stability_limit=float(self.charging_diffusion_stability_limit),
            charging_spray_radius_m=mm_to_m(self.charging_spray_radius_mm),
            charging_base_spin_decay_per_s=float(self.charging_base_spin_decay_per_s),
            kpfm_capacitance=float(self.kpfm_capacitance),
            critical_dewetting_override=self.critical_dewetting_override,
            edge_exclusion_override=self.edge_exclusion_override,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimConfig:
        """Create a SimConfig from a partial or complete dictionary."""
        valid_keys = set(PARAMETER_REGISTRY.keys())
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in valid_keys:
                continue
            meta = PARAMETER_REGISTRY[key]
            kwargs[key] = int(value) if meta.param_type == "int" else float(value)
        for flag in ("critical_dewetting_override", "edge_exclusion_override"):
            if flag in data:
                kwargs[flag] = bool(data[flag])
        return cls(**kwargs)
