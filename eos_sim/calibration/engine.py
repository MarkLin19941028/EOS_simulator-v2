"""Headless AutoTuner v2 engine: DOE calibration, OAT sensitivity, and Optuna search."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import logging
import math
import threading
from typing import Callable, Sequence

import numpy as np
import optuna

from eos_sim.calibration.metrics import (
    apply_bin_count_weighting,
    compute_parameter_identifiability,
    compute_spatial_weights,
    detect_boundary_hits,
    evaluate_radial_fit,
    prepare_radial_comparison,
    should_use_log_scale,
    solve_global_scale_factor,
)
from eos_sim.calibration.models import (
    CalibrationDatasetEntry,
    CalibrationResult,
    CalibrationTarget,
    DEFAULT_NORMALIZATION_MODE,
    DEFAULT_SPATIAL_WEIGHTING_MODE,
    DatasetSplit,
    EntryCalibrationEvaluation,
    MultiFidelityCandidate,
    MultiFidelityReport,
    NormalizationMode,
    ParameterSensitivity,
    ResolvedParameterSpec,
    SensitivityReport,
    SpatialWeightingMode,
    TrialRecord,
    TuningParameterSpec,
    VALID_NORMALIZATION_MODES,
    VALID_SPATIAL_WEIGHTING_MODES,
    apply_params_to_sim_config,
    fold_global_scale_into_config,
)
from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import (
    EnvironmentProperties,
    MachineConfig,
    Recipe,
    WaferGeometry,
)
from eos_sim.core.units import m_to_mm
from eos_sim.physics.film_solver import ExecutionMode, resolve_eos_sim_threads
from eos_sim.physics.liquid_cache import (
    LIQUID_CONFIG_FIELDS,
    LiquidTrajectory,
    LiquidTrajectoryCache,
    compute_liquid_cache_key,
    replay_coupled_modules,
)
from eos_sim.physics.pre import PREResult
from eos_sim.physics.radial import RadialProfile, bin_radial_samples, compute_radial_profile
from eos_sim.physics.runner import SimulationResult, build_coupled_module, run_simulation

CORE_PARAMETERS_BY_TARGET: dict[CalibrationTarget, tuple[str, ...]] = {
    "etching": (
        "etching_tau_s",
        "etching_saturation_thickness_um",
        "etching_impingement_bonus",
        "etching_shear_coeff",
        "etching_global_scale",
    ),
    "pre": (
        "pre_alpha",
        "pre_beta",
        "pre_redep_coeff",
        "pre_undercut_coeff",
    ),
    "charging": (
        "charging_efficiency",
        "charging_interfacial_relax_coeff",
        "surface_diffusion_coeff",
    ),
}

_PURE_SCALE_PARAMS_BY_TARGET: dict[CalibrationTarget, frozenset[str]] = {
    "etching": frozenset({"etching_global_scale"}),
    "pre": frozenset(),
    "charging": frozenset({"charging_efficiency"}),
}
_LOGGER = logging.getLogger(__name__)

UPSTREAM_THIN_FILM_PARAMETERS: tuple[str, ...] = (
    "nozzle_impact_radius_mm",
    "critical_dewetting_thickness_um",
    "leveling_coeff",
    "rpm_evap_coeff",
)


def upstream_tuning_parameters() -> list[TuningParameterSpec]:
    """Return TuningParameterSpec entries for the optional upstream Thin Film group."""
    return [TuningParameterSpec(name=name) for name in UPSTREAM_THIN_FILM_PARAMETERS]


@dataclass(frozen=True)
class _ResolvedRunContext:
    machine: MachineConfig
    edge_exclusion_mm: float
    pre_seed: int | None
    resolved_params: tuple[ResolvedParameterSpec, ...]
    baseline_params: dict[str, float]


def default_tuning_parameters(
    target: CalibrationTarget,
    normalization: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
    include_upstream: bool = False,
) -> list[TuningParameterSpec]:
    """Return the focused set of physically meaningful parameters for a target module."""
    if normalization not in VALID_NORMALIZATION_MODES:
        raise ValueError(f"Unsupported normalization mode: {normalization!r}")
    names = list(CORE_PARAMETERS_BY_TARGET[target])
    if normalization != "none":
        excluded = _PURE_SCALE_PARAMS_BY_TARGET[target]
        names = [n for n in names if n not in excluded]
    if include_upstream:
        for up_name in UPSTREAM_THIN_FILM_PARAMETERS:
            if up_name not in names:
                names.append(up_name)
    return [TuningParameterSpec(name=name) for name in names]


def resolve_parameter_space(
    parameters: Sequence[TuningParameterSpec],
    base_config: SimConfig,
) -> tuple[ResolvedParameterSpec, ...]:
    """Resolve parameter bounds, baseline values, and automatic log-scale flags."""
    if not parameters:
        raise ValueError("At least one tuning parameter must be provided")

    seen: set[str] = set()
    resolved: list[ResolvedParameterSpec] = []
    for spec in parameters:
        if spec.name in seen:
            raise ValueError(f"Duplicate tuning parameter {spec.name!r}")
        seen.add(spec.name)

        meta = PARAMETER_REGISTRY[spec.name]
        low = float(meta.bounds[0]) if spec.low is None else float(spec.low)
        high = float(meta.bounds[1]) if spec.high is None else float(spec.high)
        if low >= high:
            raise ValueError(
                f"Parameter {spec.name!r} requires low < high, got ({low}, {high})"
            )

        if spec.log_scale is None:
            use_log = should_use_log_scale(low, high, meta_log_scale=meta.log_scale)
        else:
            if spec.log_scale and low <= 0.0:
                raise ValueError(
                    f"Parameter {spec.name!r} cannot use log_scale=True with low={low} <= 0"
                )
            use_log = spec.log_scale

        raw_base = float(getattr(base_config, spec.name))
        clamped_base = min(max(raw_base, low), high)
        resolved.append(
            ResolvedParameterSpec(
                name=spec.name,
                label=meta.label,
                unit=meta.unit,
                param_type=meta.param_type,
                low=low,
                high=high,
                use_log_scale=use_log,
                baseline_value=clamped_base,
            )
        )
    return tuple(resolved)


def _resolve_run_context(
    target: CalibrationTarget,
    base_config: SimConfig,
    parameters: Sequence[TuningParameterSpec] | None,
    normalization: NormalizationMode,
    edge_exclusion_mm: float | None,
    default_machine: MachineConfig | None,
    pre_seed: int | None,
) -> _ResolvedRunContext:
    machine = default_machine if default_machine is not None else MachineConfig.eos()
    eff_edge_mm = (
        float(machine.wafer.edge_exclusion_mm)
        if edge_exclusion_mm is None
        else float(edge_exclusion_mm)
    )
    eff_pre_seed = (
        (pre_seed if pre_seed is not None else base_config.pre_seed)
        if target == "pre"
        else None
    )
    param_specs = (
        list(parameters)
        if parameters is not None
        else default_tuning_parameters(target, normalization=normalization)
    )
    resolved = resolve_parameter_space(param_specs, base_config)
    baseline_params = {spec.name: spec.baseline_value for spec in resolved}
    return _ResolvedRunContext(
        machine=machine,
        edge_exclusion_mm=eff_edge_mm,
        pre_seed=eff_pre_seed,
        resolved_params=resolved,
        baseline_params=baseline_params,
    )


def _make_trial_config(
    base_config: SimConfig,
    params: dict[str, float],
    ctx: _ResolvedRunContext,
    grid_resolution: int | None,
) -> SimConfig:
    extra: dict[str, float | int] = {}
    if ctx.pre_seed is not None:
        extra["pre_seed"] = ctx.pre_seed
    if grid_resolution is not None:
        extra["grid_resolution"] = grid_resolution
    return apply_params_to_sim_config(base_config, params, **extra)


def compute_pre_radial_pct_profile(
    pre_result: PREResult,
    *,
    wafer_radius_mm: float,
    interval_mm: float,
    edge_exclusion_mm: float = 0.0,
) -> RadialProfile:
    """Bin particle removal states radially into a PRE% (0..100%) RadialProfile."""
    r_mm = (
        pre_result.initial_defect_r_mm
        if pre_result.initial_defect_r_mm.size == pre_result.final_defect_state.size
        else np.hypot(pre_result.final_defect_x_mm, pre_result.final_defect_y_mm)
    )
    removed = (pre_result.final_defect_state >= 2).astype(np.float64) * 100.0
    return bin_radial_samples(
        r_mm,
        removed,
        wafer_radius_mm=wafer_radius_mm,
        interval_mm=interval_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )


def is_downstream_only_parameter_set(
    parameters: Sequence[ResolvedParameterSpec | TuningParameterSpec],
) -> bool:
    """Return True when every tuned parameter only affects downstream physics modules."""
    if not parameters:
        return False
    return all(
        spec.name not in LIQUID_CONFIG_FIELDS and spec.name != "grid_resolution"
        for spec in parameters
    )


def _extract_target_radial_profile(
    sim_res: SimulationResult,
    sim_config: SimConfig,
    target: CalibrationTarget,
    edge_exclusion_mm: float | None = None,
) -> tuple[RadialProfile, float]:
    wafer_radius_mm = m_to_mm(sim_res.grid.wafer_radius_m)
    eff_ee = (
        float(sim_res.edge_exclusion_mm)
        if edge_exclusion_mm is None
        else float(edge_exclusion_mm)
    )
    needs_rebin = edge_exclusion_mm is not None and not math.isclose(
        eff_ee, float(sim_res.edge_exclusion_mm)
    )
    if target == "etching":
        etch_res = sim_res.module_outputs["etching"]
        profile = (
            compute_radial_profile(
                etch_res.final_etch_amount,
                sim_res.grid,
                interval_mm=sim_config.report_interval_mm,
                edge_exclusion_mm=eff_ee,
            )
            if needs_rebin
            else etch_res.radial_etch_amount
        )
    elif target == "pre":
        pre_res: PREResult = sim_res.module_outputs["pre"]
        profile = compute_pre_radial_pct_profile(
            pre_res,
            wafer_radius_mm=wafer_radius_mm,
            interval_mm=sim_config.report_interval_mm,
            edge_exclusion_mm=eff_ee,
        )
    else:
        chg_res = sim_res.module_outputs["charging"]
        profile = (
            compute_radial_profile(
                chg_res.final_surface_potential_v,
                sim_res.grid,
                interval_mm=sim_config.report_interval_mm,
                edge_exclusion_mm=eff_ee,
            )
            if needs_rebin
            else chg_res.radial_surface_potential_v
        )
    return profile, wafer_radius_mm


def _run_target_radial_profile(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    target: CalibrationTarget,
    dt_macro_s: float | None,
    initial_film_thickness_um: float,
    cached_trajectory: LiquidTrajectory | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
    edge_exclusion_mm: float | None = None,
    execution_mode: ExecutionMode = "auto",
) -> tuple[RadialProfile, float]:
    if cached_trajectory is not None:
        sim_res = replay_coupled_modules(
            cached_trajectory,
            recipe,
            sim_config,
            module_names=(target,),
            record_keyframes=False,
            wafer=wafer,
            machine_config=machine,
            environment=environment,
        )
        if sim_res is None:
            raise RuntimeError(f"Cached replay cancelled/failed for recipe {recipe.name!r}")
        return _extract_target_radial_profile(
            sim_res, sim_config, target, edge_exclusion_mm=edge_exclusion_mm
        )

    modules = [build_coupled_module(target, record_keyframes=False)]
    sim_res = run_simulation(
        recipe,
        machine,
        sim_config,
        modules=modules,
        wafer=wafer,
        environment=environment,
        dt_macro_s=dt_macro_s,
        initial_film_thickness_um=initial_film_thickness_um,
        record_keyframes=False,
        execution_mode=execution_mode,
    )
    return _extract_target_radial_profile(
        sim_res, sim_config, target, edge_exclusion_mm=edge_exclusion_mm
    )


def _prepopulate_liquid_trajectories(
    entries: Sequence[CalibrationDatasetEntry],
    sim_config: SimConfig,
    default_machine: MachineConfig,
    *,
    initial_film_thickness_um: float,
    dt_macro_s: float | None,
    cancel_event: threading.Event | None = None,
) -> tuple[LiquidTrajectoryCache, dict[str, LiquidTrajectory]]:
    cache = LiquidTrajectoryCache(max_entries=max(4, len(entries)))
    traj_by_key: dict[str, LiquidTrajectory] = {}
    try:
        for entry in entries:
            if cancel_event is not None and cancel_event.is_set():
                break
            machine = entry.machine_config if entry.machine_config is not None else default_machine
            key = compute_liquid_cache_key(
                entry.recipe,
                machine,
                sim_config,
                grid_resolution=sim_config.grid_resolution,
                initial_film_thickness_um=initial_film_thickness_um,
                dt_macro_s=dt_macro_s,
                wafer=entry.wafer,
                environment=entry.environment,
            )
            if key in traj_by_key:
                continue
            traj = cache.get_or_compute(
                entry.recipe,
                machine,
                sim_config,
                grid_resolution=sim_config.grid_resolution,
                initial_film_thickness_um=initial_film_thickness_um,
                dt_macro_s=dt_macro_s,
                record_keyframes=False,
                wafer=entry.wafer,
                environment=entry.environment,
                cancel_event=cancel_event,
            )
            if traj is not None:
                traj_by_key[key] = traj
    except Exception:
        cache.clear()
        raise
    return cache, traj_by_key


def build_synthetic_dataset_entry(
    *,
    name: str,
    target: CalibrationTarget,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    split: DatasetSplit = "train",
    weight: float = 1.0,
    scale_factor: float = 1.25,
    grid_resolution: int = 40,
    initial_film_thickness_um: float = 0.0,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> CalibrationDatasetEntry:
    """Simulate a quick synthetic radial curve entry for interactive DOE testing."""
    demo_cfg = replace(
        sim_config, grid_resolution=grid_resolution, output_fps=10.0, keyframe_fps=10.0
    )
    profile, _ = _run_target_radial_profile(
        recipe=recipe,
        machine=machine_config,
        sim_config=demo_cfg,
        target=target,
        dt_macro_s=None,
        initial_film_thickness_um=initial_film_thickness_um,
        wafer=wafer,
        environment=environment,
    )
    valid = np.isfinite(profile.mean)
    return CalibrationDatasetEntry(
        name=name,
        recipe=recipe,
        exp_radius_mm=profile.r_centers_mm[valid],
        exp_values=profile.mean[valid] * scale_factor,
        split=split,
        weight=weight,
        machine_config=machine_config,
        target=target,
        wafer=wafer,
        environment=environment,
    )


def _weighted_mean_nrmse(evals: Sequence[EntryCalibrationEvaluation]) -> float:
    total_w = sum(e.weight for e in evals)
    if total_w <= 0.0:
        raise ValueError("Total dataset entry weight must be > 0")
    return float(sum(e.weight * e.nrmse for e in evals) / total_w)


def _filter_cached_trajectories(
    entries: Sequence[CalibrationDatasetEntry],
    cached_trajs: dict[str, LiquidTrajectory] | None,
    sim_config: SimConfig,
    default_machine: MachineConfig,
    *,
    initial_film_thickness_um: float,
    dt_macro_s: float | None,
) -> dict[str, LiquidTrajectory] | None:
    """Return the subset of cached_trajs needed by entries, or None."""
    if not cached_trajs:
        return None
    subset: dict[str, LiquidTrajectory] = {}
    for entry in entries:
        machine = entry.machine_config if entry.machine_config is not None else default_machine
        key = compute_liquid_cache_key(
            entry.recipe,
            machine,
            sim_config,
            grid_resolution=sim_config.grid_resolution,
            initial_film_thickness_um=initial_film_thickness_um,
            dt_macro_s=dt_macro_s,
            wafer=entry.wafer,
            environment=entry.environment,
        )
        traj = cached_trajs.get(key)
        if traj is not None:
            subset[key] = traj
    return subset or None


def _evaluate_dataset_worker(
    entries: Sequence[CalibrationDatasetEntry],
    sim_config: SimConfig,
    default_machine: MachineConfig,
    target: CalibrationTarget,
    normalization: NormalizationMode,
    edge_exclusion_mm: float,
    dt_macro_s: float | None,
    initial_film_thickness_um: float,
    fixed_scale_factor: float | None = None,
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
    cached_trajectories: dict[str, LiquidTrajectory] | None = None,
    bin_count_weighting: bool = False,
    execution_mode: ExecutionMode = "auto",
) -> tuple[float, list[EntryCalibrationEvaluation], float | None]:
    """Top-level worker evaluating a parameter set across DOE entries."""
    eff_cached = cached_trajectories
    profiles: list[tuple[CalibrationDatasetEntry, RadialProfile, float]] = []
    for entry in entries:
        machine = entry.machine_config if entry.machine_config is not None else default_machine
        cached_traj: LiquidTrajectory | None = None
        if eff_cached:
            key = compute_liquid_cache_key(
                entry.recipe,
                machine,
                sim_config,
                grid_resolution=sim_config.grid_resolution,
                initial_film_thickness_um=initial_film_thickness_um,
                dt_macro_s=dt_macro_s,
                wafer=entry.wafer,
                environment=entry.environment,
            )
            cached_traj = eff_cached.get(key)
        profile, wafer_radius_mm = _run_target_radial_profile(
            recipe=entry.recipe,
            machine=machine,
            sim_config=sim_config,
            target=target,
            dt_macro_s=dt_macro_s,
            initial_film_thickness_um=initial_film_thickness_um,
            cached_trajectory=cached_traj,
            wafer=entry.wafer,
            environment=entry.environment,
            edge_exclusion_mm=edge_exclusion_mm,
            execution_mode=execution_mode,
        )
        profiles.append((entry, profile, wafer_radius_mm))

    scale_factor: float | None = None
    if normalization == "global_scale":
        if fixed_scale_factor is None:
            pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
            sw_list: list[np.ndarray] = []
            for entry, profile, wafer_radius_mm in profiles:
                valid_r, exp_raw, pred_raw, _ = prepare_radial_comparison(
                    r_exp_mm=entry.exp_radius_mm,
                    y_exp_raw=entry.exp_values,
                    sim_profile=profile,
                    wafer_radius_mm=wafer_radius_mm,
                    edge_exclusion_mm=edge_exclusion_mm,
                )
                pairs.append((exp_raw, pred_raw, entry.weight))
                sw = compute_spatial_weights(valid_r, mode=spatial_weighting)
                if bin_count_weighting:
                    sw = apply_bin_count_weighting(
                        sw, valid_r, profile, spatial_weighting=spatial_weighting
                    )
                sw_list.append(sw)
            scale_factor = solve_global_scale_factor(pairs, spatial_weights=sw_list)
        else:
            scale_factor = float(fixed_scale_factor)

    evals: list[EntryCalibrationEvaluation] = []
    for entry, profile, wafer_radius_mm in profiles:
        ev = evaluate_radial_fit(
            r_exp_mm=entry.exp_radius_mm,
            y_exp_raw=entry.exp_values,
            sim_profile=profile,
            wafer_radius_mm=wafer_radius_mm,
            edge_exclusion_mm=edge_exclusion_mm,
            normalization=normalization,
            entry_name=entry.name,
            split=entry.split,
            weight=entry.weight,
            scale_factor=scale_factor,
            spatial_weighting=spatial_weighting,
            bin_count_weighting=bin_count_weighting,
        )
        evals.append(ev)
    return _weighted_mean_nrmse(evals), evals, scale_factor


def _oat_perturbation_values(spec: ResolvedParameterSpec) -> tuple[float, float]:
    """Compute +/-25% span OAT probe values in log10 or linear space, clamped to bounds."""
    if spec.use_log_scale:
        log_lo = math.log10(spec.low)
        log_hi = math.log10(spec.high)
        log_base = math.log10(max(spec.low, min(spec.high, spec.baseline_value)))
        step = 0.25 * (log_hi - log_lo)
        val_lo = 10.0 ** max(log_lo, log_base - step)
        val_hi = 10.0 ** min(log_hi, log_base + step)
    else:
        step = 0.25 * (spec.high - spec.low)
        val_lo = max(spec.low, spec.baseline_value - step)
        val_hi = min(spec.high, spec.baseline_value + step)

    if spec.param_type == "int":
        val_lo = float(round(val_lo))
        val_hi = float(round(val_hi))
    return float(val_lo), float(val_hi)


def _mean_profile_shift(
    evals_perturbed: Sequence[EntryCalibrationEvaluation],
    evals_base: Sequence[EntryCalibrationEvaluation],
) -> float:
    total_w = 0.0
    weighted_shift = 0.0
    for ep, eb in zip(evals_perturbed, evals_base):
        diff = ep.pred_eval - eb.pred_eval
        sw = compute_spatial_weights(ep.r_mm, mode=ep.spatial_weighting)
        rms_shift = float(math.sqrt(float(np.sum(sw * (diff * diff)))))
        weighted_shift += ep.weight * rms_shift
        total_w += ep.weight
    return weighted_shift / total_w if total_w > 0.0 else 0.0


def _apply_default_environment(
    entries: Sequence[CalibrationDatasetEntry],
    default_environment: EnvironmentProperties | None,
) -> list[CalibrationDatasetEntry]:
    if default_environment is None:
        return list(entries)
    return [
        replace(e, environment=default_environment) if e.environment is None else e
        for e in entries
    ]


def run_sensitivity_analysis(
    dataset: Sequence[CalibrationDatasetEntry],
    base_config: SimConfig,
    *,
    target: CalibrationTarget = "etching",
    parameters: Sequence[TuningParameterSpec] | None = None,
    normalization: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
    edge_exclusion_mm: float | None = None,
    default_machine: MachineConfig | None = None,
    default_environment: EnvironmentProperties | None = None,
    n_workers: int | None = None,
    calibration_grid_resolution: int | None = None,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    pre_seed: int | None = None,
    use_liquid_cache: bool = True,
    cancel_event: threading.Event | None = None,
) -> SensitivityReport:
    """Perform One-at-a-Time (OAT) parameter sensitivity screening on training entries."""
    effective_workers = resolve_eos_sim_threads() if n_workers is None else n_workers
    if effective_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {effective_workers}")
    if spatial_weighting not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(f"Unsupported spatial weighting mode: {spatial_weighting!r}")
    train_entries = _apply_default_environment(
        [e for e in dataset if e.split == "train"], default_environment
    )
    if not train_entries:
        raise ValueError("Sensitivity analysis requires at least one 'train' entry in dataset")

    ctx = _resolve_run_context(
        target=target,
        base_config=base_config,
        parameters=parameters,
        normalization=normalization,
        edge_exclusion_mm=edge_exclusion_mm,
        default_machine=default_machine,
        pre_seed=pre_seed,
    )
    base_cfg = _make_trial_config(
        base_config, ctx.baseline_params, ctx, calibration_grid_resolution
    )

    liquid_cache: LiquidTrajectoryCache | None = None
    cached_trajs: dict[str, LiquidTrajectory] | None = None
    if use_liquid_cache and is_downstream_only_parameter_set(ctx.resolved_params):
        liquid_cache, cached_trajs = _prepopulate_liquid_trajectories(
            train_entries,
            base_cfg,
            ctx.machine,
            initial_film_thickness_um=initial_film_thickness_um,
            dt_macro_s=dt_macro_s,
            cancel_event=cancel_event,
        )

    use_bin_count_weights = target == "pre"

    try:
        base_loss, base_evals, _ = _evaluate_dataset_worker(
            train_entries,
            base_cfg,
            ctx.machine,
            target,
            normalization,
            ctx.edge_exclusion_mm,
            dt_macro_s,
            initial_film_thickness_um,
            spatial_weighting=spatial_weighting,
            cached_trajectories=cached_trajs,
            bin_count_weighting=use_bin_count_weights,
        )

        probe_jobs: list[tuple[ResolvedParameterSpec, float, float, SimConfig, SimConfig]] = []
        for spec in ctx.resolved_params:
            val_lo, val_hi = _oat_perturbation_values(spec)
            params_lo = dict(ctx.baseline_params)
            params_lo[spec.name] = val_lo
            params_hi = dict(ctx.baseline_params)
            params_hi[spec.name] = val_hi

            cfg_lo = _make_trial_config(base_config, params_lo, ctx, calibration_grid_resolution)
            cfg_hi = _make_trial_config(base_config, params_hi, ctx, calibration_grid_resolution)
            probe_jobs.append((spec, val_lo, val_hi, cfg_lo, cfg_hi))

        probe_results: list[
            tuple[
                tuple[float, list[EntryCalibrationEvaluation], float | None],
                tuple[float, list[EntryCalibrationEvaluation], float | None],
            ]
        ] = []

        if effective_workers == 1:
            for _, _, _, cfg_lo, cfg_hi in probe_jobs:
                if cancel_event is not None and cancel_event.is_set():
                    break
                res_lo = _evaluate_dataset_worker(
                    train_entries,
                    cfg_lo,
                    ctx.machine,
                    target,
                    normalization,
                    ctx.edge_exclusion_mm,
                    dt_macro_s,
                    initial_film_thickness_um,
                    spatial_weighting=spatial_weighting,
                    cached_trajectories=cached_trajs,
                    bin_count_weighting=use_bin_count_weights,
                )
                res_hi = _evaluate_dataset_worker(
                    train_entries,
                    cfg_hi,
                    ctx.machine,
                    target,
                    normalization,
                    ctx.edge_exclusion_mm,
                    dt_macro_s,
                    initial_film_thickness_um,
                    spatial_weighting=spatial_weighting,
                    cached_trajectories=cached_trajs,
                    bin_count_weighting=use_bin_count_weights,
                )
                probe_results.append((res_lo, res_hi))
        else:
            train_cached_trajs = _filter_cached_trajectories(
                train_entries,
                cached_trajs,
                base_cfg,
                ctx.machine,
                initial_film_thickness_um=initial_film_thickness_um,
                dt_macro_s=dt_macro_s,
            )
            with ThreadPoolExecutor(
                max_workers=max(1, min(effective_workers, len(probe_jobs) * 2)),
            ) as pool:
                futures = []
                for _, _, _, cfg_lo, cfg_hi in probe_jobs:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    futures.append(
                        (
                            pool.submit(
                                _evaluate_dataset_worker,
                                train_entries,
                                cfg_lo,
                                ctx.machine,
                                target,
                                normalization,
                                ctx.edge_exclusion_mm,
                                dt_macro_s,
                                initial_film_thickness_um,
                                fixed_scale_factor=None,
                                spatial_weighting=spatial_weighting,
                                cached_trajectories=train_cached_trajs,
                                bin_count_weighting=use_bin_count_weights,
                                execution_mode="serial",
                            ),
                            pool.submit(
                                _evaluate_dataset_worker,
                                train_entries,
                                cfg_hi,
                                ctx.machine,
                                target,
                                normalization,
                                ctx.edge_exclusion_mm,
                                dt_macro_s,
                                initial_film_thickness_um,
                                fixed_scale_factor=None,
                                spatial_weighting=spatial_weighting,
                                cached_trajectories=train_cached_trajs,
                                bin_count_weighting=use_bin_count_weights,
                                execution_mode="serial",
                            ),
                        )
                    )
                for f_lo, f_hi in futures:
                    if cancel_event is not None and cancel_event.is_set():
                        f_lo.cancel()
                        f_hi.cancel()
                        continue
                    probe_results.append((f_lo.result(), f_hi.result()))
    finally:
        if liquid_cache is not None:
            liquid_cache.clear()

    raw_items: list[ParameterSensitivity] = []
    for (spec, val_lo, val_hi, _, _), ((loss_lo, evals_lo, _), (loss_hi, evals_hi, _)) in zip(
        probe_jobs, probe_results
    ):
        delta_loss = max(abs(loss_lo - base_loss), abs(loss_hi - base_loss))
        profile_shift = max(
            _mean_profile_shift(evals_lo, base_evals),
            _mean_profile_shift(evals_hi, base_evals),
        )
        score = delta_loss + 0.5 * profile_shift
        raw_items.append(
            ParameterSensitivity(
                name=spec.name,
                label=spec.label,
                use_log_scale=spec.use_log_scale,
                low_value=val_lo,
                high_value=val_hi,
                loss_at_low=loss_lo,
                loss_at_high=loss_hi,
                delta_loss=delta_loss,
                profile_shift=profile_shift,
                sensitivity_score=score,
                rank=0,
            )
        )

    raw_items.sort(key=lambda item: item.sensitivity_score, reverse=True)
    ranked_items = tuple(
        replace(item, rank=idx + 1) for idx, item in enumerate(raw_items)
    )
    return SensitivityReport(
        target=target,
        normalization=normalization,
        edge_exclusion_mm=ctx.edge_exclusion_mm,
        baseline_loss=base_loss,
        items=ranked_items,
        spatial_weighting=spatial_weighting,
        used_liquid_cache=bool(cached_trajs),
    )


def _suggest_params(
    trial: optuna.trial.Trial,
    resolved: Sequence[ResolvedParameterSpec],
) -> dict[str, float]:
    params: dict[str, float] = {}
    for spec in resolved:
        if spec.param_type == "int":
            val_int = trial.suggest_int(
                spec.name,
                round(spec.low),
                round(spec.high),
                log=spec.use_log_scale,
            )
            params[spec.name] = float(val_int)
        else:
            val_flt = trial.suggest_float(
                spec.name,
                spec.low,
                spec.high,
                log=spec.use_log_scale,
            )
            params[spec.name] = float(val_flt)
    return params


def _run_optuna_stage(
    *,
    stage_specs: Sequence[ResolvedParameterSpec],
    fixed_params: dict[str, float],
    initial_stage_params: dict[str, float],
    train_entries: Sequence[CalibrationDatasetEntry],
    base_config: SimConfig,
    ctx: _ResolvedRunContext,
    target: CalibrationTarget,
    normalization: NormalizationMode,
    spatial_weighting: SpatialWeightingMode,
    grid_resolution: int | None,
    dt_macro_s: float | None,
    initial_film_thickness_um: float,
    n_trials: int,
    n_workers: int,
    seed: int,
    cached_trajs: dict[str, LiquidTrajectory] | None,
    bin_count_weighting: bool,
    stage_label: str | None,
    trial_number_offset: int,
    total_trials_planned: int,
    best_so_far_in: float,
    progress_callback: Callable[[int, int, float], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[dict[str, float], list[TrialRecord], float]:
    """Run one Optuna TPE optimization stage and return (best_stage_params, records, best_so_far)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(
        {
            spec.name: (
                round(initial_stage_params[spec.name])
                if spec.param_type == "int"
                else float(initial_stage_params[spec.name])
            )
            for spec in stage_specs
        }
    )

    records: list[TrialRecord] = []
    best_so_far = best_so_far_in

    def _ask_trial_config() -> tuple[optuna.trial.Trial, dict[str, float], SimConfig]:
        trial = study.ask()
        stage_p = _suggest_params(trial, stage_specs)
        merged = dict(fixed_params)
        merged.update(stage_p)
        trial_cfg = _make_trial_config(base_config, merged, ctx, grid_resolution)
        return trial, merged, trial_cfg

    def _record_trial(
        trial: optuna.trial.Trial, merged_params: dict[str, float], loss: float
    ) -> None:
        nonlocal best_so_far
        study.tell(trial, loss)
        best_so_far = min(best_so_far, loss)
        records.append(
            TrialRecord(
                trial_number=trial_number_offset + trial.number,
                params=merged_params,
                train_loss=loss,
                best_so_far=best_so_far,
                stage=stage_label,
            )
        )
        if progress_callback is not None:
            progress_callback(
                trial_number_offset + len(records), total_trials_planned, best_so_far
            )

    if n_workers == 1:
        for _ in range(n_trials):
            if cancel_event is not None and cancel_event.is_set():
                break
            trial, merged, trial_cfg = _ask_trial_config()
            try:
                loss, _, _ = _evaluate_dataset_worker(
                    train_entries,
                    trial_cfg,
                    ctx.machine,
                    target,
                    normalization,
                    ctx.edge_exclusion_mm,
                    dt_macro_s,
                    initial_film_thickness_um,
                    spatial_weighting=spatial_weighting,
                    cached_trajectories=cached_trajs,
                    bin_count_weighting=bin_count_weighting,
                )
            except Exception as exc:
                _LOGGER.warning("Calibration trial %d failed: %s", trial.number, exc)
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                continue
            _record_trial(trial, merged, loss)
    else:
        in_flight: dict[
            Future[tuple[float, list[EntryCalibrationEvaluation], float | None]],
            tuple[optuna.trial.Trial, dict[str, float]],
        ] = {}
        submitted = 0

        def _submit_next(pool: ThreadPoolExecutor) -> None:
            nonlocal submitted
            trial, merged, trial_cfg = _ask_trial_config()
            fut = pool.submit(
                _evaluate_dataset_worker,
                train_entries,
                trial_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                fixed_scale_factor=None,
                spatial_weighting=spatial_weighting,
                cached_trajectories=train_cached_trajs,
                bin_count_weighting=bin_count_weighting,
                execution_mode="serial",
            )
            in_flight[fut] = (trial, merged)
            submitted += 1

        ref_cfg = _make_trial_config(base_config, fixed_params, ctx, grid_resolution)
        train_cached_trajs = _filter_cached_trajectories(
            train_entries,
            cached_trajs,
            ref_cfg,
            ctx.machine,
            initial_film_thickness_um=initial_film_thickness_um,
            dt_macro_s=dt_macro_s,
        )
        with ThreadPoolExecutor(
            max_workers=max(1, min(n_workers, n_trials)),
        ) as pool:
            while submitted < n_trials and len(in_flight) < n_workers:
                if cancel_event is not None and cancel_event.is_set():
                    break
                _submit_next(pool)
            while in_flight:
                if cancel_event is not None and cancel_event.is_set():
                    for fut in list(in_flight):
                        if fut.cancel():
                            in_flight.pop(fut, None)
                    if not in_flight:
                        break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    trial, merged = in_flight.pop(fut)
                    try:
                        loss, _, _ = fut.result()
                    except Exception as exc:
                        _LOGGER.warning("Calibration trial %d failed: %s", trial.number, exc)
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    else:
                        _record_trial(trial, merged, loss)
                    if submitted < n_trials and not (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        _submit_next(pool)

    if records:
        best_stage = {spec.name: float(study.best_params[spec.name]) for spec in stage_specs}
    else:
        best_stage = {spec.name: float(initial_stage_params[spec.name]) for spec in stage_specs}
    return best_stage, records, best_so_far


def _narrowed_local_specs(
    resolved_params: Sequence[ResolvedParameterSpec],
    center_params: dict[str, float],
    half_fraction: float = 0.15,
) -> tuple[ResolvedParameterSpec, ...]:
    """Narrow search bounds around center_params for local high-resolution refinement."""
    narrowed: list[ResolvedParameterSpec] = []
    for spec in resolved_params:
        center = float(center_params[spec.name])
        if spec.use_log_scale:
            log_lo = math.log10(spec.low)
            log_hi = math.log10(spec.high)
            log_c = math.log10(max(spec.low, min(spec.high, center)))
            half = half_fraction * (log_hi - log_lo)
            lo = 10.0 ** max(log_lo, log_c - half)
            hi = 10.0 ** min(log_hi, log_c + half)
        else:
            half = half_fraction * (spec.high - spec.low)
            lo = max(spec.low, center - half)
            hi = min(spec.high, center + half)
        if lo >= hi:
            lo, hi = spec.low, spec.high
        narrowed.append(
            ResolvedParameterSpec(
                name=spec.name,
                label=spec.label,
                unit=spec.unit,
                param_type=spec.param_type,
                low=lo,
                high=hi,
                use_log_scale=spec.use_log_scale,
                baseline_value=min(max(center, lo), hi),
            )
        )
    return tuple(narrowed)


def _select_top_k_candidates(
    trial_history: Sequence[TrialRecord],
    k: int,
) -> list[TrialRecord]:
    """Return up to k distinct parameter-set trials ordered by lowest train_loss."""
    ordered = sorted(
        (rec for rec in trial_history if math.isfinite(rec.train_loss)),
        key=lambda rec: rec.train_loss,
    )
    selected: list[TrialRecord] = []
    seen_keys: set[tuple[tuple[str, float], ...]] = set()
    for rec in ordered:
        key = tuple((name, float(rec.params[name])) for name in sorted(rec.params))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(rec)
        if len(selected) >= k:
            break
    return selected


def _run_multi_fidelity_verification(
    *,
    trial_history: Sequence[TrialRecord],
    train_entries: Sequence[CalibrationDatasetEntry],
    base_config: SimConfig,
    ctx: _ResolvedRunContext,
    target: CalibrationTarget,
    normalization: NormalizationMode,
    spatial_weighting: SpatialWeightingMode,
    coarse_grid_resolution: int,
    dt_macro_s: float | None,
    initial_film_thickness_um: float,
    verify_top_k: int,
    drift_warning_threshold: float,
    verify_local_refinement_trials: int,
    n_workers: int,
    seed: int,
    fine_cached_trajs: dict[str, LiquidTrajectory] | None,
    coarse_cached_trajs: dict[str, LiquidTrajectory] | None,
    cancel_event: threading.Event | None,
) -> (
    tuple[
        MultiFidelityReport,
        dict[str, float],
        float,
        list[EntryCalibrationEvaluation],
        float | None,
    ]
    | None
):
    """Re-evaluate Top-K coarse candidates at base_config.grid_resolution and select the best."""
    top_records = _select_top_k_candidates(trial_history, verify_top_k)
    if not top_records:
        return None
    candidates: list[MultiFidelityCandidate] = []
    best_idx = 0
    best_fine_nrmse = float("inf")
    best_evals: list[EntryCalibrationEvaluation] = []
    best_k_star: float | None = None

    for rank_idx, rec in enumerate(top_records, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        coarse_nrmse = float(rec.train_loss)
        if target == "pre":
            coarse_cfg = _make_trial_config(
                base_config, rec.params, ctx, coarse_grid_resolution
            )
            coarse_nrmse, _, _ = _evaluate_dataset_worker(
                train_entries,
                coarse_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                spatial_weighting=spatial_weighting,
                cached_trajectories=coarse_cached_trajs,
                bin_count_weighting=False,
            )

        fine_cfg = _make_trial_config(base_config, rec.params, ctx, None)
        fine_nrmse, fine_evals, fine_k_star = _evaluate_dataset_worker(
            train_entries,
            fine_cfg,
            ctx.machine,
            target,
            normalization,
            ctx.edge_exclusion_mm,
            dt_macro_s,
            initial_film_thickness_um,
            spatial_weighting=spatial_weighting,
            cached_trajectories=fine_cached_trajs,
            bin_count_weighting=False,
        )
        abs_drift = abs(fine_nrmse - coarse_nrmse)
        rel_drift = abs_drift / max(abs(coarse_nrmse), 1e-12)
        cand = MultiFidelityCandidate(
            rank_coarse=rank_idx,
            trial_number=rec.trial_number,
            params=dict(rec.params),
            coarse_nrmse=coarse_nrmse,
            fine_nrmse=fine_nrmse,
            abs_drift=abs_drift,
            relative_drift=rel_drift,
            global_scale_factor=fine_k_star,
        )
        candidates.append(cand)
        is_better = not best_evals or (
            math.isfinite(fine_nrmse)
            and (not math.isfinite(best_fine_nrmse) or fine_nrmse < best_fine_nrmse)
        )
        if is_better:
            best_fine_nrmse = fine_nrmse
            best_idx = len(candidates) - 1
            best_evals = fine_evals
            best_k_star = fine_k_star

    if not candidates:
        return None

    chosen = candidates[best_idx]
    chosen_params = dict(chosen.params)
    local_improved = False
    if verify_local_refinement_trials > 0 and not (
        cancel_event is not None and cancel_event.is_set()
    ):
        local_specs = _narrowed_local_specs(ctx.resolved_params, chosen_params)
        local_best_params, _, _ = _run_optuna_stage(
            stage_specs=local_specs,
            fixed_params=chosen_params,
            initial_stage_params=chosen_params,
            train_entries=train_entries,
            base_config=base_config,
            ctx=ctx,
            target=target,
            normalization=normalization,
            spatial_weighting=spatial_weighting,
            grid_resolution=None,
            dt_macro_s=dt_macro_s,
            initial_film_thickness_um=initial_film_thickness_um,
            n_trials=verify_local_refinement_trials,
            n_workers=effective_workers,
            seed=seed + 997,
            cached_trajs=fine_cached_trajs,
            bin_count_weighting=False,
            stage_label=None,
            trial_number_offset=0,
            total_trials_planned=verify_local_refinement_trials,
            best_so_far_in=best_fine_nrmse,
            progress_callback=None,
            cancel_event=cancel_event,
        )
        refined_params = dict(chosen_params)
        refined_params.update(local_best_params)
        refined_cfg = _make_trial_config(base_config, refined_params, ctx, None)
        ref_nrmse, ref_evals, ref_k_star = _evaluate_dataset_worker(
            train_entries,
            refined_cfg,
            ctx.machine,
            target,
            normalization,
            ctx.edge_exclusion_mm,
            dt_macro_s,
            initial_film_thickness_um,
            spatial_weighting=spatial_weighting,
            cached_trajectories=fine_cached_trajs,
            bin_count_weighting=False,
        )
        if math.isfinite(ref_nrmse) and (
            not math.isfinite(best_fine_nrmse) or ref_nrmse < best_fine_nrmse
        ):
            best_fine_nrmse = ref_nrmse
            chosen_params = refined_params
            best_evals = ref_evals
            best_k_star = ref_k_star
            local_improved = True

    mesh_abs_drift = chosen.abs_drift
    mesh_rel_drift = chosen.relative_drift
    drift_warning = (
        f"Coarse-to-fine mesh drift {mesh_rel_drift * 100.0:.1f}% "
        f"(grid {coarse_grid_resolution} -> {base_config.grid_resolution}: "
        f"NRMSE {chosen.coarse_nrmse:.4f} -> {chosen.fine_nrmse:.4f}) exceeds "
        f"threshold {drift_warning_threshold * 100.0:.1f}%."
        if mesh_rel_drift > drift_warning_threshold
        else None
    )
    report = MultiFidelityReport(
        coarse_grid_resolution=coarse_grid_resolution,
        fine_grid_resolution=base_config.grid_resolution,
        top_k_requested=verify_top_k,
        candidates=tuple(candidates),
        selected_rank_coarse=chosen.rank_coarse,
        selected_trial_number=chosen.trial_number,
        coarse_nrmse=chosen.coarse_nrmse,
        fine_nrmse=best_fine_nrmse,
        abs_drift=mesh_abs_drift,
        relative_drift=mesh_rel_drift,
        drift_threshold=drift_warning_threshold,
        drift_warning=drift_warning,
        local_refinement_trials=verify_local_refinement_trials,
        local_refinement_improved=local_improved,
    )
    return report, chosen_params, best_fine_nrmse, best_evals, best_k_star


def run_calibration(
    dataset: Sequence[CalibrationDatasetEntry],
    base_config: SimConfig,
    *,
    target: CalibrationTarget = "etching",
    parameters: Sequence[TuningParameterSpec] | None = None,
    normalization: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
    edge_exclusion_mm: float | None = None,
    default_machine: MachineConfig | None = None,
    default_environment: EnvironmentProperties | None = None,
    n_trials: int = 20,
    n_workers: int | None = None,
    calibration_grid_resolution: int | None = None,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    seed: int = 42,
    pre_seed: int | None = None,
    use_liquid_cache: bool = True,
    hierarchical: bool = False,
    upstream_trials: int | None = None,
    verify_top_k: int = 3,
    drift_warning_threshold: float = 0.15,
    verify_local_refinement_trials: int = 0,
    progress_callback: Callable[[int, int, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> CalibrationResult:
    """Run multi-recipe DOE parameter calibration with Optuna (auto log-scale & multi-worker)."""
    effective_workers = resolve_eos_sim_threads() if n_workers is None else n_workers
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if effective_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {effective_workers}")
    if spatial_weighting not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(f"Unsupported spatial weighting mode: {spatial_weighting!r}")
    if verify_top_k < 0:
        raise ValueError(f"verify_top_k must be >= 0, got {verify_top_k}")
    if drift_warning_threshold < 0.0:
        raise ValueError(
            f"drift_warning_threshold must be >= 0, got {drift_warning_threshold}"
        )
    if verify_local_refinement_trials < 0:
        raise ValueError(
            f"verify_local_refinement_trials must be >= 0, got {verify_local_refinement_trials}"
        )
    if upstream_trials is not None and upstream_trials < 1:
        raise ValueError(f"upstream_trials must be >= 1, got {upstream_trials}")

    train_entries = _apply_default_environment(
        [e for e in dataset if e.split == "train"], default_environment
    )
    val_entries = _apply_default_environment(
        [e for e in dataset if e.split == "validation"], default_environment
    )
    if not train_entries:
        raise ValueError("Calibration dataset must include at least one 'train' entry")

    ctx = _resolve_run_context(
        target=target,
        base_config=base_config,
        parameters=parameters,
        normalization=normalization,
        edge_exclusion_mm=edge_exclusion_mm,
        default_machine=default_machine,
        pre_seed=pre_seed,
    )
    base_eval_cfg = _make_trial_config(
        base_config, ctx.baseline_params, ctx, calibration_grid_resolution
    )

    stage1_specs = [
        s
        for s in ctx.resolved_params
        if s.name in LIQUID_CONFIG_FIELDS or s.name == "grid_resolution"
    ]
    stage2_specs = [
        s
        for s in ctx.resolved_params
        if s.name not in LIQUID_CONFIG_FIELDS and s.name != "grid_resolution"
    ]
    use_hierarchical = bool(hierarchical and stage1_specs and stage2_specs)

    liquid_cache: LiquidTrajectoryCache | None = None
    cached_trajs: dict[str, LiquidTrajectory] | None = None
    fine_liquid_cache: LiquidTrajectoryCache | None = None
    fine_cached_trajs: dict[str, LiquidTrajectory] | None = None
    if not use_hierarchical and use_liquid_cache and is_downstream_only_parameter_set(
        ctx.resolved_params
    ):
        liquid_cache, cached_trajs = _prepopulate_liquid_trajectories(
            train_entries + val_entries,
            base_eval_cfg,
            ctx.machine,
            initial_film_thickness_um=initial_film_thickness_um,
            dt_macro_s=dt_macro_s,
            cancel_event=cancel_event,
        )

    try:
        search_bin_count_weighting = target == "pre"
        trial_history: list[TrialRecord] = []
        best_so_far = float("inf")

        if use_hierarchical:
            s1_trials = (
                upstream_trials
                if upstream_trials is not None
                else max(1, n_trials // 2)
            )
            s2_trials = (
                n_trials
                if upstream_trials is not None
                else max(1, n_trials - s1_trials)
            )
            total_planned = s1_trials + s2_trials
            s1_best, s1_records, best_so_far = _run_optuna_stage(
                stage_specs=stage1_specs,
                fixed_params=ctx.baseline_params,
                initial_stage_params=ctx.baseline_params,
                train_entries=train_entries,
                base_config=base_config,
                ctx=ctx,
                target=target,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                n_trials=s1_trials,
                n_workers=effective_workers,
                seed=seed,
                cached_trajs=None,
                bin_count_weighting=search_bin_count_weighting,
                stage_label="upstream",
                trial_number_offset=0,
                total_trials_planned=total_planned,
                best_so_far_in=best_so_far,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            trial_history.extend(s1_records)

            fixed_for_s2 = dict(ctx.baseline_params)
            fixed_for_s2.update(s1_best)
            if use_liquid_cache and not (cancel_event is not None and cancel_event.is_set()):
                s2_ref_cfg = _make_trial_config(
                    base_config, fixed_for_s2, ctx, calibration_grid_resolution
                )
                liquid_cache, cached_trajs = _prepopulate_liquid_trajectories(
                    train_entries + val_entries,
                    s2_ref_cfg,
                    ctx.machine,
                    initial_film_thickness_um=initial_film_thickness_um,
                    dt_macro_s=dt_macro_s,
                    cancel_event=cancel_event,
                )

            s2_best, s2_records, best_so_far = _run_optuna_stage(
                stage_specs=stage2_specs,
                fixed_params=fixed_for_s2,
                initial_stage_params=ctx.baseline_params,
                train_entries=train_entries,
                base_config=base_config,
                ctx=ctx,
                target=target,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                n_trials=s2_trials,
                n_workers=effective_workers,
                seed=seed + 1,
                cached_trajs=cached_trajs,
                bin_count_weighting=search_bin_count_weighting,
                stage_label="downstream",
                trial_number_offset=len(s1_records),
                total_trials_planned=total_planned,
                best_so_far_in=best_so_far,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            trial_history.extend(s2_records)
            best_params = dict(fixed_for_s2)
            best_params.update(s2_best)
        else:
            best_stage_params, single_records, best_so_far = _run_optuna_stage(
                stage_specs=ctx.resolved_params,
                fixed_params=ctx.baseline_params,
                initial_stage_params=ctx.baseline_params,
                train_entries=train_entries,
                base_config=base_config,
                ctx=ctx,
                target=target,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                n_trials=n_trials,
                n_workers=effective_workers,
                seed=seed,
                cached_trajs=cached_trajs,
                bin_count_weighting=search_bin_count_weighting,
                stage_label=None,
                trial_number_offset=0,
                total_trials_planned=n_trials,
                best_so_far_in=best_so_far,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            trial_history.extend(single_records)
            best_params = (
                dict(best_stage_params)
                if trial_history
                else dict(ctx.baseline_params)
            )

        multi_fidelity_report: MultiFidelityReport | None = None
        mf_outcome: (
            tuple[
                MultiFidelityReport,
                dict[str, float],
                float,
                list[EntryCalibrationEvaluation],
                float | None,
            ]
            | None
        ) = None
        should_verify_mf = (
            calibration_grid_resolution is not None
            and calibration_grid_resolution < base_config.grid_resolution
            and verify_top_k > 0
            and any(math.isfinite(rec.train_loss) for rec in trial_history)
            and not (cancel_event is not None and cancel_event.is_set())
        )
        if should_verify_mf:
            assert calibration_grid_resolution is not None
            if use_liquid_cache and is_downstream_only_parameter_set(ctx.resolved_params):
                fine_base_cfg = _make_trial_config(
                    base_config, ctx.baseline_params, ctx, None
                )
                fine_liquid_cache, fine_cached_trajs = _prepopulate_liquid_trajectories(
                    train_entries + val_entries,
                    fine_base_cfg,
                    ctx.machine,
                    initial_film_thickness_um=initial_film_thickness_um,
                    dt_macro_s=dt_macro_s,
                    cancel_event=cancel_event,
                )
            mf_outcome = _run_multi_fidelity_verification(
                trial_history=trial_history,
                train_entries=train_entries,
                base_config=base_config,
                ctx=ctx,
                target=target,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                coarse_grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                verify_top_k=verify_top_k,
                drift_warning_threshold=drift_warning_threshold,
                verify_local_refinement_trials=verify_local_refinement_trials,
                n_workers=effective_workers,
                seed=seed,
                fine_cached_trajs=fine_cached_trajs,
                coarse_cached_trajs=cached_trajs,
                cancel_event=cancel_event,
            )

        if mf_outcome is not None:
            (
                multi_fidelity_report,
                best_params,
                best_train_nrmse,
                best_train_evals,
                best_k_star,
            ) = mf_outcome
            fine_baseline_cfg = _make_trial_config(
                base_config, ctx.baseline_params, ctx, None
            )
            (
                baseline_train_nrmse,
                baseline_train_evals,
                baseline_k_star,
            ) = _evaluate_dataset_worker(
                train_entries,
                fine_baseline_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                spatial_weighting=spatial_weighting,
                cached_trajectories=fine_cached_trajs,
            )
            if val_entries:
                (
                    baseline_val_nrmse_val,
                    baseline_val_evals,
                    _,
                ) = _evaluate_dataset_worker(
                    val_entries,
                    fine_baseline_cfg,
                    ctx.machine,
                    target,
                    normalization,
                    ctx.edge_exclusion_mm,
                    dt_macro_s,
                    initial_film_thickness_um,
                    fixed_scale_factor=baseline_k_star,
                    spatial_weighting=spatial_weighting,
                    cached_trajectories=fine_cached_trajs,
                )
                baseline_val_nrmse: float | None = baseline_val_nrmse_val
            else:
                baseline_val_nrmse = None
                baseline_val_evals = []

            val_eval_cfg = _make_trial_config(base_config, best_params, ctx, None)
            val_cached_trajs = fine_cached_trajs
        else:
            (
                baseline_train_nrmse,
                baseline_train_evals,
                baseline_k_star,
            ) = _evaluate_dataset_worker(
                train_entries,
                base_eval_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                spatial_weighting=spatial_weighting,
                cached_trajectories=cached_trajs,
            )
            if val_entries:
                (
                    baseline_val_nrmse_val,
                    baseline_val_evals,
                    _,
                ) = _evaluate_dataset_worker(
                    val_entries,
                    base_eval_cfg,
                    ctx.machine,
                    target,
                    normalization,
                    ctx.edge_exclusion_mm,
                    dt_macro_s,
                    initial_film_thickness_um,
                    fixed_scale_factor=baseline_k_star,
                    spatial_weighting=spatial_weighting,
                    cached_trajectories=cached_trajs,
                )
                baseline_val_nrmse = baseline_val_nrmse_val
            else:
                baseline_val_nrmse = None
                baseline_val_evals = []

            best_eval_cfg = _make_trial_config(
                base_config, best_params, ctx, calibration_grid_resolution
            )
            best_train_nrmse, best_train_evals, best_k_star = _evaluate_dataset_worker(
                train_entries,
                best_eval_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                spatial_weighting=spatial_weighting,
                cached_trajectories=cached_trajs,
            )
            val_eval_cfg = best_eval_cfg
            val_cached_trajs = cached_trajs

        if val_entries:
            best_val_nrmse_val, best_val_evals, _ = _evaluate_dataset_worker(
                val_entries,
                val_eval_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                fixed_scale_factor=best_k_star,
                spatial_weighting=spatial_weighting,
                cached_trajectories=val_cached_trajs,
            )
            best_val_nrmse: float | None = best_val_nrmse_val
        else:
            best_val_nrmse = None
            best_val_evals = []
    finally:
        if liquid_cache is not None:
            liquid_cache.clear()
        if fine_liquid_cache is not None:
            fine_liquid_cache.clear()

    best_config_user_res = fold_global_scale_into_config(
        _make_trial_config(base_config, best_params, ctx, None),
        target,
        best_k_star,
    )
    boundary_warnings = detect_boundary_hits(ctx.resolved_params, best_params)
    sorted_history = tuple(sorted(trial_history, key=lambda rec: rec.trial_number))
    is_underdetermined = len(train_entries) < len(ctx.resolved_params)
    underdetermined_warning = (
        f"Underdetermined calibration problem: {len(train_entries)} training DOE curve(s) "
        f"for {len(ctx.resolved_params)} tuned parameter(s). Add more DOE recipes or reduce "
        f"the parameter space to improve identifiability."
        if is_underdetermined
        else None
    )
    if use_hierarchical:
        s1_ident = compute_parameter_identifiability(
            stage1_specs, [rec for rec in sorted_history if rec.stage == "upstream"]
        )
        s2_ident = compute_parameter_identifiability(
            stage2_specs, [rec for rec in sorted_history if rec.stage == "downstream"]
        )
        ident_by_name = {
            item.parameter_name: item for item in (*s1_ident, *s2_ident)
        }
        parameter_identifiability = tuple(
            ident_by_name[spec.name] for spec in ctx.resolved_params
        )
    else:
        parameter_identifiability = compute_parameter_identifiability(
            ctx.resolved_params, sorted_history
        )

    return CalibrationResult(
        target=target,
        normalization=normalization,
        edge_exclusion_mm=ctx.edge_exclusion_mm,
        used_pre_seed=ctx.pre_seed,
        resolved_parameters=ctx.resolved_params,
        baseline_params=ctx.baseline_params,
        best_params=best_params,
        best_config=best_config_user_res,
        baseline_train_nrmse=baseline_train_nrmse,
        best_train_nrmse=best_train_nrmse,
        baseline_val_nrmse=baseline_val_nrmse,
        best_val_nrmse=best_val_nrmse,
        train_evaluations=tuple(best_train_evals),
        validation_evaluations=tuple(best_val_evals),
        baseline_train_evaluations=tuple(baseline_train_evals),
        baseline_validation_evaluations=tuple(baseline_val_evals),
        trial_history=sorted_history,
        n_trials_completed=len(trial_history),
        n_workers=effective_workers,
        global_scale_factor=best_k_star,
        spatial_weighting=spatial_weighting,
        boundary_warnings=boundary_warnings,
        used_liquid_cache=bool(cached_trajs or fine_cached_trajs),
        is_underdetermined=is_underdetermined,
        underdetermined_warning=underdetermined_warning,
        parameter_identifiability=parameter_identifiability,
        used_hierarchical=use_hierarchical,
        stage1_param_names=tuple(s.name for s in stage1_specs) if use_hierarchical else (),
        stage2_param_names=tuple(s.name for s in stage2_specs) if use_hierarchical else (),
        multi_fidelity=multi_fidelity_report,
    )
