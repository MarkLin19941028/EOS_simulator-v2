"""Headless AutoTuner v2 engine: DOE calibration, OAT sensitivity, and Optuna search."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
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
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.core.units import m_to_mm
from eos_sim.physics.liquid_cache import (
    LIQUID_CONFIG_FIELDS,
    LiquidTrajectory,
    LiquidTrajectoryCache,
    compute_liquid_cache_key,
    replay_coupled_modules,
)
from eos_sim.physics.pre import PREResult
from eos_sim.physics.radial import RadialProfile, bin_radial_samples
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
        "pre_gamma_base",
        "pre_redep_coeff",
    ),
    "charging": (
        "charging_efficiency",
        "charging_rpm_factor",
        "surface_diffusion_coeff",
        "charging_base_spin_decay_per_s",
        "kpfm_capacitance",
    ),
}

_PURE_SCALE_PARAMS_BY_TARGET: dict[CalibrationTarget, frozenset[str]] = {
    "etching": frozenset({"etching_global_scale"}),
    "pre": frozenset(),
    "charging": frozenset({"kpfm_capacitance", "charging_efficiency"}),
}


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
) -> list[TuningParameterSpec]:
    """Return the focused set of physically meaningful parameters for a target module."""
    if normalization not in VALID_NORMALIZATION_MODES:
        raise ValueError(f"Unsupported normalization mode: {normalization!r}")
    names = CORE_PARAMETERS_BY_TARGET[target]
    if normalization != "none":
        excluded = _PURE_SCALE_PARAMS_BY_TARGET[target]
        names = tuple(n for n in names if n not in excluded)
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
            use_log = bool(spec.log_scale)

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
        float(base_config.edge_exclusion_mm)
        if edge_exclusion_mm is None
        else float(edge_exclusion_mm)
    )
    eff_pre_seed = (
        int(pre_seed if pre_seed is not None else base_config.pre_seed)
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
    extra: dict[str, float | int] = {"edge_exclusion_mm": ctx.edge_exclusion_mm}
    if ctx.pre_seed is not None:
        extra["pre_seed"] = ctx.pre_seed
    if grid_resolution is not None:
        extra["grid_resolution"] = int(grid_resolution)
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
) -> tuple[RadialProfile, float]:
    wafer_radius_mm = m_to_mm(sim_res.grid.wafer_radius_m)
    if target == "etching":
        profile = sim_res.module_outputs["etching"].radial_etch_amount
    elif target == "pre":
        pre_res: PREResult = sim_res.module_outputs["pre"]
        profile = compute_pre_radial_pct_profile(
            pre_res,
            wafer_radius_mm=wafer_radius_mm,
            interval_mm=sim_config.report_interval_mm,
            edge_exclusion_mm=sim_config.edge_exclusion_mm,
        )
    else:
        profile = sim_res.module_outputs["charging"].radial_surface_potential_v
    return profile, wafer_radius_mm


def _run_target_radial_profile(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    target: CalibrationTarget,
    dt_macro_s: float | None,
    initial_film_thickness_um: float,
    cached_trajectory: LiquidTrajectory | None = None,
) -> tuple[RadialProfile, float]:
    if cached_trajectory is not None:
        sim_res = replay_coupled_modules(
            cached_trajectory,
            recipe,
            sim_config,
            module_names=(target,),
            record_keyframes=False,
        )
        if sim_res is None:
            raise RuntimeError(f"Cached replay cancelled/failed for recipe {recipe.name!r}")
        return _extract_target_radial_profile(sim_res, sim_config, target)

    modules = [build_coupled_module(target, record_keyframes=False)]
    sim_res = run_simulation(
        recipe,
        machine,
        sim_config,
        modules=modules,
        dt_macro_s=dt_macro_s,
        initial_film_thickness_um=initial_film_thickness_um,
        record_keyframes=False,
    )
    return _extract_target_radial_profile(sim_res, sim_config, target)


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
    )


def _weighted_mean_nrmse(evals: Sequence[EntryCalibrationEvaluation]) -> float:
    total_w = sum(e.weight for e in evals)
    if total_w <= 0.0:
        raise ValueError("Total dataset entry weight must be > 0")
    return float(sum(e.weight * e.nrmse for e in evals) / total_w)


_WORKER_CACHED_TRAJECTORIES: dict[str, LiquidTrajectory] | None = None


def _init_worker_liquid_cache(trajs: dict[str, LiquidTrajectory] | None) -> None:
    """Initialize per-process cached liquid trajectories once at worker startup."""
    global _WORKER_CACHED_TRAJECTORIES
    _WORKER_CACHED_TRAJECTORIES = trajs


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
) -> tuple[float, list[EntryCalibrationEvaluation], float | None]:
    """Top-level picklable worker evaluating a parameter set across DOE entries."""
    eff_cached = (
        cached_trajectories if cached_trajectories is not None else _WORKER_CACHED_TRAJECTORIES
    )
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
        val_lo = float(int(round(val_lo)))
        val_hi = float(int(round(val_hi)))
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
    n_workers: int = 1,
    calibration_grid_resolution: int | None = None,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    pre_seed: int | None = None,
    use_liquid_cache: bool = True,
    cancel_event: threading.Event | None = None,
) -> SensitivityReport:
    """Perform One-at-a-Time (OAT) parameter sensitivity screening on training entries."""
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")
    if spatial_weighting not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(f"Unsupported spatial weighting mode: {spatial_weighting!r}")
    train_entries = [e for e in dataset if e.split == "train"]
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

        if n_workers == 1:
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
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker_liquid_cache,
                initargs=(train_cached_trajs,),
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
                                None,
                                spatial_weighting,
                                None,
                                use_bin_count_weights,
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
                                None,
                                spatial_weighting,
                                None,
                                use_bin_count_weights,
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
                int(round(spec.low)),
                int(round(spec.high)),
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
    n_trials: int = 20,
    n_workers: int = 1,
    calibration_grid_resolution: int | None = None,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    seed: int = 42,
    pre_seed: int | None = None,
    use_liquid_cache: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> CalibrationResult:
    """Run multi-recipe DOE parameter calibration with Optuna (auto log-scale & multi-worker)."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")
    if spatial_weighting not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(f"Unsupported spatial weighting mode: {spatial_weighting!r}")

    train_entries = [e for e in dataset if e.split == "train"]
    val_entries = [e for e in dataset if e.split == "validation"]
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

    liquid_cache: LiquidTrajectoryCache | None = None
    cached_trajs: dict[str, LiquidTrajectory] | None = None
    if use_liquid_cache and is_downstream_only_parameter_set(ctx.resolved_params):
        liquid_cache, cached_trajs = _prepopulate_liquid_trajectories(
            train_entries + val_entries,
            base_eval_cfg,
            ctx.machine,
            initial_film_thickness_um=initial_film_thickness_um,
            dt_macro_s=dt_macro_s,
            cancel_event=cancel_event,
        )

    try:
        baseline_train_nrmse, baseline_train_evals, baseline_k_star = _evaluate_dataset_worker(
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
            baseline_val_nrmse_val, baseline_val_evals, _ = _evaluate_dataset_worker(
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
            baseline_val_nrmse: float | None = baseline_val_nrmse_val
        else:
            baseline_val_nrmse = None
            baseline_val_evals = []

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.enqueue_trial(
            {
                spec.name: (
                    int(round(spec.baseline_value))
                    if spec.param_type == "int"
                    else spec.baseline_value
                )
                for spec in ctx.resolved_params
            }
        )

        search_bin_count_weighting = target == "pre"

        trial_history: list[TrialRecord] = []
        best_so_far = float("inf")

        def _ask_trial_config() -> tuple[optuna.trial.Trial, dict[str, float], SimConfig]:
            trial = study.ask()
            params = _suggest_params(trial, ctx.resolved_params)
            trial_cfg = _make_trial_config(base_config, params, ctx, calibration_grid_resolution)
            return trial, params, trial_cfg

        def _record_trial(
            trial: optuna.trial.Trial, params: dict[str, float], loss: float
        ) -> None:
            nonlocal best_so_far
            study.tell(trial, loss)
            best_so_far = min(best_so_far, loss)
            trial_history.append(
                TrialRecord(
                    trial_number=trial.number,
                    params=params,
                    train_loss=loss,
                    best_so_far=best_so_far,
                )
            )
            if progress_callback is not None:
                progress_callback(len(trial_history), n_trials, best_so_far)

        if n_workers == 1:
            for _ in range(n_trials):
                if cancel_event is not None and cancel_event.is_set():
                    break
                trial, params, trial_cfg = _ask_trial_config()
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
                    bin_count_weighting=search_bin_count_weighting,
                )
                _record_trial(trial, params, loss)
        else:
            in_flight: dict[
                Future[tuple[float, list[EntryCalibrationEvaluation], float | None]],
                tuple[optuna.trial.Trial, dict[str, float]],
            ] = {}
            submitted = 0

            def _submit_next(pool: ProcessPoolExecutor) -> None:
                nonlocal submitted
                trial, params, trial_cfg = _ask_trial_config()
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
                    None,
                    spatial_weighting,
                    None,
                    search_bin_count_weighting,
                )
                in_flight[fut] = (trial, params)
                submitted += 1

            train_cached_trajs = _filter_cached_trajectories(
                train_entries,
                cached_trajs,
                base_eval_cfg,
                ctx.machine,
                initial_film_thickness_um=initial_film_thickness_um,
                dt_macro_s=dt_macro_s,
            )
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker_liquid_cache,
                initargs=(train_cached_trajs,),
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
                        trial, params = in_flight.pop(fut)
                        loss, _, _ = fut.result()
                        _record_trial(trial, params, loss)
                        if submitted < n_trials and not (
                            cancel_event is not None and cancel_event.is_set()
                        ):
                            _submit_next(pool)

        best_params: dict[str, float] = (
            {spec.name: float(study.best_params[spec.name]) for spec in ctx.resolved_params}
            if trial_history
            else dict(ctx.baseline_params)
        )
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

        if val_entries:
            best_val_nrmse_val, best_val_evals, _ = _evaluate_dataset_worker(
                val_entries,
                best_eval_cfg,
                ctx.machine,
                target,
                normalization,
                ctx.edge_exclusion_mm,
                dt_macro_s,
                initial_film_thickness_um,
                fixed_scale_factor=best_k_star,
                spatial_weighting=spatial_weighting,
                cached_trajectories=cached_trajs,
            )
            best_val_nrmse: float | None = best_val_nrmse_val
        else:
            best_val_nrmse = None
            best_val_evals = []
    finally:
        if liquid_cache is not None:
            liquid_cache.clear()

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
        n_workers=n_workers,
        global_scale_factor=best_k_star,
        spatial_weighting=spatial_weighting,
        boundary_warnings=boundary_warnings,
        used_liquid_cache=bool(cached_trajs),
        is_underdetermined=is_underdetermined,
        underdetermined_warning=underdetermined_warning,
        parameter_identifiability=parameter_identifiability,
    )
