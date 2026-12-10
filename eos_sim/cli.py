"""Headless command-line interface for single simulation, multi-core batch export, and calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Sequence

from eos_sim.calibration import (
    UPSTREAM_THIN_FILM_PARAMETERS,
    CalibrationDatasetEntry,
    CalibrationTarget,
    DEFAULT_NORMALIZATION_MODE,
    DEFAULT_SPATIAL_WEIGHTING_MODE,
    EntryCalibrationEvaluation,
    MultiFidelityReport,
    NormalizationMode,
    ParameterIdentifiability,
    SpatialWeightingMode,
    TuningParameterSpec,
    default_tuning_parameters,
    parse_experimental_curve_csv,
    run_calibration,
    run_sensitivity_analysis,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import MachineConfig
from eos_sim.core.recipe_io import load_recipe_bundle
from eos_sim.reporting.batch import (
    BatchExportOptions,
    BatchRecipeInput,
    run_batch_export,
    simulate_and_export_recipe,
)

_RECIPE_EXTENSIONS: frozenset[str] = frozenset({".json", ".txt", ".csv"})


def _resolve_machine_override(name: str | None) -> MachineConfig | None:
    if name is None:
        return None
    lowered = name.strip().lower()
    if lowered == "eos":
        return MachineConfig.eos()
    if lowered == "dns":
        return MachineConfig.dns()
    raise ValueError(f"Unsupported machine preset {name!r}; expected 'eos' or 'dns'")


def _load_sim_config_override(path: Path | None) -> SimConfig | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return SimConfig.from_dict(payload)


def _add_common_export_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--machine", choices=["eos", "dns"], default=None, help="Machine preset override")
    parser.add_argument("--config", type=Path, default=None, help="Optional SimConfig JSON override")
    parser.add_argument("--grid", type=int, default=None, help="Grid resolution override")
    parser.add_argument("--etching", action="store_true", help="Enable coupled Etching Amount export")
    parser.add_argument("--pre", action="store_true", help="Enable coupled PRE & Defect Map export")
    parser.add_argument("--charging", action="store_true", help="Enable coupled Charging (KPFM) export")
    parser.add_argument("--moving-pattern", action="store_true", help="Enable Moving Pattern CSV/PNG export")
    parser.add_argument("--video", action="store_true", help="Enable streaming MP4 video export")
    parser.add_argument("--no-film", action="store_true", help="Disable Film CSV/PNG output")
    parser.add_argument("--initial-film-um", type=float, default=0.0, help="Initial uniform film thickness (um)")


def _options_from_args(args: argparse.Namespace, *, max_workers: int = 1) -> BatchExportOptions:
    return BatchExportOptions(
        include_film=not bool(args.no_film),
        include_etching=bool(args.etching),
        include_pre=bool(args.pre),
        include_charging=bool(args.charging),
        include_moving_pattern=bool(args.moving_pattern),
        include_video=bool(args.video),
        por_recipe_name=getattr(args, "por", None),
        generate_por_comparison=not bool(getattr(args, "no_por_comparison", False)),
        max_workers=max_workers,
        initial_film_thickness_um=float(args.initial_film_um),
        grid_resolution_override=args.grid,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    bundle = load_recipe_bundle(args.recipe)
    recipe, loaded_machine, loaded_cfg = bundle.recipe, bundle.machine_config, bundle.sim_config
    machine = _resolve_machine_override(args.machine) or loaded_machine
    sim_cfg = _load_sim_config_override(args.config) or loaded_cfg
    opts = _options_from_args(args, max_workers=1)

    sim_res, files = simulate_and_export_recipe(
        recipe=recipe,
        machine_config=machine,
        sim_config=sim_cfg,
        recipe_output_dir=args.output_dir,
        options=opts,
    )
    summary: dict[str, Any] = {
        "recipe_name": sim_res.recipe_name,
        "total_duration_s": sim_res.total_duration_s,
        "final_wet_coverage_pct": sim_res.final_wet_coverage_pct,
        "dry_out_time_s": sim_res.time_series.dry_out_time_s,
        "mass_balance": asdict(sim_res.mass_balance),
        "output_files": {k: str(v) for k, v in files.items()},
    }
    if args.json_summary is not None:
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _collect_batch_inputs(
    input_dir: Path | None,
    recipe_paths: Sequence[Path] | None,
) -> list[BatchRecipeInput]:
    paths: list[Path] = []
    if input_dir is not None:
        if not input_dir.is_dir():
            raise ValueError(f"--input-dir is not a directory: {input_dir}")
        for child in sorted(input_dir.iterdir()):
            if child.is_file() and child.suffix.lower() in _RECIPE_EXTENSIONS:
                paths.append(child)
    if recipe_paths:
        paths.extend(recipe_paths)
    if not paths:
        raise ValueError("Provide --input-dir and/or --recipes for batch export")
    return [BatchRecipeInput(name=p.stem, recipe_path=p) for p in paths]


def _cmd_batch(args: argparse.Namespace) -> int:
    inputs = _collect_batch_inputs(args.input_dir, args.recipes)
    machine = _resolve_machine_override(args.machine)
    sim_cfg = _load_sim_config_override(args.config)
    opts = _options_from_args(args, max_workers=int(args.workers))

    report = run_batch_export(
        inputs,
        args.output_dir,
        machine_config=machine,
        sim_config=sim_cfg,
        options=opts,
    )
    summary = {
        "output_dir": str(report.output_dir),
        "succeeded": report.succeeded_count,
        "failed": report.failed_count,
        "cancelled": report.cancelled_count,
        "por_recipe_name": report.por_recipe_name,
        "total_duration_s": round(report.total_duration_s, 3),
        "outcomes": [
            {
                "recipe_name": o.recipe_name,
                "status": o.status,
                "duration_s": round(o.duration_s, 3),
                "error": o.error,
                "files": len(o.output_files),
            }
            for o in report.outcomes
        ],
        "comparison_files": {k: str(v) for k, v in report.comparison_files.items()},
    }
    print(json.dumps(summary, indent=2))
    if report.failed_count > 0 and not (args.allow_partial_failure and report.succeeded_count > 0):
        return 1
    return 0


def _load_calibration_dataset(
    args: argparse.Namespace,
    machine_override: MachineConfig | None,
) -> tuple[list[CalibrationDatasetEntry], MachineConfig, SimConfig]:
    entries: list[CalibrationDatasetEntry] = []
    first_machine: MachineConfig | None = machine_override
    first_cfg: SimConfig | None = _load_sim_config_override(args.config)

    if args.manifest is not None:
        manifest_path: Path = args.manifest
        base_dir = manifest_path.parent
        raw_items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("Calibration manifest JSON must be a non-empty list")
        for idx, item in enumerate(raw_items):
            rec_path = Path(item["recipe"])
            if not rec_path.is_absolute():
                rec_path = base_dir / rec_path
            csv_path = Path(item["exp_csv"])
            if not csv_path.is_absolute():
                csv_path = base_dir / csv_path
            bundle = load_recipe_bundle(rec_path)
            rec, rec_machine, rec_cfg = bundle.recipe, bundle.machine_config, bundle.sim_config
            r_arr, v_arr = parse_experimental_curve_csv(csv_path.read_text(encoding="utf-8-sig"))
            if first_machine is None:
                first_machine = rec_machine
            if first_cfg is None:
                first_cfg = rec_cfg
            entries.append(
                CalibrationDatasetEntry(
                    name=str(item.get("name") or rec.name or f"entry_{idx + 1}"),
                    recipe=rec,
                    exp_radius_mm=r_arr,
                    exp_values=v_arr,
                    split=item.get("split", "train"),
                    weight=float(item.get("weight", 1.0)),
                    machine_config=machine_override or rec_machine,
                    target=item.get("target"),
                )
            )
    elif args.recipe is not None and args.exp_csv is not None:
        bundle = load_recipe_bundle(args.recipe)
        rec, rec_machine, rec_cfg = bundle.recipe, bundle.machine_config, bundle.sim_config
        r_arr, v_arr = parse_experimental_curve_csv(args.exp_csv.read_text(encoding="utf-8-sig"))
        first_machine = first_machine or rec_machine
        first_cfg = first_cfg or rec_cfg
        entries.append(
            CalibrationDatasetEntry(
                name=rec.name,
                recipe=rec,
                exp_radius_mm=r_arr,
                exp_values=v_arr,
                split="train",
                weight=1.0,
                machine_config=first_machine,
            )
        )
    else:
        raise ValueError("Provide either --manifest <json> or both --recipe and --exp-csv")

    return entries, (first_machine or MachineConfig.eos()), (first_cfg or SimConfig())


def _sanitize_json_float(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _entry_diagnostic_dict(ev: EntryCalibrationEvaluation) -> dict[str, Any]:
    return {
        "entry_name": ev.entry_name,
        "split": ev.split,
        "weight": ev.weight,
        "nrmse": _sanitize_json_float(ev.nrmse),
        "r2": _sanitize_json_float(ev.r2),
        "exp_wiwnu_pct": _sanitize_json_float(ev.exp_wiwnu_pct),
        "pred_wiwnu_pct": _sanitize_json_float(ev.pred_wiwnu_pct),
        "wiwnu_delta_pct": _sanitize_json_float(ev.wiwnu_delta_pct),
        "zone_metrics": [
            {
                "zone": z.zone,
                "r_min_mm": z.r_min_mm,
                "r_max_mm": z.r_max_mm,
                "point_count": z.point_count,
                "nrmse": _sanitize_json_float(z.nrmse),
                "mean_bias": _sanitize_json_float(z.mean_bias),
            }
            for z in ev.zone_metrics
        ],
    }


def _identifiability_dict(item: ParameterIdentifiability) -> dict[str, Any]:
    return {
        "parameter_name": item.parameter_name,
        "top_trial_count": item.top_trial_count,
        "normalized_range": _sanitize_json_float(item.normalized_range),
        "normalized_iqr": _sanitize_json_float(item.normalized_iqr),
        "status": item.status,
    }


def _multi_fidelity_dict(mf: MultiFidelityReport | None) -> dict[str, Any] | None:
    if mf is None:
        return None
    return {
        "coarse_grid_resolution": mf.coarse_grid_resolution,
        "fine_grid_resolution": mf.fine_grid_resolution,
        "top_k_requested": mf.top_k_requested,
        "selected_rank_coarse": mf.selected_rank_coarse,
        "selected_trial_number": mf.selected_trial_number,
        "coarse_nrmse": _sanitize_json_float(mf.coarse_nrmse),
        "fine_nrmse": _sanitize_json_float(mf.fine_nrmse),
        "abs_drift": _sanitize_json_float(mf.abs_drift),
        "relative_drift": _sanitize_json_float(mf.relative_drift),
        "drift_threshold": _sanitize_json_float(mf.drift_threshold),
        "drift_warning": mf.drift_warning,
        "local_refinement_trials": mf.local_refinement_trials,
        "local_refinement_improved": mf.local_refinement_improved,
        "candidates": [
            {
                "rank_coarse": c.rank_coarse,
                "trial_number": c.trial_number,
                "params": c.params,
                "coarse_nrmse": _sanitize_json_float(c.coarse_nrmse),
                "fine_nrmse": _sanitize_json_float(c.fine_nrmse),
                "abs_drift": _sanitize_json_float(c.abs_drift),
                "relative_drift": _sanitize_json_float(c.relative_drift),
                "global_scale_factor": (
                    _sanitize_json_float(c.global_scale_factor)
                    if c.global_scale_factor is not None
                    else None
                ),
            }
            for c in mf.candidates
        ],
    }


def _cmd_calibrate(args: argparse.Namespace) -> int:
    machine_override = _resolve_machine_override(args.machine)
    entries, default_machine, base_cfg = _load_calibration_dataset(args, machine_override)

    target: CalibrationTarget = args.target
    normalization: NormalizationMode = args.normalization
    spatial_weighting: SpatialWeightingMode = args.spatial_weighting
    params: list[TuningParameterSpec] | None = None
    if args.params:
        params = [
            TuningParameterSpec(name=p.strip())
            for p in args.params.split(",")
            if p.strip()
        ]
        if getattr(args, "include_upstream", False):
            existing = {p.name for p in params}
            for up_name in UPSTREAM_THIN_FILM_PARAMETERS:
                if up_name not in existing:
                    params.append(TuningParameterSpec(name=up_name))
    elif getattr(args, "include_upstream", False):
        params = default_tuning_parameters(
            target, normalization=normalization, include_upstream=True
        )

    sensitivity_items: list[dict[str, Any]] = []
    if args.sensitivity:
        oat = run_sensitivity_analysis(
            entries,
            base_cfg,
            target=target,
            parameters=params,
            normalization=normalization,
            spatial_weighting=spatial_weighting,
            edge_exclusion_mm=args.edge_exclusion_mm,
            default_machine=default_machine,
            n_workers=int(args.workers),
            calibration_grid_resolution=args.grid,
            pre_seed=args.pre_seed,
        )
        sensitivity_items = [asdict(item) for item in oat.items]

    result = run_calibration(
        entries,
        base_cfg,
        target=target,
        parameters=params,
        normalization=normalization,
        spatial_weighting=spatial_weighting,
        edge_exclusion_mm=args.edge_exclusion_mm,
        default_machine=default_machine,
        n_trials=int(args.trials),
        n_workers=int(args.workers),
        calibration_grid_resolution=args.grid,
        seed=int(args.seed),
        pre_seed=args.pre_seed,
        hierarchical=bool(getattr(args, "hierarchical", False)),
        upstream_trials=getattr(args, "upstream_trials", None),
        verify_top_k=int(getattr(args, "verify_top_k", 3)),
        drift_warning_threshold=float(getattr(args, "drift_warning_threshold", 0.15)),
        verify_local_refinement_trials=int(
            getattr(args, "verify_local_refinement_trials", 0)
        ),
    )

    if args.output_config is not None:
        args.output_config.parent.mkdir(parents=True, exist_ok=True)
        args.output_config.write_text(
            json.dumps(result.best_config.to_dict(), indent=2), encoding="utf-8"
        )

    payload: dict[str, Any] = {
        "target": result.target,
        "normalization": result.normalization,
        "spatial_weighting": result.spatial_weighting,
        "global_scale_factor": result.global_scale_factor,
        "edge_exclusion_mm": result.edge_exclusion_mm,
        "used_pre_seed": result.used_pre_seed,
        "baseline_train_nrmse": result.baseline_train_nrmse,
        "best_train_nrmse": result.best_train_nrmse,
        "baseline_val_nrmse": result.baseline_val_nrmse,
        "best_val_nrmse": result.best_val_nrmse,
        "best_params": result.best_params,
        "boundary_warnings": [asdict(w) for w in result.boundary_warnings],
        "is_underdetermined": result.is_underdetermined,
        "underdetermined_warning": result.underdetermined_warning,
        "parameter_identifiability": [
            _identifiability_dict(item) for item in result.parameter_identifiability
        ],
        "used_liquid_cache": result.used_liquid_cache,
        "used_hierarchical": result.used_hierarchical,
        "stage1_param_names": list(result.stage1_param_names),
        "stage2_param_names": list(result.stage2_param_names),
        "multi_fidelity": _multi_fidelity_dict(result.multi_fidelity),
        "train_diagnostics": [_entry_diagnostic_dict(ev) for ev in result.train_evaluations],
        "validation_diagnostics": [
            _entry_diagnostic_dict(ev) for ev in result.validation_evaluations
        ],
        "n_trials_completed": result.n_trials_completed,
        "sensitivity": sensitivity_items,
    }
    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser for eos-sim."""
    parser = argparse.ArgumentParser(
        prog="eos-sim",
        description="Headless CLI for EOS Simulator v2 (single run, multi-core batch, DOE calibration).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Simulate a single recipe and export CSV/PNG/MP4 outputs.")
    p_run.add_argument("recipe", type=Path, help="Path to recipe (.json, .txt, .csv)")
    p_run.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    p_run.add_argument("--json-summary", type=Path, default=None, help="Optional JSON summary file")
    _add_common_export_flags(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_batch = sub.add_parser("batch", help="Run parallel multi-core batch export across recipes.")
    p_batch.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    p_batch.add_argument("--input-dir", type=Path, default=None, help="Directory of recipe files")
    p_batch.add_argument("--recipes", type=Path, nargs="+", default=None, help="Explicit recipe paths")
    p_batch.add_argument("--workers", type=int, default=2, help="ProcessPool worker count")
    p_batch.add_argument("--por", type=str, default=None, help="POR baseline recipe name")
    p_batch.add_argument("--no-por-comparison", action="store_true", help="Skip POR comparison CSVs")
    p_batch.add_argument("--allow-partial-failure", action="store_true", help="Exit 0 if >=1 recipe succeeds")
    _add_common_export_flags(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    p_cal = sub.add_parser("calibrate", help="Run AutoTuner v2 DOE calibration and OAT sensitivity.")
    p_cal.add_argument("--manifest", type=Path, default=None, help="JSON manifest of DOE entries")
    p_cal.add_argument("--recipe", type=Path, default=None, help="Single recipe path (with --exp-csv)")
    p_cal.add_argument("--exp-csv", type=Path, default=None, help="Experimental radial CSV path")
    p_cal.add_argument("--target", choices=["etching", "pre", "charging"], required=True)
    p_cal.add_argument(
        "--normalization",
        choices=["global_scale", "mean", "minmax", "none"],
        default=DEFAULT_NORMALIZATION_MODE,
    )
    p_cal.add_argument(
        "--spatial-weighting",
        choices=["area", "uniform"],
        default=DEFAULT_SPATIAL_WEIGHTING_MODE,
    )
    p_cal.add_argument("--edge-exclusion-mm", type=float, default=None)
    p_cal.add_argument("--params", type=str, default=None, help="Comma-separated tuning parameter names")
    p_cal.add_argument(
        "--include-upstream",
        action="store_true",
        help="Include upstream Thin Film parameters alongside core target parameters",
    )
    p_cal.add_argument(
        "--hierarchical",
        action="store_true",
        help="Enable two-stage hierarchical calibration (upstream fluid -> cached downstream)",
    )
    p_cal.add_argument("--upstream-trials", type=int, default=None, help="Stage 1 upstream Optuna trials")
    p_cal.add_argument(
        "--verify-top-k",
        type=int,
        default=3,
        help="Top-K coarse candidates to re-evaluate at target grid resolution (0 disables)",
    )
    p_cal.add_argument(
        "--drift-warning-threshold",
        type=float,
        default=0.15,
        help="Relative coarse-to-fine NRMSE drift threshold for mesh convergence warning",
    )
    p_cal.add_argument(
        "--verify-local-refinement-trials",
        type=int,
        default=0,
        help="Optional high-resolution local refinement trials around best Top-K candidate",
    )
    p_cal.add_argument("--trials", type=int, default=20)
    p_cal.add_argument("--workers", type=int, default=1)
    p_cal.add_argument("--grid", type=int, default=None)
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--pre-seed", type=int, default=None)
    p_cal.add_argument("--sensitivity", action="store_true", help="Run OAT sensitivity screening first")
    p_cal.add_argument("--machine", choices=["eos", "dns"], default=None)
    p_cal.add_argument("--config", type=Path, default=None, help="Optional base SimConfig JSON")
    p_cal.add_argument("--output-config", type=Path, default=None, help="Write calibrated SimConfig JSON")
    p_cal.add_argument("--output-report", type=Path, default=None, help="Write calibration summary JSON")
    p_cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
