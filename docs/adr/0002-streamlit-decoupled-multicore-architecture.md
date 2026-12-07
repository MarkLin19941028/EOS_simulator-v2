# ADR-0002: Decoupled Headless Core, Streamlit UI, and Multi-Core Execution

- **Status**: Accepted
- **Date**: 2026-12-05

## Context

In v1, `app.py` (1,503 lines) is a Tkinter God Object that owns UI state, recipe parsing, simulation execution, report generation, and matplotlib rendering. Key issues include:

1. **Tight GUI coupling**: All generators (`EtchingAmountGenerator`, `PREGenerator`, `ChargingGenerator`, `AccuHeatmapGenerator`, `VideoGenerator`, `MovingPatternGenerator`) require `app_instance` to read UI variables, preventing headless testing, CLI automation, and clean multi-processing.
2. **UI freezing & single-core bottleneck**: Interactive exports run synchronously on the Tkinter main thread; `BatchExportWindow` marshals each recipe back through the main UI thread; Optuna trials and batch jobs execute sequentially on a single core.
3. **Backend pollution**: `accu_heatmap_generator.py` calls `matplotlib.use('Agg')` at module import time, conflicting with interactive GUI canvases.
4. **In-memory video buffering**: Storing full `300x300` float64 matrices per video frame risks high RAM usage on long or slow-motion recipes.

## Decision

1. **Parallel `eos_sim/` v2 package**: Develop v2 cleanly alongside v1 files (leaving v1 runnable as a reference until v2 reaches parity).
2. **Strict headless core**: All simulation, calibration, and reporting logic lives in `eos_sim/{core,physics,calibration,reporting}/` using pure data structures (`dataclass`/`pydantic`) with zero UI framework imports.
3. **Two-level parallelism**:
   - *Intra-simulation*: `@njit(parallel=True)` with `prange` across 2D grid rows/cells.
   - *Inter-simulation*: `concurrent.futures.ProcessPoolExecutor` for multi-recipe batch export and multi-worker Optuna calibration trials.
4. **Streamlit + Plotly UI (`eos_sim/ui/`)**: Replace Tkinter with a modern Streamlit web interface featuring interactive Plotly 2D wafer heatmaps, radial profile comparisons, multi-recipe overlay, a **Time Scrubber** over downsampled/keyframe film snapshots, and streaming MP4 playback.
5. **Streaming video export & OO Matplotlib**: Write MP4 frames directly to `cv2.VideoWriter` during simulation instead of buffering full-precision matrices; always use `Figure` + `FigureCanvasAgg` without calling global `matplotlib.use()`.

## Consequences

### Positive
- Full `pytest` unit, physics-invariant, and regression test coverage becomes straightforward.
- Multi-core speedup for both individual simulations and DOE calibration / batch runs.
- Non-blocking UX with interactive hover inspection, zoom, and multi-recipe comparison in the browser.
- Clean CLI (`eos_sim/cli.py`) enables scripted DOE sweeps without launching a GUI.

### Negative / Trade-offs
- Streamlit's rerun execution model requires explicit background job management (worker processes + progress/result artifacts) so UI interactions do not interrupt or re-trigger simulations.
- Real-time 30 FPS live canvas animation is replaced by fast background execution + interactive time-scrubber and MP4 playback.
