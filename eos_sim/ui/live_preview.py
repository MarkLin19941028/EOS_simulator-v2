"""HTML5 Canvas 60 FPS live recipe simulation & Moving Pattern preview.

Authoritative thin-film physics, trajectory coverage, and async preview management
live in ``eos_sim.physics.preview``; this module is the browser JS adapter.
"""

from __future__ import annotations

import json
from typing import Any

from eos_sim.physics.preview import (
    LivePreviewBundle,
    LivePreviewFilmManager,
    PreviewFilmData,
    PreviewJobState,
    PreviewJobStatus,
    PreviewRadialFrame,
    build_live_preview_bundle,
    build_live_preview_payload,
    compute_live_preview_film,
    compute_live_preview_film_data,
    compute_nozzle_coverage_series,
)

__all__ = [
    "LivePreviewBundle",
    "LivePreviewFilmManager",
    "PreviewFilmData",
    "PreviewJobState",
    "PreviewJobStatus",
    "PreviewRadialFrame",
    "build_live_preview_bundle",
    "build_live_preview_payload",
    "compute_live_preview_film",
    "compute_live_preview_film_data",
    "compute_nozzle_coverage_series",
    "render_live_preview_component",
    "render_live_preview_html",
]

_LIVE_PREVIEW_COMPONENT: Any = None


_PREVIEW_CSS = """
:host {
  display: block;
  width: 100%;
  color: #e6edf3;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; }
.wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
  --canvas-height: 410px;
}
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  background: #14171c;
  border: 1px solid #2a303a;
  border-radius: 8px;
}
.btn {
  background: #232832;
  color: #e6edf3;
  border: 1px solid #3a4250;
  border-radius: 6px;
  padding: 5px 11px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  user-select: none;
}
.btn:hover { background: #2f3644; border-color: #4ce8ff; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn:disabled:hover { background: #232832; border-color: #3a4250; }
.btn-primary {
  background: #175d73;
  border-color: #4ce8ff;
  color: #ffffff;
}
.btn-primary:hover { background: #1e7894; }
#btnPlay {
  width: 66px;
  text-align: center;
  white-space: nowrap;
}
#btnToggleFilm {
  width: 92px;
  text-align: center;
  white-space: nowrap;
}
.speed-lbl {
  min-width: 50px;
  text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
  color: #4ce8ff;
  font-weight: 600;
}
.scrubber-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: 1 1 220px;
  min-width: 180px;
}
input[type="range"] {
  flex: 1;
  accent-color: #4ce8ff;
  cursor: pointer;
}
.time-readout {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  color: #c5ced8;
  min-width: 108px;
  text-align: right;
}
.canvases {
  display: flex;
  gap: 14px;
  width: 100%;
  align-items: stretch;
}
.film-analysis-card {
  width: 100%;
}
.film-analysis-panels {
  display: flex;
  gap: 14px;
  width: 100%;
  align-items: stretch;
}
.film-analysis-col {
  flex: 1 1 0;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.film-analysis-col .panel {
  flex: 1 1 auto;
}
.footer-check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #c5ced8;
  cursor: pointer;
  user-select: none;
}
.footer-check input[type="checkbox"] {
  accent-color: #4ce8ff;
  cursor: pointer;
  margin: 0;
}
.section-card {
  flex: 1 1 0;
  min-width: 0;
  background: #0b0e14;
  border: 1.5px solid #4a5568;
  border-radius: 10px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.panel {
  width: 100%;
  background: #050608;
  border: 1px solid #2a303a;
  border-radius: 8px;
  overflow: hidden;
  position: relative;
}
.panel-title {
  position: absolute;
  top: 7px;
  right: 10px;
  font-size: 11px;
  font-weight: 600;
  color: #9aa6b4;
  background: rgba(5, 6, 8, 0.72);
  padding: 2px 6px;
  border-radius: 4px;
  pointer-events: none;
}
.card-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.card-footer-inline {
  justify-content: flex-start;
  gap: 12px;
}
#lblRadialCurrentTime, #lblCumulativeCurrentTime {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.cum-panel-wrap {
  margin-top: 2px;
}
.cum-canvas {
  display: block;
  width: 100%;
  height: 290px;
}
canvas {
  display: block;
  width: 100%;
  height: var(--canvas-height, 410px);
}
"""

_PREVIEW_HTML = """
<div class="wrap" id="live-preview-root">
  <div class="toolbar">
    <button id="btnPlay" class="btn btn-primary" type="button">Play</button>
    <button id="btnReset" class="btn" type="button">Reset</button>
    <button id="btnToggleFilm" class="btn btn-primary" type="button">Hide Film</button>
    <button id="btnSlower" class="btn" type="button">&lt;&lt;</button>
    <span id="speedLbl" class="speed-lbl">1x</span>
    <button id="btnFaster" class="btn" type="button">&gt;&gt;</button>
    <div class="scrubber-wrap">
      <input id="scrubber" type="range" min="0" max="0" value="0" step="1" />
      <span id="timeReadout" class="time-readout">0.00s / 0.00s</span>
    </div>
  </div>
  <div class="canvases">
    <div class="section-card">
      <div class="panel">
        <div class="panel-title">Recipe Simulation</div>
        <canvas id="chamberCanvas"></canvas>
      </div>
      <div class="card-footer">
        <button id="btnGenVideo" class="btn" type="button">Generate Process Video (.mp4)</button>
      </div>
    </div>
    <div class="section-card">
      <div class="panel">
        <div class="panel-title">Moving Pattern</div>
        <canvas id="patternCanvas"></canvas>
      </div>
      <div class="card-footer">
        <button id="btnGenPatternPng" class="btn" type="button">Generate moving pattern (.png)</button>
      </div>
    </div>
  </div>
  <div class="section-card film-analysis-card">
    <div class="film-analysis-panels">
      <div class="film-analysis-col">
        <div class="panel">
          <div class="panel-title">Liquid Film</div>
          <canvas id="film2dCanvas"></canvas>
        </div>
        <div class="card-footer">
          <button id="btnGenLiquidVideo" class="btn" type="button">Generate Liquid Video (.mp4)</button>
        </div>
      </div>
      <div class="film-analysis-col">
        <div class="panel">
          <div class="panel-title">Radial Liquid Distribution</div>
          <canvas id="radial1dCanvas"></canvas>
        </div>
        <div class="card-footer card-footer-inline">
          <button id="btnExportRadialCsv" class="btn" type="button">Export CSV (.csv)</button>
          <label class="footer-check" title="Unchecked: export full-process average radial distribution. Checked: export radial distribution at the current timestamp.">
            <input id="chkRadialCurrentTime" type="checkbox" />
            <span id="lblRadialCurrentTime">t = 0.00s</span>
          </label>
        </div>
      </div>
    </div>
    <div class="film-analysis-col cum-panel-wrap">
      <div class="panel">
        <div class="panel-title">Cumulative Liquid Evolution</div>
        <canvas id="cumulative1dCanvas" class="cum-canvas"></canvas>
      </div>
      <div class="card-footer card-footer-inline">
        <button id="btnExportCumulativeCsv" class="btn" type="button">Export CSV (.csv)</button>
        <label class="footer-check" title="Unchecked: export full-process evolution curve. Checked: export curve truncated up to the current timestamp.">
          <input id="chkCumulativeCurrentTime" type="checkbox" />
          <span id="lblCumulativeCurrentTime">t = 0.00s</span>
        </label>
      </div>
    </div>
  </div>
</div>
"""

_PREVIEW_CORE_JS = """
function initLivePreview(rootEl, DATA, opts) {
  opts = opts || {};
  const F = (DATA && DATA.frames) || {};
  const times = F.t || [0];
  const N = times.length;
  const totalDur = Math.max(0, Number((DATA && DATA.total_duration_s) || 0));
  const wafer = (DATA && DATA.wafer) || { radius_mm: 150, notch_depth_mm: 15, notch_half_width_mm: 7.5 };
  const arms = (DATA && DATA.arms) || [];
  const heightPx = Math.max(240, Number(opts.canvasHeightPx || 410));
  rootEl.style.setProperty("--canvas-height", `${heightPx}px`);

  const SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0];
  let speedIdx = 2;
  if (typeof opts.initialSpeed === "number" && Number.isFinite(opts.initialSpeed)) {
    let bestIdx = 2;
    let bestDiff = Infinity;
    for (let i = 0; i < SPEEDS.length; i++) {
      const d = Math.abs(SPEEDS[i] - opts.initialSpeed);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = i;
      }
    }
    speedIdx = bestIdx;
  }

  let playing = false;
  let disposed = false;
  let showFilm = (opts.initialShowFilm !== undefined) ? Boolean(opts.initialShowFilm) : true;
  let curTime = 0;
  let curIdx = 0;
  let lastRafTs = null;
  let rafId = null;

  const btnPlay = rootEl.querySelector("#btnPlay");
  const btnReset = rootEl.querySelector("#btnReset");
  const btnToggleFilm = rootEl.querySelector("#btnToggleFilm");
  const btnSlower = rootEl.querySelector("#btnSlower");
  const btnFaster = rootEl.querySelector("#btnFaster");
  const btnGenVideo = rootEl.querySelector("#btnGenVideo");
  const btnGenLiquidVideo = rootEl.querySelector("#btnGenLiquidVideo");
  const btnGenPatternPng = rootEl.querySelector("#btnGenPatternPng");
  const btnExportRadialCsv = rootEl.querySelector("#btnExportRadialCsv");
  const chkRadialCurrentTime = rootEl.querySelector("#chkRadialCurrentTime");
  const lblRadialCurrentTime = rootEl.querySelector("#lblRadialCurrentTime");
  if (chkRadialCurrentTime) {
    chkRadialCurrentTime.checked = Boolean(opts.initialRadialCurrentTime);
  }
  const btnExportCumulativeCsv = rootEl.querySelector("#btnExportCumulativeCsv");
  const chkCumulativeCurrentTime = rootEl.querySelector("#chkCumulativeCurrentTime");
  const lblCumulativeCurrentTime = rootEl.querySelector("#lblCumulativeCurrentTime");
  if (chkCumulativeCurrentTime) {
    chkCumulativeCurrentTime.checked = Boolean(opts.initialCumulativeCurrentTime);
  }
  const speedLbl = rootEl.querySelector("#speedLbl");
  const scrubber = rootEl.querySelector("#scrubber");
  const timeReadout = rootEl.querySelector("#timeReadout");
  const chamberCanvas = rootEl.querySelector("#chamberCanvas");
  const patternCanvas = rootEl.querySelector("#patternCanvas");
  const film2dCanvas = rootEl.querySelector("#film2dCanvas");
  const radial1dCanvas = rootEl.querySelector("#radial1dCanvas");
  const cumulative1dCanvas = rootEl.querySelector("#cumulative1dCanvas");
  const canvasesWrap = rootEl.querySelector(".canvases");
  const ctxC = chamberCanvas.getContext("2d");
  const ctxP = patternCanvas.getContext("2d");
  const ctxF = film2dCanvas ? film2dCanvas.getContext("2d") : null;
  const ctxR = radial1dCanvas ? radial1dCanvas.getContext("2d") : null;
  const ctxCum = cumulative1dCanvas ? cumulative1dCanvas.getContext("2d") : null;

  scrubber.max = String(Math.max(0, N - 1));
  scrubber.value = "0";
  btnPlay.textContent = "Play";
  btnToggleFilm.textContent = showFilm ? "Hide Film" : "Show Film";
  btnToggleFilm.classList.toggle("btn-primary", showFilm);
  speedLbl.textContent = `${SPEEDS[speedIdx]}x`;

  // Precomputed continuum thin-film uint8 keyframes from backend ContinuumFilmSolver
  const FILM = (DATA && DATA.film) || null;
  const filmGn = FILM ? Math.max(1, Number(FILM.gn || 80)) : 1;
  const filmTimes = (FILM && Array.isArray(FILM.times)) ? FILM.times : [];
  const filmAngs = (FILM && Array.isArray(FILM.angs)) ? FILM.angs : [];
  const filmVmaxUm = FILM ? Math.max(1.0, Number(FILM.vmax_um || 10.0)) : 10.0;
  const waferHCritUm = (DATA && DATA.wafer && DATA.wafer.h_crit_um !== undefined && DATA.wafer.h_crit_um !== null) ? Number(DATA.wafer.h_crit_um) : 3.0;
  const filmHCritUm = (FILM && FILM.h_crit_um !== undefined && FILM.h_crit_um !== null) ? Number(FILM.h_crit_um) : waferHCritUm;
  const finalCov = (F.cov && F.cov.length > 0) ? Number(F.cov[F.cov.length - 1] || 0) : 0.0;
  const filmWetArr = (FILM && Array.isArray(FILM.wet_coverage_pct)) ? FILM.wet_coverage_pct : [];
  const filmMinArr = (FILM && Array.isArray(FILM.min_thickness_um)) ? FILM.min_thickness_um : [];
  const filmMaxArr = (FILM && Array.isArray(FILM.max_thickness_um)) ? FILM.max_thickness_um : [];
  const filmMeanArr = (FILM && Array.isArray(FILM.mean_thickness_um)) ? FILM.mean_thickness_um : [];
  const filmStdArr = (FILM && Array.isArray(FILM.std_thickness_um)) ? FILM.std_thickness_um : [];
  const filmEdgeExclMm = (FILM && FILM.edge_exclusion_mm !== undefined && FILM.edge_exclusion_mm !== null) ? Number(FILM.edge_exclusion_mm) : 0.0;
  const radialRMm = (FILM && Array.isArray(FILM.radial_r_mm)) ? FILM.radial_r_mm : [];
  const radialBins = radialRMm.length;
  const radialYMaxUm = FILM ? Math.max(1.0, Number(FILM.radial_y_max_um || 10.0)) : 10.0;
  const filmFrameSize = filmGn * filmGn;
  let filmBytes = null;
  if (FILM && FILM.frames_b64) {
    const bin = atob(FILM.frames_b64);
    filmBytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      filmBytes[i] = bin.charCodeAt(i);
    }
  }
  function decodeFloat32B64(b64) {
    if (!b64) return null;
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new Float32Array(bytes.buffer);
  }
  const radialMeanArr = (FILM && FILM.radial_mean_b64) ? decodeFloat32B64(FILM.radial_mean_b64) : null;
  const radialStdArr = (FILM && FILM.radial_std_b64) ? decodeFloat32B64(FILM.radial_std_b64) : null;
  if (btnExportRadialCsv) {
    btnExportRadialCsv.disabled = !(FILM && radialBins > 0 && radialMeanArr);
  }
  if (chkRadialCurrentTime) {
    chkRadialCurrentTime.disabled = !(FILM && radialBins > 0 && radialMeanArr);
  }
  if (btnExportCumulativeCsv) {
    btnExportCumulativeCsv.disabled = !(FILM && filmTimes.length > 0 && filmMeanArr.length > 0);
  }
  if (chkCumulativeCurrentTime) {
    chkCumulativeCurrentTime.disabled = !(FILM && filmTimes.length > 0 && filmMeanArr.length > 0);
  }
  const filmCanvas = document.createElement("canvas");
  filmCanvas.width = filmGn;
  filmCanvas.height = filmGn;
  const filmCtx = filmCanvas.getContext("2d");
  const filmImg = filmCtx.createImageData(filmGn, filmGn);

  const VIRIDIS_STOPS = [
    [68, 1, 84],
    [72, 40, 120],
    [62, 74, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [109, 205, 89],
    [180, 222, 44],
    [253, 231, 37]
  ];
  const VIRIDIS_LUT = new Uint8Array(256 * 3);
  for (let k = 0; k < 256; k++) {
    const pos = (k / 255) * (VIRIDIS_STOPS.length - 1);
    const lo = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(pos));
    const f = pos - lo;
    const c0 = VIRIDIS_STOPS[lo];
    const c1 = VIRIDIS_STOPS[lo + 1];
    VIRIDIS_LUT[k * 3] = Math.round(c0[0] + (c1[0] - c0[0]) * f);
    VIRIDIS_LUT[k * 3 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * f);
    VIRIDIS_LUT[k * 3 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * f);
  }

  // Precompute angularly sub-stepped wafer-frame trajectories (main & side) so high-RPM arcs stay smooth
  const rWaferMm = Number(wafer.radius_mm || 150);
  const fMainSpray = Array.isArray(F.main_spray) ? F.main_spray : (F.spray || []);
  const fSideSpray = Array.isArray(F.side_spray) ? F.side_spray : [];
  const fSideFlow = Array.isArray(F.side_flow) ? F.side_flow : [];
  const fBx = Array.isArray(F.bx) ? F.bx : [];
  const fBy = Array.isArray(F.by) ? F.by : [];
  const fScx = Array.isArray(F.scx) ? F.scx : [];
  const fScy = Array.isArray(F.scy) ? F.scy : [];
  const fSwx = Array.isArray(F.swx) ? F.swx : [];
  const fSwy = Array.isArray(F.swy) ? F.swy : [];

  const WAFER_RADIUS_TOL_MM = 1e-9;

  function isOnWafer(x, y) {
    return x !== null && x !== undefined && y !== null && y !== undefined && Math.hypot(Number(x), Number(y)) <= rWaferMm + WAFER_RADIUS_TOL_MM;
  }

  function buildChannelTrajectory(sprayArr, cxArr, cyArr) {
    const pxOut = [];
    const pyOut = [];
    const brkOut = [];
    const endOut = new Array(N).fill(0);
    let prevValid = false;
    for (let i = 0; i < N; i++) {
      const spr = Number(sprayArr[i] || 0) === 1;
      const cx = (i < cxArr.length) ? cxArr[i] : null;
      const cy = (i < cyArr.length) ? cyArr[i] : null;
      if (spr && isOnWafer(cx, cy)) {
        const cont = prevValid && i > 0 && Number(F.proc[i] || 0) === Number(F.proc[i - 1] || 0);
        if (cont) {
          const a0 = Number(F.ang[i - 1] || 0);
          const a1 = Number(F.ang[i] || 0);
          const cx0 = Number(cxArr[i - 1]);
          const cy0 = Number(cyArr[i - 1]);
          const cx1 = Number(cx);
          const cy1 = Number(cy);
          const dAng = Math.abs(a1 - a0);
          const subSteps = Math.max(1, Math.min(256, Math.ceil(dAng / 0.08)));
          for (let k = 1; k <= subSteps; k++) {
            const u = k / subSteps;
            const cxi = cx0 + (cx1 - cx0) * u;
            const cyi = cy0 + (cy1 - cy0) * u;
            const ai = a0 + (a1 - a0) * u;
            const cosA = Math.cos(ai);
            const sinA = Math.sin(ai);
            const wx = cxi * cosA + cyi * sinA;
            const wy = -cxi * sinA + cyi * cosA;
            if (Math.hypot(wx, wy) > rWaferMm + WAFER_RADIUS_TOL_MM) {
              prevValid = false;
              continue;
            }
            pxOut.push(wx);
            pyOut.push(wy);
            brkOut.push(prevValid ? 0 : 1);
            prevValid = true;
          }
        } else {
          const a0 = Number(F.ang[i] || 0);
          const cx0 = Number(cx);
          const cy0 = Number(cy);
          const cosA = Math.cos(a0);
          const sinA = Math.sin(a0);
          pxOut.push(cx0 * cosA + cy0 * sinA);
          pyOut.push(-cx0 * sinA + cy0 * cosA);
          brkOut.push(1);
          prevValid = true;
        }
      } else {
        prevValid = false;
      }
      endOut[i] = pxOut.length;
    }
    return { patX: pxOut, patY: pyOut, patBreak: brkOut, framePatEnd: endOut };
  }

  const mainTraj = buildChannelTrajectory(fMainSpray, F.cx || [], F.cy || []);
  const patX = mainTraj.patX;
  const patY = mainTraj.patY;
  const patBreak = mainTraj.patBreak;
  const framePatEnd = mainTraj.framePatEnd;

  const sideTraj = buildChannelTrajectory(fSideSpray, fScx, fScy);
  const patSX = sideTraj.patX;
  const patSY = sideTraj.patY;
  const patSBreak = sideTraj.patBreak;
  const framePatSEnd = sideTraj.framePatEnd;

  function syncCanvasSize(canvas) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width * dpr));
    const h = Math.max(100, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  function makeViewport(w, h, xmin, xmax, ymin, ymax, padPx) {
    const uw = Math.max(1, w - 2 * padPx);
    const uh = Math.max(1, h - 2 * padPx);
    const scale = Math.min(uw / (xmax - xmin), uh / (ymax - ymin));
    const cxWorld = 0.5 * (xmin + xmax);
    const cyWorld = 0.5 * (ymin + ymax);
    const cxPx = 0.5 * w;
    const cyPx = 0.5 * h;
    return {
      scale,
      toX(x) { return cxPx + (x - cxWorld) * scale; },
      toY(y) { return cyPx - (y - cyWorld) * scale; }
    };
  }

  function timeToIndex(t) {
    if (N <= 1) return 0;
    if (t <= times[0]) return 0;
    if (t >= times[N - 1]) return N - 1;
    let lo = 0, hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (times[mid] <= t) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function sampleAtTime(t) {
    if (N <= 0) {
      return {
        t: 0, proc: 1, state: "", step: "", pt: 0, pd: 0,
        rpm: 0, ang: 0, arm: 0, spray: 0, main_spray: 0, side_spray: 0,
        flow: 0, side_flow: 0, evap: 0, visc: 1.0, dens: 998.0,
        cx: null, cy: null, wx: null, wy: null,
        bx: null, by: null, scx: null, scy: null, swx: null, swy: null,
        cov: 0.0
      };
    }
    const tClamped = Math.max(times[0], Math.min(times[N - 1], t));
    const i0 = timeToIndex(tClamped);
    const i1 = Math.min(N - 1, i0 + 1);
    const dtFrame = times[i1] - times[i0];
    const u = (i1 > i0 && dtFrame > 1e-9) ? Math.max(0, Math.min(1, (tClamped - times[i0]) / dtFrame)) : 0;
    const sameProc = (F.proc[i0] === F.proc[i1]);

    const ang0 = Number(F.ang[i0] || 0);
    const ang1 = Number(F.ang[i1] || 0);
    const ang = sameProc ? (ang0 + (ang1 - ang0) * u) : ang0;

    const rpm0 = Number(F.rpm[i0] || 0);
    const rpm1 = Number(F.rpm[i1] || 0);
    const rpm = sameProc ? (rpm0 + (rpm1 - rpm0) * u) : rpm0;

    const flow0 = Number((F.flow && F.flow[i0]) || 0);
    const flow1 = Number((F.flow && F.flow[i1]) || 0);
    const flow = sameProc ? (flow0 + (flow1 - flow0) * u) : flow0;

    const sideFlow0 = Number((fSideFlow && fSideFlow[i0]) || 0);
    const sideFlow1 = Number((fSideFlow && fSideFlow[i1]) || 0);
    const side_flow = sameProc ? (sideFlow0 + (sideFlow1 - sideFlow0) * u) : sideFlow0;

    const evap0 = Number((F.evap && F.evap[i0]) || 0);
    const evap1 = Number((F.evap && F.evap[i1]) || 0);
    const evap = sameProc ? (evap0 + (evap1 - evap0) * u) : evap0;

    const visc0 = Number((F.visc && F.visc[i0]) || 1.0);
    const visc1 = Number((F.visc && F.visc[i1]) || 1.0);
    const visc = sameProc ? (visc0 + (visc1 - visc0) * u) : visc0;

    const dens0 = Number((F.dens && F.dens[i0]) || 998.0);
    const dens1 = Number((F.dens && F.dens[i1]) || 998.0);
    const dens = sameProc ? (dens0 + (dens1 - dens0) * u) : dens0;

    const pt0 = Number(F.pt[i0] || 0);
    const pt1 = Number(F.pt[i1] || 0);
    const pt = (sameProc && F.state[i0] === F.state[i1]) ? (pt0 + (pt1 - pt0) * u) : pt0;

    const cov0 = Number((F.cov && F.cov[i0]) || 0);
    const cov1 = Number((F.cov && F.cov[i1]) || 0);
    const cov = cov0 + (cov1 - cov0) * u;

    let cx = F.cx[i0] !== null ? Number(F.cx[i0]) : null;
    let cy = F.cy[i0] !== null ? Number(F.cy[i0]) : null;
    if (
      sameProc &&
      F.arm[i0] === F.arm[i1] &&
      F.cx[i0] !== null && F.cy[i0] !== null &&
      F.cx[i1] !== null && F.cy[i1] !== null
    ) {
      cx = Number(F.cx[i0]) + (Number(F.cx[i1]) - Number(F.cx[i0])) * u;
      cy = Number(F.cy[i0]) + (Number(F.cy[i1]) - Number(F.cy[i0])) * u;
    }

    let wx = null;
    let wy = null;
    if (cx !== null && cy !== null) {
      const cA = Math.cos(ang);
      const sA = Math.sin(ang);
      wx = cx * cA + cy * sA;
      wy = -cx * sA + cy * cA;
    }

    function interpPair(arrX, arrY) {
      const x0 = (i0 < arrX.length && arrX[i0] !== null && arrX[i0] !== undefined) ? Number(arrX[i0]) : null;
      const y0 = (i0 < arrY.length && arrY[i0] !== null && arrY[i0] !== undefined) ? Number(arrY[i0]) : null;
      const x1 = (i1 < arrX.length && arrX[i1] !== null && arrX[i1] !== undefined) ? Number(arrX[i1]) : null;
      const y1 = (i1 < arrY.length && arrY[i1] !== null && arrY[i1] !== undefined) ? Number(arrY[i1]) : null;
      if (sameProc && F.arm[i0] === F.arm[i1] && x0 !== null && y0 !== null && x1 !== null && y1 !== null) {
        return [x0 + (x1 - x0) * u, y0 + (y1 - y0) * u];
      }
      return [x0, y0];
    }

    const [bx, by] = interpPair(fBx, fBy);
    const [scx, scy] = interpPair(fScx, fScy);
    let swx = null;
    let swy = null;
    if (scx !== null && scy !== null) {
      const cA = Math.cos(ang);
      const sA = Math.sin(ang);
      swx = scx * cA + scy * sA;
      swy = -scx * sA + scy * cA;
    }

    return {
      t: tClamped,
      proc: Number(F.proc[i0] || 1),
      state: String(F.state[i0] || ""),
      step: String(F.step[i0] || ""),
      pt,
      pd: Number(F.pd[i0] || 0),
      rpm,
      ang,
      arm: Number(F.arm[i0] || 0),
      spray: Number(F.spray[i0] || 0),
      main_spray: Number((i0 < fMainSpray.length ? fMainSpray[i0] : F.spray[i0]) || 0),
      side_spray: Number((i0 < fSideSpray.length ? fSideSpray[i0] : 0) || 0),
      flow,
      side_flow,
      evap,
      visc,
      dens,
      cx,
      cy,
      wx,
      wy,
      bx,
      by,
      scx,
      scy,
      swx,
      swy,
      cov
    };
  }

  let lastRenderedFilmIdx = -1;

  function filmTimeIndex(t) {
    const m = filmTimes.length;
    if (m === 0) return -1;
    if (m === 1 || t <= filmTimes[0]) return 0;
    if (t >= filmTimes[m - 1]) return m - 1;
    let lo = 0, hi = m - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (filmTimes[mid] <= t) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function renderFilmAtTime(t) {
    if (!filmBytes || filmTimes.length === 0) return -1;
    const k = filmTimeIndex(t);
    if (k < 0) return -1;
    if (k === lastRenderedFilmIdx) return k;
    const off = k * filmFrameSize;
    if (off + filmFrameSize > filmBytes.length) {
      return -1;
    }
    const pxData = filmImg.data;
    for (let cell = 0; cell < filmFrameSize; cell++) {
      const v = filmBytes[off + cell];
      const pxOff = cell * 4;
      if (v === 0) {
        pxData[pxOff + 3] = 0;
      } else {
        const lutIdx = Math.min(255, Math.max(0, Math.round(((v - 1.0) / 254.0) * 255))) * 3;
        pxData[pxOff] = VIRIDIS_LUT[lutIdx];
        pxData[pxOff + 1] = VIRIDIS_LUT[lutIdx + 1];
        pxData[pxOff + 2] = VIRIDIS_LUT[lutIdx + 2];
        pxData[pxOff + 3] = 232;
      }
    }
    filmCtx.putImageData(filmImg, 0, 0);
    lastRenderedFilmIdx = k;
    return k;
  }

  function drawNotch(ctx, vp, radiusMm, depthMm, halfW, angleRad) {
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    const pts = [
      [radiusMm, 0],
      [radiusMm - depthMm, halfW],
      [radiusMm - depthMm, -halfW]
    ];
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const xw = pts[i][0] * c - pts[i][1] * s;
      const yw = pts[i][0] * s + pts[i][1] * c;
      const px = vp.toX(xw);
      const py = vp.toY(yw);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = "#4ce8ff";
    ctx.lineWidth = Math.max(1.3, vp.scale * 1.4);
    ctx.stroke();
  }

  function drawChamberFrame(idx, tOverride) {
    const { w, h, dpr } = syncCanvasSize(chamberCanvas);
    ctxC.clearRect(0, 0, w, h);
    ctxC.fillStyle = "#050608";
    ctxC.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const vp = makeViewport(w, h, -350, 350, -280, 240, 14 * dpr);
    const rMm = Number(wafer.radius_mm || 150);
    const ang = s.ang;

    // Subtle coordinate grid / ticks
    ctxC.strokeStyle = "rgba(120, 135, 155, 0.16)";
    ctxC.lineWidth = 1;
    ctxC.fillStyle = "rgba(160, 175, 195, 0.45)";
    ctxC.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (let gx = -300; gx <= 300; gx += 100) {
      const px = vp.toX(gx);
      ctxC.beginPath();
      ctxC.moveTo(px, vp.toY(-270));
      ctxC.lineTo(px, vp.toY(230));
      ctxC.stroke();
      ctxC.fillText(String(gx), px - 10 * dpr, vp.toY(-275) + 9 * dpr);
    }
    for (let gy = -200; gy <= 200; gy += 100) {
      const py = vp.toY(gy);
      ctxC.beginPath();
      ctxC.moveTo(vp.toX(-340), py);
      ctxC.lineTo(vp.toX(340), py);
      ctxC.stroke();
      ctxC.fillText(String(gy), vp.toX(-345), py + 3 * dpr);
    }

    // Wafer disc
    const ox = vp.toX(0);
    const oy = vp.toY(0);
    const rPx = rMm * vp.scale;
    ctxC.beginPath();
    ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxC.fillStyle = "#23252a";
    ctxC.fill();

    // Real-time 2D liquid film thickness overlay when showFilm is enabled
    if (showFilm) {
      const filmIdx = renderFilmAtTime(s.t);
      if (filmIdx >= 0) {
        const filmAng = (filmIdx < filmAngs.length) ? Number(filmAngs[filmIdx]) : ang;
        ctxC.save();
        ctxC.beginPath();
        ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
        ctxC.clip();
        ctxC.translate(ox, oy);
        ctxC.rotate(-filmAng);
        ctxC.imageSmoothingEnabled = true;
        ctxC.drawImage(filmCanvas, -rPx, -rPx, 2 * rPx, 2 * rPx);
        ctxC.restore();
      }
    }

    ctxC.beginPath();
    ctxC.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxC.strokeStyle = "#4ce8ff";
    ctxC.lineWidth = 2.0 * dpr;
    ctxC.stroke();

    // Wafer center dot
    ctxC.beginPath();
    ctxC.arc(ox, oy, 3.2 * dpr, 0, 2 * Math.PI);
    ctxC.fillStyle = "#4ce8ff";
    ctxC.fill();

    // Rotating Notch triangle
    drawNotch(
      ctxC,
      vp,
      rMm,
      Number(wafer.notch_depth_mm || 15),
      Number(wafer.notch_half_width_mm || 7.5),
      ang
    );

    // All Dispense Arms (single and Y-branch dual-nozzle)
    const activeArm = s.arm;
    const isMainSpraying = (s.main_spray === 1);
    const isSideSpraying = (s.side_spray === 1);
    const cxVal = s.cx;
    const cyVal = s.cy;

    for (let i = 0; i < arms.length; i++) {
      const a = arms[i];
      const isAct = (a.arm_id === activeArm) && (cxVal !== null) && (cyVal !== null);
      const tipX = isAct ? Number(cxVal) : Number(a.home_mm[0]);
      const tipY = isAct ? Number(cyVal) : Number(a.home_mm[1]);

      ctxC.beginPath();
      ctxC.moveTo(vp.toX(a.pivot_mm[0]), vp.toY(a.pivot_mm[1]));
      ctxC.lineTo(vp.toX(tipX), vp.toY(tipY));
      ctxC.strokeStyle = isAct ? "#9499a3" : "#6c717a";
      ctxC.lineWidth = 4.6 * dpr;
      ctxC.lineCap = "round";
      ctxC.stroke();

      if (a.side_nozzle) {
        const branchPt = (isAct && s.bx !== null && s.by !== null)
          ? [Number(s.bx), Number(s.by)]
          : a.side_nozzle.home_branch_mm;
        const sidePt = (isAct && s.scx !== null && s.scy !== null)
          ? [Number(s.scx), Number(s.scy)]
          : a.side_nozzle.home_side_mm;

        ctxC.beginPath();
        ctxC.moveTo(vp.toX(branchPt[0]), vp.toY(branchPt[1]));
        ctxC.lineTo(vp.toX(sidePt[0]), vp.toY(sidePt[1]));
        ctxC.strokeStyle = isAct ? "#9499a3" : "#6c717a";
        ctxC.lineWidth = 3.8 * dpr;
        ctxC.lineCap = "round";
        ctxC.stroke();

        ctxC.beginPath();
        ctxC.arc(vp.toX(sidePt[0]), vp.toY(sidePt[1]), (isAct ? 6.5 : 5.2) * dpr, 0, 2 * Math.PI);
        if (isAct && isSideSpraying) {
          ctxC.fillStyle = "#f43f5e";
        } else if (isAct) {
          ctxC.fillStyle = "#ffaa00";
        } else {
          ctxC.fillStyle = "#80848c";
        }
        ctxC.fill();
      }

      ctxC.beginPath();
      ctxC.arc(vp.toX(tipX), vp.toY(tipY), (isAct ? 7.5 : 6.0) * dpr, 0, 2 * Math.PI);
      if (isAct && isMainSpraying) {
        ctxC.fillStyle = "#ffe600";
      } else if (isAct) {
        ctxC.fillStyle = "#ffaa00";
      } else {
        ctxC.fillStyle = "#80848c";
      }
      ctxC.fill();
    }

    // 6-line v1-style monospace HUD
    const lines = [
      `Time: ${s.t.toFixed(2)}s`,
      `Process: ${s.proc}`,
      `State: ${s.state}`,
      `Step: ${s.step || "-"}`,
      `Process Time: ${s.pt.toFixed(2)}s / ${s.pd.toFixed(2)}s`,
      `RPM: ${Math.round(s.rpm)}`
    ];
    const fontSize = Math.round(12 * dpr);
    ctxC.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxC.fillStyle = "#eef4fa";
    for (let li = 0; li < lines.length; li++) {
      ctxC.fillText(lines[li], 12 * dpr, (20 + li * 16) * dpr);
    }
    if (showFilm && !filmBytes) {
      ctxC.fillStyle = "#ffcb6b";
      ctxC.fillText("Film: Computing / Click Refresh", 12 * dpr, (20 + lines.length * 16) * dpr);
    }
  }

  function drawTrajectory(ctx, vp, maxFrameIdx, ch) {
    const endPt = ch.framePatEnd[maxFrameIdx] || 0;
    if (endPt <= 0) return;
    ctx.strokeStyle = ch.color;
    ctx.lineWidth = ch.lineWidth;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    ctx.beginPath();
    for (let p = 0; p < endPt; p++) {
      const px = vp.toX(ch.patX[p]);
      const py = vp.toY(ch.patY[p]);
      if (ch.patBreak[p] === 1 || p === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }

  function drawPatternFrame(idx, tOverride) {
    const { w, h, dpr } = syncCanvasSize(patternCanvas);
    ctxP.clearRect(0, 0, w, h);
    ctxP.fillStyle = "#050608";
    ctxP.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const vp = makeViewport(w, h, -175, 175, -175, 175, 14 * dpr);
    const rMm = Number(wafer.radius_mm || 150);
    const ox = vp.toX(0);
    const oy = vp.toY(0);

    // Wafer disc
    ctxP.beginPath();
    ctxP.arc(ox, oy, rMm * vp.scale, 0, 2 * Math.PI);
    ctxP.fillStyle = "#23252a";
    ctxP.fill();
    ctxP.strokeStyle = "#4ce8ff";
    ctxP.lineWidth = 2.0 * dpr;
    ctxP.stroke();

    // Faint concentric rings at 50 mm and 100 mm
    const rings = [50, 100];
    ctxP.setLineDash([4 * dpr, 4 * dpr]);
    ctxP.strokeStyle = "rgba(150, 170, 190, 0.25)";
    ctxP.lineWidth = 1.0 * dpr;
    for (let ri = 0; ri < rings.length; ri++) {
      if (rings[ri] < rMm) {
        ctxP.beginPath();
        ctxP.arc(ox, oy, rings[ri] * vp.scale, 0, 2 * Math.PI);
        ctxP.stroke();
      }
    }
    ctxP.setLineDash([]);

    // Center dot & fixed notch at wafer angle 0
    ctxP.beginPath();
    ctxP.arc(ox, oy, 3.2 * dpr, 0, 2 * Math.PI);
    ctxP.fillStyle = "#4ce8ff";
    ctxP.fill();
    drawNotch(
      ctxP,
      vp,
      rMm,
      Number(wafer.notch_depth_mm || 15),
      Number(wafer.notch_half_width_mm || 7.5),
      0.0
    );

    // Live trajectories accumulated up to idx (main & side)
    if (N > 0) {
      drawTrajectory(ctxP, vp, idx, { ...mainTraj, color: "#4ce8ff", lineWidth: 1.9 * dpr });
      drawTrajectory(ctxP, vp, idx, { ...sideTraj, color: "#f43f5e", lineWidth: 1.8 * dpr });
      function drawLiveTail(tail) {
        if (
          tail.isSpr &&
          isOnWafer(tail.sCx, tail.sCy) &&
          Number(tail.sprayArr[idx] || 0) === 1 &&
          idx < tail.cxArr.length &&
          idx < tail.cyArr.length &&
          isOnWafer(tail.cxArr[idx], tail.cyArr[idx]) &&
          s.t > Number(times[idx] || 0) + 1e-6
        ) {
          const a0 = Number(F.ang[idx] || 0);
          const a1 = s.ang;
          const cx0 = Number(tail.cxArr[idx]);
          const cy0 = Number(tail.cyArr[idx]);
          const cx1 = Number(tail.sCx);
          const cy1 = Number(tail.sCy);
          const dAng = Math.abs(a1 - a0);
          const tailSubs = Math.max(1, Math.min(64, Math.ceil(dAng / 0.08)));
          ctxP.strokeStyle = tail.color;
          ctxP.lineWidth = tail.lineWidth;
          ctxP.lineJoin = "round";
          ctxP.lineCap = "round";
          ctxP.beginPath();
          const cos0 = Math.cos(a0);
          const sin0 = Math.sin(a0);
          ctxP.moveTo(vp.toX(cx0 * cos0 + cy0 * sin0), vp.toY(-cx0 * sin0 + cy0 * cos0));
          for (let k = 1; k <= tailSubs; k++) {
            const u = k / tailSubs;
            const cxi = cx0 + (cx1 - cx0) * u;
            const cyi = cy0 + (cy1 - cy0) * u;
            const ai = a0 + (a1 - a0) * u;
            const cA = Math.cos(ai);
            const sA = Math.sin(ai);
            ctxP.lineTo(vp.toX(cxi * cA + cyi * sA), vp.toY(-cxi * sA + cyi * cA));
          }
          ctxP.stroke();
        }
      }
      drawLiveTail({
        isSpr: s.main_spray === 1,
        sCx: s.cx,
        sCy: s.cy,
        sprayArr: fMainSpray,
        cxArr: F.cx || [],
        cyArr: F.cy || [],
        color: "#4ce8ff",
        lineWidth: 1.9 * dpr,
      });
      drawLiveTail({
        isSpr: s.side_spray === 1,
        sCx: s.scx,
        sCy: s.scy,
        sprayArr: fSideSpray,
        cxArr: fScx,
        cyArr: fScy,
        color: "#f43f5e",
        lineWidth: 1.8 * dpr,
      });
    }

    const wxVal = s.wx;
    const wyVal = s.wy;
    const isMainSpraying = (s.main_spray === 1);
    const isSideSpraying = (s.side_spray === 1);
    let rNozText = "N/A";
    if (wxVal !== null && wyVal !== null) {
      const wx = Number(wxVal);
      const wy = Number(wyVal);
      const rNoz = Math.hypot(wx, wy);
      rNozText = `${rNoz.toFixed(1)} mm`;
      ctxP.beginPath();
      ctxP.arc(vp.toX(wx), vp.toY(wy), 5.8 * dpr, 0, 2 * Math.PI);
      ctxP.fillStyle = isMainSpraying ? "#ffe600" : "#ffaa00";
      ctxP.fill();
      ctxP.strokeStyle = "#ffffff";
      ctxP.lineWidth = 1.3 * dpr;
      ctxP.stroke();
    }
    if (s.swx !== null && s.swy !== null && isSideSpraying) {
      ctxP.beginPath();
      ctxP.arc(vp.toX(Number(s.swx)), vp.toY(Number(s.swy)), 5.0 * dpr, 0, 2 * Math.PI);
      ctxP.fillStyle = "#f43f5e";
      ctxP.fill();
      ctxP.strokeStyle = "#ffffff";
      ctxP.lineWidth = 1.2 * dpr;
      ctxP.stroke();
    }

    const fontSize = Math.round(12 * dpr);
    ctxP.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxP.fillStyle = "#eef4fa";
    ctxP.fillText(`Process Time: ${s.pt.toFixed(2)}s / ${s.pd.toFixed(2)}s`, 12 * dpr, 20 * dpr);
    ctxP.fillText(`r = ${rNozText}`, 12 * dpr, 36 * dpr);
    ctxP.fillText(`Nozzle Coverage: ${Number(s.cov || 0).toFixed(1)}% / ${finalCov.toFixed(1)}%`, 12 * dpr, 52 * dpr);
  }

  let film2dHover = null;
  let radial1dHover = null;
  let cum1dHover = null;

  function niceAxisMax(val) {
    if (!Number.isFinite(val) || val <= 0) return 1.0;
    const exp = Math.floor(Math.log10(val));
    const pow10 = Math.pow(10, exp);
    const frac = val / pow10;
    let niceFrac = 10;
    if (frac <= 1.0) niceFrac = 1.0;
    else if (frac <= 1.2) niceFrac = 1.2;
    else if (frac <= 1.5) niceFrac = 1.5;
    else if (frac <= 2.0) niceFrac = 2.0;
    else if (frac <= 2.5) niceFrac = 2.5;
    else if (frac <= 3.0) niceFrac = 3.0;
    else if (frac <= 4.0) niceFrac = 4.0;
    else if (frac <= 5.0) niceFrac = 5.0;
    else if (frac <= 6.0) niceFrac = 6.0;
    else if (frac <= 8.0) niceFrac = 8.0;
    return niceFrac * pow10;
  }

  function formatTickVal(v) {
    if (Math.abs(v) < 1e-9) return "0";
    if (v >= 100) return v.toFixed(0);
    if (v >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  function drawTooltipBox(ctx, canvasW, canvasH, anchorX, anchorY, tipLines, dpr) {
    const padX = 8 * dpr;
    const padY = 6 * dpr;
    const lineH = 15 * dpr;
    ctx.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    let maxW = 0;
    for (let i = 0; i < tipLines.length; i++) {
      maxW = Math.max(maxW, ctx.measureText(tipLines[i]).width);
    }
    const boxW = maxW + 2 * padX;
    const boxH = tipLines.length * lineH + 2 * padY - 2 * dpr;
    let bx = anchorX + 12 * dpr;
    let by = anchorY - boxH - 8 * dpr;
    if (bx + boxW > canvasW - 8 * dpr) bx = anchorX - boxW - 12 * dpr;
    if (bx < 8 * dpr) bx = 8 * dpr;
    if (by < 8 * dpr) by = anchorY + 14 * dpr;
    if (by + boxH > canvasH - 8 * dpr) by = canvasH - boxH - 8 * dpr;

    ctx.fillStyle = "rgba(11, 14, 20, 0.92)";
    ctx.strokeStyle = "#4ce8ff";
    ctx.lineWidth = 1.0 * dpr;
    ctx.beginPath();
    ctx.rect(bx, by, boxW, boxH);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#eef4fa";
    for (let i = 0; i < tipLines.length; i++) {
      ctx.fillText(tipLines[i], bx + padX, by + padY + (i + 0.8) * lineH - 2 * dpr);
    }
  }

  function drawFilm2D(idx, tOverride) {
    if (!film2dCanvas || !ctxF) return -1;
    const { w, h, dpr } = syncCanvasSize(film2dCanvas);
    ctxF.clearRect(0, 0, w, h);
    ctxF.fillStyle = "#050608";
    ctxF.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const rMm = Number(wafer.radius_mm || 150);
    const cbMarginR = 72 * dpr;
    const plotW = Math.max(120 * dpr, w - cbMarginR);
    const vp = makeViewport(plotW, h, -rMm * 1.12, rMm * 1.12, -rMm * 1.12, rMm * 1.12, 16 * dpr);
    const ox = vp.toX(0);
    const oy = vp.toY(0);
    const rPx = rMm * vp.scale;

    // Subtle wafer-frame coordinate grid
    ctxF.strokeStyle = "rgba(120, 135, 155, 0.16)";
    ctxF.lineWidth = 1;
    ctxF.fillStyle = "rgba(160, 175, 195, 0.45)";
    ctxF.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const ticks = [-100, -50, 0, 50, 100];
    for (let ti = 0; ti < ticks.length; ti++) {
      const g = ticks[ti];
      if (Math.abs(g) <= rMm) {
        const px = vp.toX(g);
        ctxF.beginPath();
        ctxF.moveTo(px, vp.toY(-rMm * 1.05));
        ctxF.lineTo(px, vp.toY(rMm * 1.05));
        ctxF.stroke();
        ctxF.fillText(String(g), px - 10 * dpr, vp.toY(-rMm * 1.06) + 9 * dpr);

        const py = vp.toY(g);
        ctxF.beginPath();
        ctxF.moveTo(vp.toX(-rMm * 1.05), py);
        ctxF.lineTo(vp.toX(rMm * 1.05), py);
        ctxF.stroke();
        ctxF.fillText(String(g), vp.toX(-rMm * 1.09), py + 3 * dpr);
      }
    }

    // Wafer disc base
    ctxF.beginPath();
    ctxF.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxF.fillStyle = "#23252a";
    ctxF.fill();

    const filmIdx = renderFilmAtTime(s.t);
    const hasFilm = (filmIdx >= 0 && filmBytes !== null);
    const wetPct = (hasFilm && filmIdx < filmWetArr.length) ? Number(filmWetArr[filmIdx]) : 0.0;
    const minUm = (hasFilm && filmIdx < filmMinArr.length) ? Number(filmMinArr[filmIdx]) : 0.0;
    const maxUm = (hasFilm && filmIdx < filmMaxArr.length) ? Number(filmMaxArr[filmIdx]) : 0.0;
    const meanUm = (hasFilm && filmIdx < filmMeanArr.length) ? Number(filmMeanArr[filmIdx]) : 0.0;

    if (hasFilm) {
      ctxF.save();
      ctxF.beginPath();
      ctxF.arc(ox, oy, rPx, 0, 2 * Math.PI);
      ctxF.clip();
      ctxF.imageSmoothingEnabled = true;
      ctxF.drawImage(filmCanvas, ox - rPx, oy - rPx, 2 * rPx, 2 * rPx);

      // Dry-out Front contour (wet cell bordering dry wafer cell)
      if (wetPct > 0.0 && wetPct < 100.0) {
        const off = filmIdx * filmFrameSize;
        const cellWorld = (2 * rMm) / filmGn;
        const cellPx = cellWorld * vp.scale;
        const x0Px = ox - rPx;
        const y0Px = oy - rPx;
        const r2Mm = rMm * rMm;
        ctxF.strokeStyle = "#ff3b30";
        ctxF.lineWidth = Math.max(1.5, 2.0 * dpr);
        ctxF.beginPath();
        for (let row = 0; row < filmGn; row++) {
          const wyC = rMm - (row + 0.5) * cellWorld;
          for (let col = 0; col < filmGn; col++) {
            const wxC = -rMm + (col + 0.5) * cellWorld;
            if (wxC * wxC + wyC * wyC > r2Mm) continue;
            const v = filmBytes[off + row * filmGn + col];
            if (v === 0) continue;
            const cxLeft = x0Px + col * cellPx;
            const cyTop = y0Px + row * cellPx;
            if (col + 1 < filmGn) {
              const wxR = wxC + cellWorld;
              if (wxR * wxR + wyC * wyC <= r2Mm && filmBytes[off + row * filmGn + col + 1] === 0) {
                ctxF.moveTo(cxLeft + cellPx, cyTop);
                ctxF.lineTo(cxLeft + cellPx, cyTop + cellPx);
              }
            }
            if (col - 1 >= 0) {
              const wxL = wxC - cellWorld;
              if (wxL * wxL + wyC * wyC <= r2Mm && filmBytes[off + row * filmGn + col - 1] === 0) {
                ctxF.moveTo(cxLeft, cyTop);
                ctxF.lineTo(cxLeft, cyTop + cellPx);
              }
            }
            if (row + 1 < filmGn) {
              const wyD = wyC - cellWorld;
              if (wxC * wxC + wyD * wyD <= r2Mm && filmBytes[off + (row + 1) * filmGn + col] === 0) {
                ctxF.moveTo(cxLeft, cyTop + cellPx);
                ctxF.lineTo(cxLeft + cellPx, cyTop + cellPx);
              }
            }
            if (row - 1 >= 0) {
              const wyU = wyC + cellWorld;
              if (wxC * wxC + wyU * wyU <= r2Mm && filmBytes[off + (row - 1) * filmGn + col] === 0) {
                ctxF.moveTo(cxLeft, cyTop);
                ctxF.lineTo(cxLeft + cellPx, cyTop);
              }
            }
          }
        }
        ctxF.stroke();
      }
      ctxF.restore();
    }

    // Wafer Edge & fixed notch (Wafer Frame)
    ctxF.beginPath();
    ctxF.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctxF.strokeStyle = "rgba(220, 225, 235, 0.78)";
    ctxF.lineWidth = 1.8 * dpr;
    ctxF.stroke();

    // Active Nozzle markers in wafer frame (NO Nozzle Trajectory per spec)
    if (s.wx !== null && s.wy !== null && s.main_spray === 1) {
      ctxF.beginPath();
      ctxF.arc(vp.toX(Number(s.wx)), vp.toY(Number(s.wy)), 5.8 * dpr, 0, 2 * Math.PI);
      ctxF.fillStyle = "#ff9500";
      ctxF.fill();
      ctxF.strokeStyle = "#ffffff";
      ctxF.lineWidth = 1.6 * dpr;
      ctxF.stroke();
    }
    if (s.swx !== null && s.swy !== null && s.side_spray === 1) {
      ctxF.beginPath();
      ctxF.arc(vp.toX(Number(s.swx)), vp.toY(Number(s.swy)), 5.0 * dpr, 0, 2 * Math.PI);
      ctxF.fillStyle = "#f43f5e";
      ctxF.fill();
      ctxF.strokeStyle = "#ffffff";
      ctxF.lineWidth = 1.4 * dpr;
      ctxF.stroke();
    }

    // Vertical Viridis Colorbar on right margin (positioned below panel-title)
    const cbX = plotW + 10 * dpr;
    const cbW = 14 * dpr;
    const cbTop = 44 * dpr;
    const cbBottom = h - 24 * dpr;
    const cbH = Math.max(40 * dpr, cbBottom - cbTop);
    const steps = 64;
    for (let si = 0; si < steps; si++) {
      const frac = 1.0 - (si / (steps - 1));
      const lutIdx = Math.min(255, Math.max(0, Math.round(frac * 255))) * 3;
      ctxF.fillStyle = `rgb(${VIRIDIS_LUT[lutIdx]},${VIRIDIS_LUT[lutIdx + 1]},${VIRIDIS_LUT[lutIdx + 2]})`;
      const y0 = cbTop + (si / steps) * cbH;
      const y1 = cbTop + ((si + 1) / steps) * cbH;
      ctxF.fillRect(cbX, y0, cbW, Math.ceil(y1 - y0));
    }
    ctxF.strokeStyle = "#3a4250";
    ctxF.lineWidth = 1 * dpr;
    ctxF.strokeRect(cbX, cbTop, cbW, cbH);

    ctxF.fillStyle = "#c5ced8";
    ctxF.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxF.fillText("um", cbX, cbTop - 6 * dpr);
    const nTicks = 4;
    for (let ti = 0; ti <= nTicks; ti++) {
      const frac = ti / nTicks;
      const val = filmVmaxUm * (1.0 - frac);
      const ty = cbTop + frac * cbH;
      ctxF.fillText(formatTickVal(val), cbX + cbW + 5 * dpr, ty + 3 * dpr);
    }

    // Top-left monospace HUD matching Live Recipe Simulation
    const hudLines = [
      `Time: ${s.t.toFixed(2)}s | ${Math.round(s.rpm)} RPM`,
      `Wet Coverage: ${wetPct.toFixed(1)}%`,
      `Min Thickness: ${minUm.toFixed(2)} um`,
      `Max Thickness: ${maxUm.toFixed(2)} um`,
      `Mean Thickness: ${meanUm.toFixed(2)} um`
    ];
    const fontSize = Math.round(12 * dpr);
    ctxF.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxF.fillStyle = "#eef4fa";
    for (let li = 0; li < hudLines.length; li++) {
      ctxF.fillText(hudLines[li], 12 * dpr, (20 + li * 16) * dpr);
    }
    if (!hasFilm) {
      ctxF.fillStyle = "#ffcb6b";
      ctxF.fillText("Film: Computing / Click Refresh", 12 * dpr, (20 + hudLines.length * 16) * dpr);
    }

    // Hover readout inside wafer disc
    if (hasFilm && film2dHover !== null) {
      const hx = (film2dHover.x - ox) / vp.scale;
      const hy = (oy - film2dHover.y) / vp.scale;
      if (hx * hx + hy * hy <= rMm * rMm) {
        const col = Math.min(filmGn - 1, Math.max(0, Math.floor(((hx + rMm) / (2 * rMm)) * filmGn)));
        const row = Math.min(filmGn - 1, Math.max(0, Math.floor(((rMm - hy) / (2 * rMm)) * filmGn)));
        const qVal = filmBytes[filmIdx * filmFrameSize + row * filmGn + col];
        const hEst = qVal === 0 ? 0.0 : (filmHCritUm + ((qVal - 1) / 254.0) * (filmVmaxUm - filmHCritUm));
        const hLbl = qVal === 0 ? `< ${filmHCritUm.toFixed(2)} um (dry)` : `${hEst.toFixed(2)} um`;
        drawTooltipBox(
          ctxF,
          w,
          h,
          film2dHover.x,
          film2dHover.y,
          [`x: ${hx.toFixed(1)} mm`, `y: ${hy.toFixed(1)} mm`, `h: ${hLbl}`],
          dpr
        );
      }
    }
    return filmIdx;
  }

  function drawRadial1D(idx, tOverride, filmIdxOverride) {
    if (!radial1dCanvas || !ctxR) return;
    const { w, h, dpr } = syncCanvasSize(radial1dCanvas);
    ctxR.clearRect(0, 0, w, h);
    ctxR.fillStyle = "#050608";
    ctxR.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const filmIdx = (filmIdxOverride !== undefined && filmIdxOverride >= 0) ? filmIdxOverride : filmTimeIndex(s.t);
    const hasRadial = (filmIdx >= 0 && radialMeanArr !== null && radialStdArr !== null && radialBins > 0);
    if (lblRadialCurrentTime) {
      const tDisp = (hasRadial && filmIdx < filmTimes.length) ? Number(filmTimes[filmIdx]) : s.t;
      lblRadialCurrentTime.textContent = `t = ${tDisp.toFixed(2)}s`;
    }

    if (!hasRadial) {
      ctxR.font = `${Math.round(13 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctxR.fillStyle = "#9aa6b4";
      ctxR.textAlign = "center";
      ctxR.fillText('Film not computed — click "Refresh Preview" or "Run Liquid Simulation"', w * 0.5, h * 0.5);
      ctxR.textAlign = "left";
      return;
    }

    const rMm = Number(wafer.radius_mm || 150);
    const padL = 58 * dpr;
    const padR = 20 * dpr;
    const padT = 36 * dpr;
    const padB = 44 * dpr;
    const plotW = Math.max(40 * dpr, w - padL - padR);
    const plotH = Math.max(40 * dpr, h - padT - padB);

    const off = filmIdx * radialBins;
    const xs = [];
    const means = [];
    const stds = [];
    let frameMaxY = 0.0;
    for (let b = 0; b < radialBins; b++) {
      const m = radialMeanArr[off + b];
      const sd = radialStdArr[off + b];
      if (Number.isFinite(m)) {
        const sSafe = Number.isFinite(sd) ? sd : 0.0;
        xs.push(Number(radialRMm[b]));
        means.push(m);
        stds.push(sSafe);
        if (m + sSafe > frameMaxY) frameMaxY = m + sSafe;
      }
    }

    const yMax = niceAxisMax(Math.max(1.0, frameMaxY * 1.12, radialYMaxUm * 0.08, filmHCritUm * 1.15));
    const xMax = Math.max(10.0, rMm);
    const toPxX = function(rVal) { return padL + (rVal / xMax) * plotW; };
    const toPxY = function(yVal) { return padT + plotH - (Math.max(0, Math.min(yMax, yVal)) / yMax) * plotH; };

    // Grid & axes
    ctxR.strokeStyle = "rgba(120, 135, 155, 0.18)";
    ctxR.lineWidth = 1 * dpr;
    ctxR.fillStyle = "#9aa6b4";
    ctxR.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;

    const yTicks = 5;
    for (let yi = 0; yi <= yTicks; yi++) {
      const yVal = (yMax * yi) / yTicks;
      const py = toPxY(yVal);
      ctxR.beginPath();
      ctxR.moveTo(padL, py);
      ctxR.lineTo(padL + plotW, py);
      ctxR.stroke();
      ctxR.textAlign = "right";
      ctxR.fillText(formatTickVal(yVal), padL - 6 * dpr, py + 3 * dpr);
    }

    const xTicks = 5;
    ctxR.textAlign = "center";
    for (let xi = 0; xi <= xTicks; xi++) {
      const xVal = (xMax * xi) / xTicks;
      const px = toPxX(xVal);
      ctxR.beginPath();
      ctxR.moveTo(px, padT);
      ctxR.lineTo(px, padT + plotH);
      ctxR.stroke();
      ctxR.fillText(String(Math.round(xVal)), px, padT + plotH + 15 * dpr);
    }

    // Axis border
    ctxR.strokeStyle = "#3a4250";
    ctxR.lineWidth = 1.2 * dpr;
    ctxR.strokeRect(padL, padT, plotW, plotH);

    // Axis titles
    ctxR.fillStyle = "#c5ced8";
    ctxR.font = `${Math.round(11 * dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctxR.fillText("Radius (mm)", padL + plotW * 0.5, h - 8 * dpr);
    ctxR.save();
    ctxR.translate(15 * dpr, padT + plotH * 0.5);
    ctxR.rotate(-Math.PI * 0.5);
    ctxR.fillText("Film Thickness (um)", 0, 0);
    ctxR.restore();
    ctxR.textAlign = "left";

    if (xs.length > 0) {
      // +-1 Std Dev shaded band
      ctxR.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = toPxX(xs[i]);
        const py = toPxY(means[i] + stds[i]);
        if (i === 0) ctxR.moveTo(px, py);
        else ctxR.lineTo(px, py);
      }
      for (let i = xs.length - 1; i >= 0; i--) {
        const px = toPxX(xs[i]);
        const py = toPxY(Math.max(0.0, means[i] - stds[i]));
        ctxR.lineTo(px, py);
      }
      ctxR.closePath();
      ctxR.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctxR.fill();

      // Radial Mean line
      ctxR.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = toPxX(xs[i]);
        const py = toPxY(means[i]);
        if (i === 0) ctxR.moveTo(px, py);
        else ctxR.lineTo(px, py);
      }
      ctxR.strokeStyle = "#4ce8ff";
      ctxR.lineWidth = 2.2 * dpr;
      ctxR.lineJoin = "round";
      ctxR.stroke();

      // Radial Mean markers
      ctxR.fillStyle = "#4ce8ff";
      const dotR = 2.3 * dpr;
      for (let i = 0; i < xs.length; i++) {
        ctxR.beginPath();
        ctxR.arc(toPxX(xs[i]), toPxY(means[i]), dotR, 0, 2 * Math.PI);
        ctxR.fill();
      }
    }

    // Critical Dewetting Thickness dashed reference line
    if (Number.isFinite(filmHCritUm) && filmHCritUm >= 0) {
      const yCritPx = toPxY(filmHCritUm);
      ctxR.save();
      ctxR.strokeStyle = "#ff6b6b";
      ctxR.lineWidth = 1.5 * dpr;
      ctxR.setLineDash([6 * dpr, 4 * dpr]);
      ctxR.beginPath();
      ctxR.moveTo(padL, yCritPx);
      ctxR.lineTo(padL + plotW, yCritPx);
      ctxR.stroke();
      ctxR.setLineDash([]);

      const critLbl = `Critical Dewetting: ${filmHCritUm.toFixed(2)} um`;
      ctxR.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const tw = ctxR.measureText(critLbl).width;
      const lblPadX = 4 * dpr;
      const lblH = 14 * dpr;
      const lblX = padL + plotW - tw - 2 * lblPadX - 6 * dpr;
      const placeBelow = (yCritPx - padT) < 18 * dpr;
      const lblY = placeBelow ? (yCritPx + 3 * dpr) : (yCritPx - lblH - 3 * dpr);
      ctxR.fillStyle = "rgba(5, 6, 8, 0.82)";
      ctxR.fillRect(lblX, lblY, tw + 2 * lblPadX, lblH);
      ctxR.fillStyle = "#ff8585";
      ctxR.textAlign = "left";
      ctxR.fillText(critLbl, lblX + lblPadX, lblY + 10.5 * dpr);
      ctxR.restore();
    }

    // Edge Exclusion vertical dashed reference line
    if (Number.isFinite(filmEdgeExclMm) && filmEdgeExclMm > 0 && filmEdgeExclMm < xMax) {
      const rValidMax = xMax - filmEdgeExclMm;
      const xEePx = toPxX(rValidMax);
      ctxR.save();
      ctxR.strokeStyle = "rgba(255, 203, 107, 0.8)";
      ctxR.lineWidth = 1.4 * dpr;
      ctxR.setLineDash([5 * dpr, 4 * dpr]);
      ctxR.beginPath();
      ctxR.moveTo(xEePx, padT);
      ctxR.lineTo(xEePx, padT + plotH);
      ctxR.stroke();
      ctxR.setLineDash([]);
      const eeLbl = `EE (${rValidMax.toFixed(0)}mm)`;
      ctxR.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const eeW = ctxR.measureText(eeLbl).width + 6 * dpr;
      const eeX = Math.max(padL + 4 * dpr, xEePx - eeW - 4 * dpr);
      ctxR.fillStyle = "rgba(5, 6, 8, 0.82)";
      ctxR.fillRect(eeX, padT + 4 * dpr, eeW, 14 * dpr);
      ctxR.fillStyle = "#ffcb6b";
      ctxR.textAlign = "left";
      ctxR.fillText(eeLbl, eeX + 3 * dpr, padT + 14.5 * dpr);
      ctxR.restore();
    }

    // Top-left legend & live timestamp
    ctxR.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const tFilm = (filmIdx < filmTimes.length) ? Number(filmTimes[filmIdx]) : s.t;
    ctxR.fillStyle = "#eef4fa";
    ctxR.fillText(`t = ${tFilm.toFixed(2)}s`, padL + 8 * dpr, padT + 16 * dpr);

    ctxR.fillStyle = "rgba(76, 232, 255, 0.25)";
    ctxR.fillRect(padL + 8 * dpr, padT + 25 * dpr, 14 * dpr, 9 * dpr);
    ctxR.fillStyle = "#c5ced8";
    ctxR.fillText("±1 Std Dev", padL + 27 * dpr, padT + 33 * dpr);

    ctxR.strokeStyle = "#4ce8ff";
    ctxR.lineWidth = 2 * dpr;
    ctxR.beginPath();
    ctxR.moveTo(padL + 8 * dpr, padT + 46 * dpr);
    ctxR.lineTo(padL + 22 * dpr, padT + 46 * dpr);
    ctxR.stroke();
    ctxR.fillText("Radial Mean", padL + 27 * dpr, padT + 50 * dpr);

    ctxR.save();
    ctxR.strokeStyle = "#ff6b6b";
    ctxR.lineWidth = 1.5 * dpr;
    ctxR.setLineDash([4 * dpr, 3 * dpr]);
    ctxR.beginPath();
    ctxR.moveTo(padL + 8 * dpr, padT + 63 * dpr);
    ctxR.lineTo(padL + 22 * dpr, padT + 63 * dpr);
    ctxR.stroke();
    ctxR.setLineDash([]);
    ctxR.fillStyle = "#ff8585";
    ctxR.fillText(`Critical Dewetting (${filmHCritUm.toFixed(2)} um)`, padL + 27 * dpr, padT + 67 * dpr);
    ctxR.restore();

    // Interactive hover crosshair
    if (
      radial1dHover !== null &&
      xs.length > 0 &&
      radial1dHover.x >= padL &&
      radial1dHover.x <= padL + plotW &&
      radial1dHover.y >= padT &&
      radial1dHover.y <= padT + plotH
    ) {
      const rHover = ((radial1dHover.x - padL) / plotW) * xMax;
      let bestI = 0;
      let bestDist = Infinity;
      for (let i = 0; i < xs.length; i++) {
        const d = Math.abs(xs[i] - rHover);
        if (d < bestDist) {
          bestDist = d;
          bestI = i;
        }
      }
      const px = toPxX(xs[bestI]);
      const py = toPxY(means[bestI]);
      ctxR.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctxR.lineWidth = 1 * dpr;
      ctxR.setLineDash([3 * dpr, 3 * dpr]);
      ctxR.beginPath();
      ctxR.moveTo(px, padT);
      ctxR.lineTo(px, padT + plotH);
      ctxR.stroke();
      ctxR.setLineDash([]);

      ctxR.beginPath();
      ctxR.arc(px, py, 4.5 * dpr, 0, 2 * Math.PI);
      ctxR.fillStyle = "#ffe600";
      ctxR.fill();

      drawTooltipBox(
        ctxR,
        w,
        h,
        px,
        py,
        [
          `r: ${xs[bestI].toFixed(1)} mm`,
          `Mean: ${means[bestI].toFixed(2)} um`,
          `Std: ±${stds[bestI].toFixed(2)} um`
        ],
        dpr
      );
    }
  }

  function drawCumulative1D(idx, tOverride) {
    if (!cumulative1dCanvas || !ctxCum) return;
    const { w, h, dpr } = syncCanvasSize(cumulative1dCanvas);
    ctxCum.clearRect(0, 0, w, h);
    ctxCum.fillStyle = "#050608";
    ctxCum.fillRect(0, 0, w, h);

    const s = sampleAtTime(tOverride !== undefined ? tOverride : Number(times[idx] || 0));
    const hasCum = (FILM && filmTimes.length > 0 && filmMeanArr.length > 0);
    if (lblCumulativeCurrentTime) {
      lblCumulativeCurrentTime.textContent = `t = ${s.t.toFixed(2)}s`;
    }
    if (!hasCum) {
      ctxCum.font = `${Math.round(13 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctxCum.fillStyle = "#9aa6b4";
      ctxCum.textAlign = "center";
      ctxCum.fillText('Film not computed — click "Refresh Preview" or "Run Liquid Simulation"', w * 0.5, h * 0.5);
      ctxCum.textAlign = "left";
      return;
    }

    const padL = 58 * dpr;
    const padR = 58 * dpr;
    const padT = 32 * dpr;
    const padB = 42 * dpr;
    const plotW = Math.max(60 * dpr, w - padL - padR);
    const plotH = Math.max(40 * dpr, h - padT - padB);

    const tMax = Math.max(0.1, totalDur, Number(filmTimes[filmTimes.length - 1] || 0));
    let meanMax = 1.0;
    const hasCumStd = (filmStdArr.length === filmTimes.length);
    for (let i = 0; i < filmMeanArr.length; i++) {
      const m = Number(filmMeanArr[i]);
      const sd = hasCumStd ? Number(filmStdArr[i] || 0) : 0;
      if (m + sd > meanMax) meanMax = m + sd;
    }
    const yMax = niceAxisMax(meanMax * 1.12);
    const toPxX = function(tv) { return padL + (Math.max(0, Math.min(tMax, tv)) / tMax) * plotW; };
    const toPxY = function(yv) { return padT + plotH - (Math.max(0, Math.min(yMax, yv)) / yMax) * plotH; };
    const toPxY2 = function(pct) { return padT + plotH - (Math.max(0, Math.min(100, pct)) / 100.0) * plotH; };

    ctxCum.strokeStyle = "rgba(120, 135, 155, 0.18)";
    ctxCum.lineWidth = 1 * dpr;
    ctxCum.fillStyle = "#9aa6b4";
    ctxCum.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;

    const yTicks = 4;
    for (let yi = 0; yi <= yTicks; yi++) {
      const yv = (yMax * yi) / yTicks;
      const py = toPxY(yv);
      ctxCum.beginPath();
      ctxCum.moveTo(padL, py);
      ctxCum.lineTo(padL + plotW, py);
      ctxCum.stroke();
      ctxCum.textAlign = "right";
      ctxCum.fillStyle = "#4ce8ff";
      ctxCum.fillText(formatTickVal(yv), padL - 6 * dpr, py + 3 * dpr);
      ctxCum.textAlign = "left";
      ctxCum.fillStyle = "#34d399";
      ctxCum.fillText(`${Math.round((100 * yi) / yTicks)}%`, padL + plotW + 6 * dpr, py + 3 * dpr);
    }

    const xTicks = 5;
    ctxCum.textAlign = "center";
    ctxCum.fillStyle = "#9aa6b4";
    for (let xi = 0; xi <= xTicks; xi++) {
      const tv = (tMax * xi) / xTicks;
      const px = toPxX(tv);
      ctxCum.beginPath();
      ctxCum.moveTo(px, padT);
      ctxCum.lineTo(px, padT + plotH);
      ctxCum.stroke();
      ctxCum.fillText(`${tv.toFixed(1)}s`, px, padT + plotH + 15 * dpr);
    }

    ctxCum.strokeStyle = "#3a4250";
    ctxCum.lineWidth = 1.2 * dpr;
    ctxCum.strokeRect(padL, padT, plotW, plotH);

    ctxCum.fillStyle = "#c5ced8";
    ctxCum.font = `${Math.round(11 * dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctxCum.fillText("Time (s)", padL + plotW * 0.5, h - 8 * dpr);
    ctxCum.save();
    ctxCum.translate(15 * dpr, padT + plotH * 0.5);
    ctxCum.rotate(-Math.PI * 0.5);
    ctxCum.fillStyle = "#4ce8ff";
    ctxCum.fillText("Mean Thickness (um)", 0, 0);
    ctxCum.restore();
    ctxCum.save();
    ctxCum.translate(w - 13 * dpr, padT + plotH * 0.5);
    ctxCum.rotate(Math.PI * 0.5);
    ctxCum.fillStyle = "#34d399";
    ctxCum.fillText("Wet Coverage (%)", 0, 0);
    ctxCum.restore();
    ctxCum.textAlign = "left";

    // Wet Coverage (%) curve
    if (filmWetArr.length === filmTimes.length) {
      ctxCum.beginPath();
      for (let i = 0; i < filmTimes.length; i++) {
        const px = toPxX(Number(filmTimes[i]));
        const py = toPxY2(Number(filmWetArr[i]));
        if (i === 0) ctxCum.moveTo(px, py);
        else ctxCum.lineTo(px, py);
      }
      ctxCum.strokeStyle = "rgba(52, 211, 153, 0.85)";
      ctxCum.lineWidth = 1.8 * dpr;
      ctxCum.stroke();
    }

    // +-1 Std Dev shaded band for Mean Thickness
    if (hasCumStd && filmTimes.length > 0) {
      ctxCum.beginPath();
      for (let i = 0; i < filmTimes.length; i++) {
        const px = toPxX(Number(filmTimes[i]));
        const py = toPxY(Number(filmMeanArr[i]) + Number(filmStdArr[i] || 0));
        if (i === 0) ctxCum.moveTo(px, py);
        else ctxCum.lineTo(px, py);
      }
      for (let i = filmTimes.length - 1; i >= 0; i--) {
        const px = toPxX(Number(filmTimes[i]));
        const py = toPxY(Math.max(0.0, Number(filmMeanArr[i]) - Number(filmStdArr[i] || 0)));
        ctxCum.lineTo(px, py);
      }
      ctxCum.closePath();
      ctxCum.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctxCum.fill();
    }

    // Mean Thickness (um) curve
    ctxCum.beginPath();
    for (let i = 0; i < filmTimes.length; i++) {
      const px = toPxX(Number(filmTimes[i]));
      const py = toPxY(Number(filmMeanArr[i]));
      if (i === 0) ctxCum.moveTo(px, py);
      else ctxCum.lineTo(px, py);
    }
    ctxCum.strokeStyle = "#4ce8ff";
    ctxCum.lineWidth = 2.2 * dpr;
    ctxCum.stroke();

    // Synced vertical playhead line at s.t
    const fIdx = Math.max(0, filmTimeIndex(s.t));
    const curX = toPxX(s.t);
    ctxCum.save();
    ctxCum.strokeStyle = "rgba(76, 232, 255, 0.7)";
    ctxCum.lineWidth = 1.4 * dpr;
    ctxCum.setLineDash([4 * dpr, 3 * dpr]);
    ctxCum.beginPath();
    ctxCum.moveTo(curX, padT);
    ctxCum.lineTo(curX, padT + plotH);
    ctxCum.stroke();
    ctxCum.restore();

    const curMean = Number(filmMeanArr[fIdx] || 0);
    const curWet = (fIdx < filmWetArr.length) ? Number(filmWetArr[fIdx]) : 0;
    ctxCum.beginPath();
    ctxCum.arc(curX, toPxY(curMean), 4.2 * dpr, 0, 2 * Math.PI);
    ctxCum.fillStyle = "#4ce8ff";
    ctxCum.fill();
    if (filmWetArr.length === filmTimes.length) {
      ctxCum.beginPath();
      ctxCum.arc(curX, toPxY2(curWet), 4.0 * dpr, 0, 2 * Math.PI);
      ctxCum.fillStyle = "#34d399";
      ctxCum.fill();
    }

    ctxCum.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxCum.fillStyle = "#eef4fa";
    ctxCum.fillText(
      `t = ${s.t.toFixed(2)}s | Mean: ${curMean.toFixed(2)} um | Wet: ${curWet.toFixed(1)}%`,
      padL + 8 * dpr,
      padT + 16 * dpr
    );

    if (
      cum1dHover !== null &&
      cum1dHover.x >= padL &&
      cum1dHover.x <= padL + plotW &&
      cum1dHover.y >= padT &&
      cum1dHover.y <= padT + plotH
    ) {
      const tHover = ((cum1dHover.x - padL) / plotW) * tMax;
      const hi = Math.max(0, filmTimeIndex(tHover));
      const tx = toPxX(Number(filmTimes[hi]));
      const ty = toPxY(Number(filmMeanArr[hi]));
      ctxCum.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctxCum.lineWidth = 1 * dpr;
      ctxCum.beginPath();
      ctxCum.moveTo(tx, padT);
      ctxCum.lineTo(tx, padT + plotH);
      ctxCum.stroke();
      const wetH = (hi < filmWetArr.length) ? Number(filmWetArr[hi]) : 0;
      const tipLines = [
        `t: ${Number(filmTimes[hi]).toFixed(2)} s`,
        hasCumStd
          ? `Mean: ${Number(filmMeanArr[hi]).toFixed(2)} ±${Number(filmStdArr[hi] || 0).toFixed(2)} um`
          : `Mean: ${Number(filmMeanArr[hi]).toFixed(2)} um`,
        `Wet: ${wetH.toFixed(1)}%`
      ];
      drawTooltipBox(ctxCum, w, h, tx, ty, tipLines, dpr);
    }
  }

  function updateUI(idx, tOverride) {
    curIdx = Math.max(0, Math.min(N - 1, idx));
    scrubber.value = String(curIdx);
    const tVal = (tOverride !== undefined) ? tOverride : Number(times[curIdx] || 0);
    timeReadout.textContent = `${tVal.toFixed(2)}s / ${totalDur.toFixed(2)}s`;
    if (lblRadialCurrentTime) {
      lblRadialCurrentTime.textContent = `t = ${tVal.toFixed(2)}s`;
    }
    if (lblCumulativeCurrentTime) {
      lblCumulativeCurrentTime.textContent = `t = ${tVal.toFixed(2)}s`;
    }
    drawChamberFrame(curIdx, tVal);
    drawPatternFrame(curIdx, tVal);
    const filmIdx = drawFilm2D(curIdx, tVal);
    drawRadial1D(curIdx, tVal, filmIdx);
    drawCumulative1D(curIdx, tVal);
  }

  function tick(ts) {
    if (disposed || !playing) {
      lastRafTs = null;
      rafId = null;
      return;
    }
    if (lastRafTs === null) lastRafTs = ts;
    const dtReal = Math.min(0.1, Math.max(0, (ts - lastRafTs) / 1000));
    lastRafTs = ts;

    const dtSim = dtReal * SPEEDS[speedIdx];
    curTime = Math.min(totalDur, curTime + dtSim);

    const idx = timeToIndex(curTime);
    updateUI(idx, curTime);

    if (curTime >= totalDur) {
      playing = false;
      btnPlay.textContent = "Play";
      lastRafTs = null;
      rafId = null;
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  function onPlayClick() {
    if (N <= 1 || totalDur <= 0) return;
    if (playing) {
      playing = false;
      btnPlay.textContent = "Play";
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    } else {
      if (curTime >= totalDur - 1e-4) {
        curTime = 0;
      }
      playing = true;
      btnPlay.textContent = "Pause";
      lastRafTs = null;
      rafId = requestAnimationFrame(tick);
    }
  }
  btnPlay.addEventListener("click", onPlayClick);

  function onResetClick() {
    playing = false;
    btnPlay.textContent = "Play";
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    curTime = 0;
    updateUI(0, 0);
  }
  btnReset.addEventListener("click", onResetClick);

  function onToggleFilmClick() {
    showFilm = !showFilm;
    btnToggleFilm.textContent = showFilm ? "Hide Film" : "Show Film";
    btnToggleFilm.classList.toggle("btn-primary", showFilm);
    updateUI(curIdx, curTime);
  }
  btnToggleFilm.addEventListener("click", onToggleFilmClick);

  function onSlowerClick() {
    speedIdx = Math.max(0, speedIdx - 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  }
  btnSlower.addEventListener("click", onSlowerClick);

  function onFasterClick() {
    speedIdx = Math.min(SPEEDS.length - 1, speedIdx + 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  }
  btnFaster.addEventListener("click", onFasterClick);

  function isRadialCurrentChecked() {
    return Boolean(chkRadialCurrentTime && chkRadialCurrentTime.checked);
  }

  function isCumulativeCurrentChecked() {
    return Boolean(chkCumulativeCurrentTime && chkCumulativeCurrentTime.checked);
  }

  function onGenVideoClick() {
    if (typeof opts.onAction === "function") {
      opts.onAction({
        type: "generate_video",
        show_film: showFilm,
        speed: SPEEDS[speedIdx],
        radial_current_time: isRadialCurrentChecked()
      });
    }
  }
  if (btnGenVideo) {
    btnGenVideo.addEventListener("click", onGenVideoClick);
  }

  function onGenLiquidVideoClick() {
    if (typeof opts.onAction === "function") {
      opts.onAction({
        type: "generate_liquid_video",
        show_film: showFilm,
        speed: SPEEDS[speedIdx],
        radial_current_time: isRadialCurrentChecked()
      });
    }
  }
  if (btnGenLiquidVideo) {
    btnGenLiquidVideo.addEventListener("click", onGenLiquidVideoClick);
  }

  function onGenPatternPngClick() {
    if (typeof opts.onAction === "function") {
      opts.onAction({
        type: "generate_pattern_png",
        show_film: showFilm,
        speed: SPEEDS[speedIdx],
        radial_current_time: isRadialCurrentChecked()
      });
    }
  }
  if (btnGenPatternPng) {
    btnGenPatternPng.addEventListener("click", onGenPatternPngClick);
  }

  function onExportRadialCsvClick() {
    if (typeof opts.onAction === "function" && FILM && radialMeanArr) {
      const fIdx = Math.max(0, filmTimeIndex(curTime));
      const tFilm = (fIdx < filmTimes.length) ? Number(filmTimes[fIdx]) : curTime;
      const radialChecked = isRadialCurrentChecked();
      opts.onAction({
        type: "export_radial_csv",
        film_frame_idx: fIdx,
        time_s: tFilm,
        radial_mode: radialChecked ? "current" : "process_avg",
        radial_current_time: radialChecked,
        cumulative_current_time: isCumulativeCurrentChecked(),
        show_film: showFilm,
        speed: SPEEDS[speedIdx]
      });
    }
  }
  if (btnExportRadialCsv) {
    btnExportRadialCsv.addEventListener("click", onExportRadialCsvClick);
  }

  function onExportCumulativeCsvClick() {
    if (typeof opts.onAction === "function" && FILM && filmTimes.length > 0) {
      const fIdx = Math.max(0, filmTimeIndex(curTime));
      const tFilm = (fIdx < filmTimes.length) ? Number(filmTimes[fIdx]) : curTime;
      const cumChecked = isCumulativeCurrentChecked();
      opts.onAction({
        type: "export_cumulative_csv",
        film_frame_idx: fIdx,
        time_s: tFilm,
        cumulative_mode: cumChecked ? "current" : "full",
        cumulative_current_time: cumChecked,
        radial_current_time: isRadialCurrentChecked(),
        show_film: showFilm,
        speed: SPEEDS[speedIdx]
      });
    }
  }
  if (btnExportCumulativeCsv) {
    btnExportCumulativeCsv.addEventListener("click", onExportCumulativeCsvClick);
  }

  function canvasPointerPos(canvas, ev) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    return {
      x: (ev.clientX - rect.left) * dpr,
      y: (ev.clientY - rect.top) * dpr
    };
  }
  function onFilm2dMove(ev) {
    if (!film2dCanvas) return;
    film2dHover = canvasPointerPos(film2dCanvas, ev);
    if (!playing) updateUI(curIdx, curTime);
  }
  function onFilm2dLeave() {
    film2dHover = null;
    if (!playing) updateUI(curIdx, curTime);
  }
  function onRadial1dMove(ev) {
    if (!radial1dCanvas) return;
    radial1dHover = canvasPointerPos(radial1dCanvas, ev);
    if (!playing) updateUI(curIdx, curTime);
  }
  function onRadial1dLeave() {
    radial1dHover = null;
    if (!playing) updateUI(curIdx, curTime);
  }
  function onCum1dMove(ev) {
    if (!cumulative1dCanvas) return;
    cum1dHover = canvasPointerPos(cumulative1dCanvas, ev);
    if (!playing) updateUI(curIdx, curTime);
  }
  function onCum1dLeave() {
    cum1dHover = null;
    if (!playing) updateUI(curIdx, curTime);
  }
  if (film2dCanvas) {
    film2dCanvas.addEventListener("mousemove", onFilm2dMove);
    film2dCanvas.addEventListener("mouseleave", onFilm2dLeave);
  }
  if (radial1dCanvas) {
    radial1dCanvas.addEventListener("mousemove", onRadial1dMove);
    radial1dCanvas.addEventListener("mouseleave", onRadial1dLeave);
  }
  if (cumulative1dCanvas) {
    cumulative1dCanvas.addEventListener("mousemove", onCum1dMove);
    cumulative1dCanvas.addEventListener("mouseleave", onCum1dLeave);
  }

  function onScrubberInput() {
    playing = false;
    btnPlay.textContent = "Play";
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    const idx = Math.max(0, Math.min(N - 1, Number(scrubber.value || 0)));
    curTime = Number(times[idx] || 0);
    updateUI(idx, curTime);
  }
  scrubber.addEventListener("input", onScrubberInput);

  function onResize() {
    updateUI(curIdx, curTime);
  }
  window.addEventListener("resize", onResize);

  let ro = null;
  if (typeof ResizeObserver !== "undefined" && canvasesWrap) {
    ro = new ResizeObserver(function() {
      updateUI(curIdx, curTime);
    });
    ro.observe(canvasesWrap);
  }

  updateUI(0, 0);

  return function cleanup() {
    disposed = true;
    playing = false;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (ro) {
      ro.disconnect();
      ro = null;
    }
    window.removeEventListener("resize", onResize);
    btnPlay.removeEventListener("click", onPlayClick);
    btnReset.removeEventListener("click", onResetClick);
    btnToggleFilm.removeEventListener("click", onToggleFilmClick);
    btnSlower.removeEventListener("click", onSlowerClick);
    btnFaster.removeEventListener("click", onFasterClick);
    if (btnGenVideo) {
      btnGenVideo.removeEventListener("click", onGenVideoClick);
    }
    if (btnGenLiquidVideo) {
      btnGenLiquidVideo.removeEventListener("click", onGenLiquidVideoClick);
    }
    if (btnGenPatternPng) {
      btnGenPatternPng.removeEventListener("click", onGenPatternPngClick);
    }
    if (btnExportRadialCsv) {
      btnExportRadialCsv.removeEventListener("click", onExportRadialCsvClick);
    }
    if (btnExportCumulativeCsv) {
      btnExportCumulativeCsv.removeEventListener("click", onExportCumulativeCsvClick);
    }
    if (film2dCanvas) {
      film2dCanvas.removeEventListener("mousemove", onFilm2dMove);
      film2dCanvas.removeEventListener("mouseleave", onFilm2dLeave);
    }
    if (radial1dCanvas) {
      radial1dCanvas.removeEventListener("mousemove", onRadial1dMove);
      radial1dCanvas.removeEventListener("mouseleave", onRadial1dLeave);
    }
    if (cumulative1dCanvas) {
      cumulative1dCanvas.removeEventListener("mousemove", onCum1dMove);
      cumulative1dCanvas.removeEventListener("mouseleave", onCum1dLeave);
    }
    scrubber.removeEventListener("input", onScrubberInput);
  };
}
"""

_COMPONENT_JS = (
    _PREVIEW_CORE_JS
    + """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (typeof parentElement._eosLivePreviewCleanup === "function") {
    parentElement._eosLivePreviewCleanup();
    parentElement._eosLivePreviewCleanup = null;
  }
  const dl = data && data.pending_download;
  if (dl && dl.nonce && dl.data_b64 && parentElement._eosLastDownloadNonce !== dl.nonce) {
    parentElement._eosLastDownloadNonce = dl.nonce;
    try {
      const bin = atob(dl.data_b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: dl.mime || "application/octet-stream" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = dl.filename || "download";
      link.style.display = "none";
      parentElement.appendChild(link);
      link.click();
      link.remove();
      setTimeout(function() { URL.revokeObjectURL(url); }, 1000);
    } catch (_err) {
      // Ignore browser download fallback errors
    }
  }
  const root = parentElement.querySelector("#live-preview-root");
  if (!root || !data || !data.payload) {
    return;
  }
  function emitAction(payload) {
    const nonce = Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
    setTriggerValue("action", Object.assign({}, payload, { nonce: nonce }));
  }
  const cleanup = initLivePreview(root, data.payload, {
    initialShowFilm: data.initial_show_film,
    initialSpeed: data.initial_speed,
    initialRadialCurrentTime: data.initial_radial_current_time,
    initialCumulativeCurrentTime: data.initial_cumulative_current_time,
    canvasHeightPx: data.canvas_height_px,
    onAction: emitAction
  });
  parentElement._eosLivePreviewCleanup = cleanup;
  return function() {
    if (typeof parentElement._eosLivePreviewCleanup === "function") {
      parentElement._eosLivePreviewCleanup();
      parentElement._eosLivePreviewCleanup = null;
    }
  };
}
"""
)


def _get_live_preview_component() -> Any:
    """Lazily register and return the singleton Streamlit v2 live preview component."""
    global _LIVE_PREVIEW_COMPONENT
    if _LIVE_PREVIEW_COMPONENT is None:
        import streamlit.components.v2 as st_components_v2

        _LIVE_PREVIEW_COMPONENT = st_components_v2.component(
            "eos_sim_live_preview",
            html=_PREVIEW_HTML,
            css=_PREVIEW_CSS,
            js=_COMPONENT_JS,
            isolate_styles=True,
        )
    return _LIVE_PREVIEW_COMPONENT


def render_live_preview_component(
    payload: LivePreviewBundle | dict[str, Any],
    *,
    initial_show_film: bool = True,
    initial_speed: float = 1.0,
    initial_radial_current_time: bool = False,
    initial_cumulative_current_time: bool = False,
    canvas_height_px: int = 410,
    pending_download: dict[str, str] | None = None,
    key: str = "live_preview_widget",
) -> dict[str, Any] | None:
    """Mount the interactive live preview v2 component and return any triggered export action."""
    payload_dict = payload.to_js_dict() if isinstance(payload, LivePreviewBundle) else payload
    comp = _get_live_preview_component()
    result = comp(
        data={
            "payload": payload_dict,
            "initial_show_film": initial_show_film,
            "initial_speed": float(initial_speed),
            "initial_radial_current_time": initial_radial_current_time,
            "initial_cumulative_current_time": initial_cumulative_current_time,
            "canvas_height_px": max(240, canvas_height_px),
            "pending_download": pending_download,
        },
        on_action_change=lambda: None,
        key=key,
    )
    action = getattr(result, "action", None)
    return action if isinstance(action, dict) else None


def render_live_preview_html(
    payload: LivePreviewBundle | dict[str, Any],
    *,
    canvas_height_px: int = 410,
) -> str:
    """Render a self-contained 60 FPS HTML5 Canvas widget for chamber simulation and Moving Pattern."""
    payload_dict = payload.to_js_dict() if isinstance(payload, LivePreviewBundle) else payload
    payload_json = json.dumps(payload_dict, separators=(",", ":")).replace("</", "<\\/")
    height_px = max(240, canvas_height_px)

    template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }
__PREVIEW_CSS__
</style>
</head>
<body>
__PREVIEW_HTML__
<script>
(function() {
__PREVIEW_CORE_JS__
  const DATA = __PAYLOAD_JSON__;
  const rootEl = document.getElementById("live-preview-root");
  if (rootEl) {
    initLivePreview(rootEl, DATA, { canvasHeightPx: __CANVAS_HEIGHT__ });
  }
})();
</script>
</body>
</html>
"""

    return (
        template.replace("__PREVIEW_CSS__", _PREVIEW_CSS)
        .replace("__PREVIEW_HTML__", _PREVIEW_HTML)
        .replace("__PREVIEW_CORE_JS__", _PREVIEW_CORE_JS)
        .replace("__CANVAS_HEIGHT__", str(height_px))
        .replace("__PAYLOAD_JSON__", payload_json)
    )
