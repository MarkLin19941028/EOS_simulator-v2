"""Unified 60 FPS HTML5 Canvas component for Etching, PRE, and Charging explorers."""

from __future__ import annotations

from typing import Any

from eos_sim.physics.explorer_bundle import ExplorerPlaybackBundle

_EXPLORER_COMPONENT: Any = None

_EXPLORER_CSS = """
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
  gap: 10px;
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
.section-card {
  width: 100%;
  background: #0b0e14;
  border: 1.5px solid #4a5568;
  border-radius: 10px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.analysis-panels {
  display: flex;
  gap: 14px;
  width: 100%;
  align-items: stretch;
}
.analysis-col {
  flex: 1 1 0;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.analysis-col .panel {
  flex: 1 1 auto;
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
#lblRadialCurrentTime, #lblCumulativeCurrentTime, #lblChargeShareCurrentTime {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
canvas {
  display: block;
  width: 100%;
  height: var(--canvas-height, 410px);
}
.cum-canvas {
  height: 290px;
}
"""

_EXPLORER_HTML = """
<div class="wrap" id="explorer-canvas-root">
  <div class="toolbar">
    <button id="btnPlay" class="btn btn-primary" type="button">Play</button>
    <button id="btnReset" class="btn" type="button">Reset</button>
    <button id="btnSlower" class="btn" type="button">&lt;&lt;</button>
    <span id="speedLbl" class="speed-lbl">1x</span>
    <button id="btnFaster" class="btn" type="button">&gt;&gt;</button>
    <div class="scrubber-wrap">
      <input id="scrubber" type="range" min="0" max="0" value="0" step="1" />
      <span id="timeReadout" class="time-readout">0.00s / 0.00s</span>
    </div>
  </div>
  <div class="section-card">
    <div class="analysis-panels">
      <div class="analysis-col">
        <div class="panel">
          <div id="title2d" class="panel-title">2D Wafer Map</div>
          <canvas id="wafer2dCanvas"></canvas>
        </div>
        <div class="card-footer">
          <button id="btnGenVideo" class="btn" type="button">Generate Video (.mp4)</button>
        </div>
      </div>
      <div class="analysis-col">
        <div class="panel">
          <div id="title1d" class="panel-title">Radial Distribution</div>
          <canvas id="radial1dCanvas"></canvas>
        </div>
        <div class="card-footer card-footer-inline">
          <button id="btnExportRadialCsv" class="btn" type="button">Export CSV (.csv)</button>
          <label class="footer-check" title="Unchecked: export final radial distribution. Checked: export radial distribution at the current timestamp.">
            <input id="chkRadialCurrentTime" type="checkbox" />
            <span id="lblRadialCurrentTime">t = 0.00s</span>
          </label>
        </div>
      </div>
    </div>
    <div class="analysis-col">
      <div class="panel">
        <div id="titleCum" class="panel-title">Cumulative Evolution</div>
        <canvas id="cumulative1dCanvas" class="cum-canvas"></canvas>
      </div>
      <div class="card-footer card-footer-inline">
        <button id="btnExportCumulativeCsv" class="btn" type="button">Export CSV (.csv)</button>
        <label class="footer-check" title="Unchecked: export full-process cumulative series. Checked: export series truncated up to the current timestamp.">
          <input id="chkCumulativeCurrentTime" type="checkbox" />
          <span id="lblCumulativeCurrentTime">t = 0.00s</span>
        </label>
      </div>
    </div>
    <div id="chargeShareCard" class="analysis-col" style="display:none;">
      <div class="panel">
        <div class="panel-title">Charge Contribution: Surface (σ_s) vs Liquid (σ_l)</div>
        <canvas id="chargeShareCanvas" class="cum-canvas"></canvas>
      </div>
      <div class="card-footer card-footer-inline">
        <button id="btnExportChargeShareCsv" class="btn" type="button">Export CSV (.csv)</button>
        <label class="footer-check" title="Unchecked: export full-process charge share series. Checked: export series truncated up to the current timestamp.">
          <input id="chkChargeShareCurrentTime" type="checkbox" />
          <span id="lblChargeShareCurrentTime">t = 0.00s</span>
        </label>
      </div>
    </div>
  </div>
</div>
"""

_EXPLORER_JS_CORE = """
function initExplorerCanvas(rootEl, B, opts) {
  opts = opts || {};
  const times = (B && Array.isArray(B.times)) ? B.times : [0];
  const N = times.length;
  const totalDur = Math.max(0, Number((B && B.total_duration_s) || (N > 0 ? times[N - 1] : 0) || 0));
  const gn = Math.max(1, Number((B && B.gn) || 56));
  const frameSize = gn * gn;
  const rMm = Number((B && B.wafer_radius_mm) || 150);
  const edgeExclMm = Number((B && B.edge_exclusion_mm) || 0);
  const signedScale = Boolean(B && B.signed_scale);
  const vmax = Math.max(1e-6, Number((B && B.vmax) || 1));
  const unit = String((B && B.unit) || "");
  const modName = String((B && B.module_name) || "etching");
  const heightPx = Math.max(240, Number(opts.canvasHeightPx || 410));
  rootEl.style.setProperty("--canvas-height", `${heightPx}px`);

  const SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0];
  let speedIdx = 2;
  if (typeof opts.initialSpeed === "number" && Number.isFinite(opts.initialSpeed)) {
    let bestIdx = 2, bestDiff = Infinity;
    for (let i = 0; i < SPEEDS.length; i++) {
      const d = Math.abs(SPEEDS[i] - opts.initialSpeed);
      if (d < bestDiff) { bestDiff = d; bestIdx = i; }
    }
    speedIdx = bestIdx;
  }

  let playing = false;
  let disposed = false;
  let curTime = 0;
  let curIdx = 0;
  let lastRafTs = null;
  let rafId = null;

  const btnPlay = rootEl.querySelector("#btnPlay");
  const btnReset = rootEl.querySelector("#btnReset");
  const btnSlower = rootEl.querySelector("#btnSlower");
  const btnFaster = rootEl.querySelector("#btnFaster");
  const speedLbl = rootEl.querySelector("#speedLbl");
  const scrubber = rootEl.querySelector("#scrubber");
  const timeReadout = rootEl.querySelector("#timeReadout");

  const title2d = rootEl.querySelector("#title2d");
  const title1d = rootEl.querySelector("#title1d");
  const titleCum = rootEl.querySelector("#titleCum");
  const btnGenVideo = rootEl.querySelector("#btnGenVideo");
  const btnExportRadialCsv = rootEl.querySelector("#btnExportRadialCsv");
  const chkRadialCurrentTime = rootEl.querySelector("#chkRadialCurrentTime");
  const lblRadialCurrentTime = rootEl.querySelector("#lblRadialCurrentTime");
  const btnExportCumulativeCsv = rootEl.querySelector("#btnExportCumulativeCsv");
  const chkCumulativeCurrentTime = rootEl.querySelector("#chkCumulativeCurrentTime");
  const lblCumulativeCurrentTime = rootEl.querySelector("#lblCumulativeCurrentTime");
  const chargeShareCard = rootEl.querySelector("#chargeShareCard");
  const chargeShareCanvas = rootEl.querySelector("#chargeShareCanvas");
  const btnExportChargeShareCsv = rootEl.querySelector("#btnExportChargeShareCsv");
  const chkChargeShareCurrentTime = rootEl.querySelector("#chkChargeShareCurrentTime");
  const lblChargeShareCurrentTime = rootEl.querySelector("#lblChargeShareCurrentTime");

  if (title2d && opts.title2d) title2d.textContent = opts.title2d;
  if (title1d && opts.title1d) title1d.textContent = opts.title1d;
  if (titleCum && opts.titleCum) titleCum.textContent = opts.titleCum;
  if (btnGenVideo && opts.videoButtonLabel) btnGenVideo.textContent = opts.videoButtonLabel;
  if (btnExportRadialCsv && opts.radialCsvButtonLabel) btnExportRadialCsv.textContent = opts.radialCsvButtonLabel;
  if (btnExportCumulativeCsv && opts.cumulativeCsvButtonLabel) btnExportCumulativeCsv.textContent = opts.cumulativeCsvButtonLabel;
  if (chkRadialCurrentTime) chkRadialCurrentTime.checked = Boolean(opts.initialRadialCurrentTime);
  if (chkCumulativeCurrentTime) chkCumulativeCurrentTime.checked = Boolean(opts.initialCumulativeCurrentTime);
  if (chkChargeShareCurrentTime) chkChargeShareCurrentTime.checked = Boolean(opts.initialChargeShareCurrentTime);

  const wafer2dCanvas = rootEl.querySelector("#wafer2dCanvas");
  const radial1dCanvas = rootEl.querySelector("#radial1dCanvas");
  const cumulative1dCanvas = rootEl.querySelector("#cumulative1dCanvas");
  const analysisPanels = rootEl.querySelector(".analysis-panels");
  const ctx2d = wafer2dCanvas.getContext("2d");
  const ctx1d = radial1dCanvas.getContext("2d");
  const ctxCum = cumulative1dCanvas.getContext("2d");
  const ctxShare = chargeShareCanvas ? chargeShareCanvas.getContext("2d") : null;

  scrubber.max = String(Math.max(0, N - 1));
  scrubber.value = "0";
  btnPlay.textContent = "Play";
  speedLbl.textContent = `${SPEEDS[speedIdx]}x`;

  function decodeUint8B64(b64) {
    if (!b64) return null;
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function decodeInt8B64(b64) {
    if (!b64) return null;
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Int8Array(bytes.buffer);
  }
  function decodeFloat32B64(b64) {
    if (!b64) return null;
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  const framesU8 = decodeUint8B64(B && B.frames_u8_b64);
  const radialRMm = (B && Array.isArray(B.radial_r_mm)) ? B.radial_r_mm : [];
  const radialBins = radialRMm.length;
  const radialMeanArr = decodeFloat32B64(B && B.radial_mean_b64);
  const radialStdArr = decodeFloat32B64(B && B.radial_std_b64);
  const cumTimes = (B && Array.isArray(B.cumulative_times)) ? B.cumulative_times : [];
  const cumPrimary = (B && Array.isArray(B.cumulative_primary)) ? B.cumulative_primary : [];
  const cumPrimaryStd = (B && Array.isArray(B.cumulative_primary_std)) ? B.cumulative_primary_std : null;
  const cumSecondary = (B && Array.isArray(B.cumulative_secondary)) ? B.cumulative_secondary : null;
  const cumSecAxis = String((B && B.cumulative_secondary_axis) || "left");
  const cumSecUnit = String((B && B.cumulative_secondary_unit) || (B && B.cumulative_unit) || "");
  const cumMinArr = (B && Array.isArray(B.cumulative_min)) ? B.cumulative_min : null;
  const cumMaxArr = (B && Array.isArray(B.cumulative_max)) ? B.cumulative_max : null;
  const chargeShare = (B && B.charge_share && Array.isArray(B.charge_share.times) && B.charge_share.times.length > 0) ? B.charge_share : null;
  if (chargeShareCard) {
    chargeShareCard.style.display = chargeShare ? "flex" : "none";
  }

  let defSampleCount = 0;
  let defX = null, defY = null, defS = null;
  if (B && B.pre_defects) {
    defSampleCount = Number(B.pre_defects.sample_count || 0);
    defX = decodeFloat32B64(B.pre_defects.x_b64);
    defY = decodeFloat32B64(B.pre_defects.y_b64);
    defS = decodeInt8B64(B.pre_defects.state_b64);
  }

  function buildLut(stops) {
    const lut = new Uint8Array(256 * 3);
    for (let k = 0; k < 256; k++) {
      const pos = (k / 255) * (stops.length - 1);
      const lo = Math.min(stops.length - 2, Math.floor(pos));
      const f = pos - lo;
      const c0 = stops[lo], c1 = stops[lo + 1];
      lut[k * 3] = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      lut[k * 3 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      lut[k * 3 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * f);
    }
    return lut;
  }
  const VIRIDIS_LUT = buildLut([
    [68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],
    [31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]
  ]);
  const PLASMA_LUT = buildLut([
    [13,8,135],[75,3,161],[125,3,168],[168,34,150],[203,70,121],
    [229,107,93],[248,148,65],[253,195,40],[240,249,33]
  ]);
  const RDBU_LUT = buildLut([
    [5,48,97],[33,102,172],[67,147,195],[146,197,222],[247,247,247],
    [244,165,130],[214,96,77],[178,24,43],[103,0,31]
  ]);
  const LUT = (B && B.colormap === "plasma") ? PLASMA_LUT : ((B && B.colormap === "rdbu") ? RDBU_LUT : VIRIDIS_LUT);

  const offCanvas = document.createElement("canvas");
  offCanvas.width = gn;
  offCanvas.height = gn;
  const offCtx = offCanvas.getContext("2d");
  const offImg = offCtx.createImageData(gn, gn);
  let lastDecodedIdx = -1;

  function renderFrameOffscreen(idx) {
    if (!framesU8 || idx < 0 || idx >= N) return false;
    if (idx === lastDecodedIdx) return true;
    const off = idx * frameSize;
    if (off + frameSize > framesU8.length) return false;
    const px = offImg.data;
    for (let c = 0; c < frameSize; c++) {
      const li = framesU8[off + c] * 3;
      const po = c * 4;
      px[po] = LUT[li];
      px[po + 1] = LUT[li + 1];
      px[po + 2] = LUT[li + 2];
      px[po + 3] = 242;
    }
    offCtx.putImageData(offImg, 0, 0);
    lastDecodedIdx = idx;
    return true;
  }

  function syncCanvasSize(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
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
    const cxW = 0.5 * (xmin + xmax);
    const cyW = 0.5 * (ymin + ymax);
    const cxP = 0.5 * w;
    const cyP = 0.5 * h;
    return {
      scale,
      toX: function(x) { return cxP + (x - cxW) * scale; },
      toY: function(y) { return cyP - (y - cyW) * scale; }
    };
  }

  function timeToIndex(tVal) {
    if (N <= 1 || tVal <= times[0]) return 0;
    if (tVal >= times[N - 1]) return N - 1;
    let lo = 0, hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (times[mid] <= tVal) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function cumTimeToIndex(tVal) {
    const m = cumTimes.length;
    if (m <= 1 || tVal <= cumTimes[0]) return 0;
    if (tVal >= cumTimes[m - 1]) return m - 1;
    let lo = 0, hi = m - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (cumTimes[mid] <= tVal) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function niceAxisMax(val) {
    if (!Number.isFinite(val) || val <= 0) return 1.0;
    const exp = Math.floor(Math.log10(val));
    const pow10 = Math.pow(10, exp);
    const frac = val / pow10;
    let nf = 10;
    if (frac <= 1.0) nf = 1.0;
    else if (frac <= 1.2) nf = 1.2;
    else if (frac <= 1.5) nf = 1.5;
    else if (frac <= 2.0) nf = 2.0;
    else if (frac <= 2.5) nf = 2.5;
    else if (frac <= 3.0) nf = 3.0;
    else if (frac <= 4.0) nf = 4.0;
    else if (frac <= 5.0) nf = 5.0;
    else if (frac <= 6.0) nf = 6.0;
    else if (frac <= 8.0) nf = 8.0;
    return nf * pow10;
  }

  function formatTickVal(v) {
    const av = Math.abs(v);
    if (av < 1e-12) return "0";
    if (av >= 100) return v.toFixed(0);
    if (av >= 10) return v.toFixed(1);
    if (av >= 0.05) return v.toFixed(2);
    return v.toExponential(1);
  }

  function drawTooltipBox(ctx, canvasW, canvasH, anchorX, anchorY, tipLines, dpr) {
    const padX = 8 * dpr, padY = 6 * dpr, lineH = 15 * dpr;
    ctx.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    let maxW = 0;
    for (let i = 0; i < tipLines.length; i++) maxW = Math.max(maxW, ctx.measureText(tipLines[i]).width);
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
    ctx.textAlign = "left";
    for (let i = 0; i < tipLines.length; i++) {
      ctx.fillText(tipLines[i], bx + padX, by + padY + (i + 0.8) * lineH - 2 * dpr);
    }
  }

  let hover2d = null;
  let hover1d = null;
  let hoverCum = null;
  let hoverShare = null;

  function draw2D(idx, tVal) {
    const { w, h, dpr } = syncCanvasSize(wafer2dCanvas);
    ctx2d.clearRect(0, 0, w, h);
    ctx2d.fillStyle = "#050608";
    ctx2d.fillRect(0, 0, w, h);

    const cbMarginR = 76 * dpr;
    const plotW = Math.max(120 * dpr, w - cbMarginR);
    const vp = makeViewport(plotW, h, -rMm * 1.12, rMm * 1.12, -rMm * 1.12, rMm * 1.12, 16 * dpr);
    const ox = vp.toX(0), oy = vp.toY(0), rPx = rMm * vp.scale;

    ctx2d.strokeStyle = "rgba(120, 135, 155, 0.16)";
    ctx2d.lineWidth = 1;
    ctx2d.fillStyle = "rgba(160, 175, 195, 0.45)";
    ctx2d.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const ticks = [-100, -50, 0, 50, 100];
    for (let ti = 0; ti < ticks.length; ti++) {
      const g = ticks[ti];
      if (Math.abs(g) <= rMm) {
        const px = vp.toX(g);
        ctx2d.beginPath();
        ctx2d.moveTo(px, vp.toY(-rMm * 1.05));
        ctx2d.lineTo(px, vp.toY(rMm * 1.05));
        ctx2d.stroke();
        ctx2d.fillText(String(g), px - 10 * dpr, vp.toY(-rMm * 1.06) + 9 * dpr);
        const py = vp.toY(g);
        ctx2d.beginPath();
        ctx2d.moveTo(vp.toX(-rMm * 1.05), py);
        ctx2d.lineTo(vp.toX(rMm * 1.05), py);
        ctx2d.stroke();
        ctx2d.fillText(String(g), vp.toX(-rMm * 1.09), py + 3 * dpr);
      }
    }

    ctx2d.beginPath();
    ctx2d.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctx2d.fillStyle = "#23252a";
    ctx2d.fill();

    const hasFrame = renderFrameOffscreen(idx);
    if (hasFrame) {
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.arc(ox, oy, rPx, 0, 2 * Math.PI);
      ctx2d.clip();
      ctx2d.imageSmoothingEnabled = true;
      ctx2d.drawImage(offCanvas, ox - rPx, oy - rPx, 2 * rPx, 2 * rPx);
      ctx2d.restore();
    }

    if (defX && defY && defS && defSampleCount > 0 && idx < N) {
      const dOff = idx * defSampleCount;
      const dotR = Math.max(1.5, 2.0 * dpr);
      for (let p = 0; p < defSampleCount; p++) {
        const st = defS[dOff + p];
        if (st >= 2) continue;
        ctx2d.beginPath();
        ctx2d.arc(vp.toX(defX[dOff + p]), vp.toY(defY[dOff + p]), dotR, 0, 2 * Math.PI);
        ctx2d.fillStyle = (st === 0) ? "#ff5252" : "#4ce8ff";
        ctx2d.fill();
      }
    }

    if (edgeExclMm > 0 && edgeExclMm < rMm) {
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.arc(ox, oy, (rMm - edgeExclMm) * vp.scale, 0, 2 * Math.PI);
      ctx2d.setLineDash([5 * dpr, 4 * dpr]);
      ctx2d.strokeStyle = "rgba(220, 228, 240, 0.55)";
      ctx2d.lineWidth = 1.2 * dpr;
      ctx2d.stroke();
      ctx2d.restore();
    }

    // 50 mm and 100 mm concentric reference rings (matching Moving Pattern style)
    const refRings = [50, 100];
    ctx2d.save();
    ctx2d.setLineDash([4 * dpr, 4 * dpr]);
    ctx2d.strokeStyle = "rgba(220, 232, 245, 0.30)";
    ctx2d.lineWidth = 1.0 * dpr;
    for (let ri = 0; ri < refRings.length; ri++) {
      if (refRings[ri] < rMm) {
        ctx2d.beginPath();
        ctx2d.arc(ox, oy, refRings[ri] * vp.scale, 0, 2 * Math.PI);
        ctx2d.stroke();
      }
    }
    ctx2d.restore();

    ctx2d.beginPath();
    ctx2d.arc(ox, oy, rPx, 0, 2 * Math.PI);
    ctx2d.strokeStyle = "#adb5bd";
    ctx2d.lineWidth = 1.8 * dpr;
    ctx2d.stroke();

    const nx = (B.nozzle_x_mm && idx < B.nozzle_x_mm.length) ? B.nozzle_x_mm[idx] : null;
    const ny = (B.nozzle_y_mm && idx < B.nozzle_y_mm.length) ? B.nozzle_y_mm[idx] : null;
    if (nx !== null && ny !== null) {
      ctx2d.beginPath();
      ctx2d.arc(vp.toX(Number(nx)), vp.toY(Number(ny)), 5.5 * dpr, 0, 2 * Math.PI);
      ctx2d.fillStyle = "#ff9500";
      ctx2d.fill();
      ctx2d.strokeStyle = "#ffffff";
      ctx2d.lineWidth = 1.5 * dpr;
      ctx2d.stroke();
    }

    // Colorbar
    const cbX = plotW + 10 * dpr;
    const cbW = 14 * dpr;
    const cbTop = 44 * dpr;
    const cbBot = h - 24 * dpr;
    const cbH = Math.max(40 * dpr, cbBot - cbTop);
    const steps = 64;
    for (let si = 0; si < steps; si++) {
      const frac = 1.0 - (si / (steps - 1));
      const li = Math.min(255, Math.max(0, Math.round(frac * 255))) * 3;
      ctx2d.fillStyle = `rgb(${LUT[li]},${LUT[li+1]},${LUT[li+2]})`;
      const y0 = cbTop + (si / steps) * cbH;
      const y1 = cbTop + ((si + 1) / steps) * cbH;
      ctx2d.fillRect(cbX, y0, cbW, Math.ceil(y1 - y0));
    }
    ctx2d.strokeStyle = "#3a4250";
    ctx2d.lineWidth = 1 * dpr;
    ctx2d.strokeRect(cbX, cbTop, cbW, cbH);

    ctx2d.fillStyle = "#c5ced8";
    ctx2d.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx2d.fillText(unit, cbX, cbTop - 6 * dpr);
    const vmin = signedScale ? -vmax : 0;
    for (let ti = 0; ti <= 4; ti++) {
      const frac = ti / 4;
      const val = vmax - frac * (vmax - vmin);
      const ty = cbTop + frac * cbH;
      const lbl = signedScale ? `${val >= 0 ? "+" : ""}${formatTickVal(val)}` : formatTickVal(val);
      ctx2d.fillText(lbl, cbX + cbW + 5 * dpr, ty + 3 * dpr);
    }

    // HUD
    const rpmVal = (B.rpm && idx < B.rpm.length) ? Number(B.rpm[idx]) : 0;
    const mVal = (B.frame_mean && idx < B.frame_mean.length) ? Number(B.frame_mean[idx]) : 0;
    const minVal = (B.frame_min && idx < B.frame_min.length) ? Number(B.frame_min[idx]) : 0;
    const maxVal = (B.frame_max && idx < B.frame_max.length) ? Number(B.frame_max[idx]) : 0;
    const extVal = (B.frame_metric_extra && idx < B.frame_metric_extra.length) ? Number(B.frame_metric_extra[idx]) : 0;
    let hudLines;
    if (modName === "etching") {
      hudLines = [
        `Time: ${tVal.toFixed(2)}s | ${Math.round(rpmVal)} RPM`,
        `Mean: ${formatTickVal(mVal)} ${unit}`,
        `Max: ${formatTickVal(maxVal)} ${unit}`,
        `U%: ${extVal.toFixed(2)}%`
      ];
    } else if (modName === "pre") {
      hudLines = [
        `Time: ${tVal.toFixed(2)}s | ${Math.round(rpmVal)} RPM`,
        `PRE%: ${extVal.toFixed(2)}%`,
        `Mean Dose: ${formatTickVal(mVal)} ${unit}`,
        `Max Dose: ${formatTickVal(maxVal)} ${unit}`
      ];
    } else {
      hudLines = [
        `Time: ${tVal.toFixed(2)}s | ${Math.round(rpmVal)} RPM`,
        `Mean V: ${mVal >= 0 ? "+" : ""}${formatTickVal(mVal)} V`,
        `Range: [${formatTickVal(minVal)}, ${formatTickVal(maxVal)}] V`,
        `Max |V|: ${formatTickVal(extVal)} V`
      ];
    }
    ctx2d.font = `${Math.round(12 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx2d.fillStyle = "#eef4fa";
    for (let li = 0; li < hudLines.length; li++) {
      ctx2d.fillText(hudLines[li], 12 * dpr, (20 + li * 16) * dpr);
    }

    if (hasFrame && hover2d !== null) {
      const hx = (hover2d.x - ox) / vp.scale;
      const hy = (oy - hover2d.y) / vp.scale;
      if (hx * hx + hy * hy <= rMm * rMm) {
        const col = Math.min(gn - 1, Math.max(0, Math.floor(((hx + rMm) / (2 * rMm)) * gn)));
        const row = Math.min(gn - 1, Math.max(0, Math.floor(((rMm - hy) / (2 * rMm)) * gn)));
        const q = framesU8[idx * frameSize + row * gn + col];
        const est = signedScale ? (((q - 127.5) / 127.5) * vmax) : ((q / 255.0) * vmax);
        const valLbl = signedScale ? `${est >= 0 ? "+" : ""}${formatTickVal(est)} ${unit}` : `${formatTickVal(est)} ${unit}`;
        drawTooltipBox(ctx2d, w, h, hover2d.x, hover2d.y, [
          `x: ${hx.toFixed(1)} mm`,
          `y: ${hy.toFixed(1)} mm`,
          `val: ${valLbl}`
        ], dpr);
      }
    }
  }

  function drawRadial1D(idx, tVal) {
    const { w, h, dpr } = syncCanvasSize(radial1dCanvas);
    ctx1d.clearRect(0, 0, w, h);
    ctx1d.fillStyle = "#050608";
    ctx1d.fillRect(0, 0, w, h);

    const hasRadial = (idx >= 0 && idx < N && radialMeanArr && radialStdArr && radialBins > 0);
    if (!hasRadial) return;

    const padL = 62 * dpr, padR = 20 * dpr, padT = 36 * dpr, padB = 44 * dpr;
    const plotW = Math.max(40 * dpr, w - padL - padR);
    const plotH = Math.max(40 * dpr, h - padT - padB);

    const off = idx * radialBins;
    const xs = [], means = [], stds = [];
    let fMin = signedScale ? 0 : 0;
    let fMax = signedScale ? 0 : 0;
    for (let b = 0; b < radialBins; b++) {
      const m = radialMeanArr[off + b];
      const sd = radialStdArr[off + b];
      if (Number.isFinite(m)) {
        const sSafe = Number.isFinite(sd) ? sd : 0;
        xs.push(Number(radialRMm[b]));
        means.push(m);
        stds.push(sSafe);
        if (m + sSafe > fMax) fMax = m + sSafe;
        if (m - sSafe < fMin) fMin = m - sSafe;
      }
    }

    let yMin, yMax;
    if (signedScale) {
      const absM = niceAxisMax(Math.max(1e-3, Math.abs(fMax), Math.abs(fMin), Math.abs(Number(B.radial_y_max || 0)) * 0.1) * 1.1);
      yMin = -absM;
      yMax = absM;
    } else {
      yMin = 0;
      yMax = niceAxisMax(Math.max(1e-6, fMax * 1.12, Number(B.radial_y_max || 0) * 0.08));
    }

    const xMax = Math.max(10.0, rMm);
    const toPxX = function(rv) { return padL + (rv / xMax) * plotW; };
    const toPxY = function(yv) {
      const cl = Math.max(yMin, Math.min(yMax, yv));
      return padT + plotH - ((cl - yMin) / Math.max(1e-12, yMax - yMin)) * plotH;
    };

    ctx1d.strokeStyle = "rgba(120, 135, 155, 0.18)";
    ctx1d.lineWidth = 1 * dpr;
    ctx1d.fillStyle = "#9aa6b4";
    ctx1d.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;

    for (let yi = 0; yi <= 4; yi++) {
      const yv = yMin + ((yMax - yMin) * yi) / 4;
      const py = toPxY(yv);
      ctx1d.beginPath();
      ctx1d.moveTo(padL, py);
      ctx1d.lineTo(padL + plotW, py);
      ctx1d.stroke();
      ctx1d.textAlign = "right";
      ctx1d.fillText(formatTickVal(yv), padL - 6 * dpr, py + 3 * dpr);
    }

    ctx1d.textAlign = "center";
    for (let xi = 0; xi <= 5; xi++) {
      const xv = (xMax * xi) / 5;
      const px = toPxX(xv);
      ctx1d.beginPath();
      ctx1d.moveTo(px, padT);
      ctx1d.lineTo(px, padT + plotH);
      ctx1d.stroke();
      ctx1d.fillText(String(Math.round(xv)), px, padT + plotH + 15 * dpr);
    }

    ctx1d.strokeStyle = "#3a4250";
    ctx1d.lineWidth = 1.2 * dpr;
    ctx1d.strokeRect(padL, padT, plotW, plotH);

    if (signedScale) {
      const y0 = toPxY(0);
      ctx1d.save();
      ctx1d.strokeStyle = "rgba(255, 255, 255, 0.25)";
      ctx1d.setLineDash([4 * dpr, 4 * dpr]);
      ctx1d.beginPath();
      ctx1d.moveTo(padL, y0);
      ctx1d.lineTo(padL + plotW, y0);
      ctx1d.stroke();
      ctx1d.restore();
    }

    ctx1d.fillStyle = "#c5ced8";
    ctx1d.font = `${Math.round(11 * dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx1d.fillText("Radius (mm)", padL + plotW * 0.5, h - 8 * dpr);
    ctx1d.save();
    ctx1d.translate(15 * dpr, padT + plotH * 0.5);
    ctx1d.rotate(-Math.PI * 0.5);
    ctx1d.fillText(opts.yLabel1d || `Value (${unit})`, 0, 0);
    ctx1d.restore();
    ctx1d.textAlign = "left";

    if (xs.length > 0) {
      ctx1d.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = toPxX(xs[i]), py = toPxY(means[i] + stds[i]);
        if (i === 0) ctx1d.moveTo(px, py); else ctx1d.lineTo(px, py);
      }
      for (let i = xs.length - 1; i >= 0; i--) {
        const lowV = signedScale ? (means[i] - stds[i]) : Math.max(0, means[i] - stds[i]);
        ctx1d.lineTo(toPxX(xs[i]), toPxY(lowV));
      }
      ctx1d.closePath();
      ctx1d.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctx1d.fill();

      ctx1d.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = toPxX(xs[i]), py = toPxY(means[i]);
        if (i === 0) ctx1d.moveTo(px, py); else ctx1d.lineTo(px, py);
      }
      ctx1d.strokeStyle = "#4ce8ff";
      ctx1d.lineWidth = 2.2 * dpr;
      ctx1d.stroke();

      ctx1d.fillStyle = "#4ce8ff";
      for (let i = 0; i < xs.length; i++) {
        ctx1d.beginPath();
        ctx1d.arc(toPxX(xs[i]), toPxY(means[i]), 2.2 * dpr, 0, 2 * Math.PI);
        ctx1d.fill();
      }
    }

    ctx1d.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx1d.fillStyle = "#eef4fa";
    ctx1d.fillText(`t = ${tVal.toFixed(2)}s`, padL + 8 * dpr, padT + 16 * dpr);
    ctx1d.fillStyle = "rgba(76, 232, 255, 0.25)";
    ctx1d.fillRect(padL + 8 * dpr, padT + 25 * dpr, 14 * dpr, 9 * dpr);
    ctx1d.fillStyle = "#c5ced8";
    ctx1d.fillText("±1 Std Dev", padL + 27 * dpr, padT + 33 * dpr);
    ctx1d.strokeStyle = "#4ce8ff";
    ctx1d.lineWidth = 2 * dpr;
    ctx1d.beginPath();
    ctx1d.moveTo(padL + 8 * dpr, padT + 46 * dpr);
    ctx1d.lineTo(padL + 22 * dpr, padT + 46 * dpr);
    ctx1d.stroke();
    ctx1d.fillText("Radial Mean", padL + 27 * dpr, padT + 50 * dpr);

    // Edge Exclusion vertical dashed line
    if (Number.isFinite(edgeExclMm) && edgeExclMm > 0 && edgeExclMm < xMax) {
      const rValidMax = xMax - edgeExclMm;
      const xEePx = toPxX(rValidMax);
      ctx1d.save();
      ctx1d.strokeStyle = "rgba(255, 203, 107, 0.8)";
      ctx1d.lineWidth = 1.4 * dpr;
      ctx1d.setLineDash([5 * dpr, 4 * dpr]);
      ctx1d.beginPath();
      ctx1d.moveTo(xEePx, padT);
      ctx1d.lineTo(xEePx, padT + plotH);
      ctx1d.stroke();
      ctx1d.setLineDash([]);
      const eeLbl = `EE (${rValidMax.toFixed(0)}mm)`;
      ctx1d.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const eeW = ctx1d.measureText(eeLbl).width + 6 * dpr;
      const eeX = Math.max(padL + 4 * dpr, xEePx - eeW - 4 * dpr);
      ctx1d.fillStyle = "rgba(5, 6, 8, 0.82)";
      ctx1d.fillRect(eeX, padT + 4 * dpr, eeW, 14 * dpr);
      ctx1d.fillStyle = "#ffcb6b";
      ctx1d.textAlign = "left";
      ctx1d.fillText(eeLbl, eeX + 3 * dpr, padT + 14.5 * dpr);
      ctx1d.restore();
    }

    if (
      hover1d !== null && xs.length > 0 &&
      hover1d.x >= padL && hover1d.x <= padL + plotW &&
      hover1d.y >= padT && hover1d.y <= padT + plotH
    ) {
      const rH = ((hover1d.x - padL) / plotW) * xMax;
      let bi = 0, bd = Infinity;
      for (let i = 0; i < xs.length; i++) {
        const d = Math.abs(xs[i] - rH);
        if (d < bd) { bd = d; bi = i; }
      }
      const px = toPxX(xs[bi]), py = toPxY(means[bi]);
      ctx1d.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx1d.lineWidth = 1 * dpr;
      ctx1d.beginPath();
      ctx1d.moveTo(px, padT);
      ctx1d.lineTo(px, padT + plotH);
      ctx1d.stroke();
      ctx1d.beginPath();
      ctx1d.arc(px, py, 4.5 * dpr, 0, 2 * Math.PI);
      ctx1d.fillStyle = "#ffe600";
      ctx1d.fill();
      drawTooltipBox(ctx1d, w, h, px, py, [
        `r: ${xs[bi].toFixed(1)} mm`,
        `Mean: ${formatTickVal(means[bi])} ${unit}`,
        `Std: ±${formatTickVal(stds[bi])} ${unit}`
      ], dpr);
    }
  }

  function drawCumulative1D(tVal) {
    const { w, h, dpr } = syncCanvasSize(cumulative1dCanvas);
    ctxCum.clearRect(0, 0, w, h);
    ctxCum.fillStyle = "#050608";
    ctxCum.fillRect(0, 0, w, h);
    if (cumTimes.length === 0 || cumPrimary.length === 0) return;

    const hasRightSec = Boolean(cumSecondary && cumSecondary.length === cumTimes.length && cumSecAxis === "right");
    const hasLeftSec = Boolean(cumSecondary && cumSecondary.length === cumTimes.length && cumSecAxis !== "right");
    const hasStd = Boolean(cumPrimaryStd && cumPrimaryStd.length === cumTimes.length);
    const hasMinMax = Boolean(cumMinArr && cumMaxArr && cumMinArr.length === cumTimes.length && cumMaxArr.length === cumTimes.length);

    const padL = 62 * dpr, padR = (hasRightSec ? 58 : 24) * dpr, padT = 32 * dpr, padB = 42 * dpr;
    const plotW = Math.max(60 * dpr, w - padL - padR);
    const plotH = Math.max(40 * dpr, h - padT - padB);
    const tMax = Math.max(0.1, totalDur, Number(cumTimes[cumTimes.length - 1] || 0));

    let vMin = 0, vMax = 0;
    for (let i = 0; i < cumPrimary.length; i++) {
      const v = Number(cumPrimary[i]);
      const sd = hasStd ? Number(cumPrimaryStd[i] || 0) : 0;
      if (v + sd > vMax) vMax = v + sd;
      if (v - sd < vMin) vMin = v - sd;
    }
    if (hasLeftSec) {
      for (let i = 0; i < cumSecondary.length; i++) {
        const v = Number(cumSecondary[i]);
        if (v > vMax) vMax = v;
        if (v < vMin) vMin = v;
      }
    }
    if (hasMinMax) {
      for (let i = 0; i < cumTimes.length; i++) {
        const mn = Number(cumMinArr[i]);
        const mx = Number(cumMaxArr[i]);
        if (mx > vMax) vMax = mx;
        if (mn < vMin) vMin = mn;
      }
    }

    let yMin, yMax;
    if (signedScale) {
      const am = niceAxisMax(Math.max(1e-3, Math.abs(vMax), Math.abs(vMin)) * 1.12);
      yMin = -am;
      yMax = am;
    } else {
      yMin = 0;
      yMax = niceAxisMax(Math.max(1e-6, vMax * 1.12));
    }

    let rMin = 0, rMax = 100;
    if (hasRightSec && cumSecondary) {
      let minSec = 0;
      for (let i = 0; i < cumSecondary.length; i++) {
        const sv = Number(cumSecondary[i]);
        if (Number.isFinite(sv) && sv < minSec) minSec = sv;
      }
      if (minSec < 0) {
        rMin = -niceAxisMax(Math.abs(minSec) * 1.1);
      }
    }

    const toPxX = function(tv) { return padL + (Math.max(0, Math.min(tMax, tv)) / tMax) * plotW; };
    const toPxY = function(yv) {
      const cl = Math.max(yMin, Math.min(yMax, yv));
      return padT + plotH - ((cl - yMin) / Math.max(1e-12, yMax - yMin)) * plotH;
    };
    const toPxYRight = function(pct) {
      const clR = Math.max(rMin, Math.min(rMax, pct));
      return padT + plotH - ((clR - rMin) / Math.max(1e-12, rMax - rMin)) * plotH;
    };

    ctxCum.strokeStyle = "rgba(120, 135, 155, 0.18)";
    ctxCum.lineWidth = 1 * dpr;
    ctxCum.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;

    for (let yi = 0; yi <= 4; yi++) {
      const yv = yMin + ((yMax - yMin) * yi) / 4;
      const py = toPxY(yv);
      ctxCum.beginPath();
      ctxCum.moveTo(padL, py);
      ctxCum.lineTo(padL + plotW, py);
      ctxCum.stroke();
      ctxCum.textAlign = "right";
      ctxCum.fillStyle = hasRightSec ? "#4ce8ff" : "#9aa6b4";
      ctxCum.fillText(formatTickVal(yv), padL - 6 * dpr, py + 3 * dpr);
      if (hasRightSec) {
        ctxCum.textAlign = "left";
        ctxCum.fillStyle = "#34d399";
        ctxCum.fillText(`${Math.round(rMin + ((rMax - rMin) * yi) / 4)}%`, padL + plotW + 6 * dpr, py + 3 * dpr);
      }
    }

    ctxCum.textAlign = "center";
    ctxCum.fillStyle = "#9aa6b4";
    for (let xi = 0; xi <= 5; xi++) {
      const tv = (tMax * xi) / 5;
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

    if (signedScale) {
      const y0 = toPxY(0);
      ctxCum.save();
      ctxCum.strokeStyle = "rgba(255, 255, 255, 0.25)";
      ctxCum.setLineDash([4 * dpr, 4 * dpr]);
      ctxCum.beginPath();
      ctxCum.moveTo(padL, y0);
      ctxCum.lineTo(padL + plotW, y0);
      ctxCum.stroke();
      ctxCum.restore();
    }

    ctxCum.fillStyle = "#c5ced8";
    ctxCum.font = `${Math.round(11 * dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctxCum.fillText("Time (s)", padL + plotW * 0.5, h - 8 * dpr);
    ctxCum.save();
    ctxCum.translate(15 * dpr, padT + plotH * 0.5);
    ctxCum.rotate(-Math.PI * 0.5);
    ctxCum.fillStyle = hasRightSec ? "#4ce8ff" : "#c5ced8";
    ctxCum.fillText(String(B.cumulative_primary_label || "Value"), 0, 0);
    ctxCum.restore();
    if (hasRightSec) {
      ctxCum.save();
      ctxCum.translate(w - 13 * dpr, padT + plotH * 0.5);
      ctxCum.rotate(Math.PI * 0.5);
      ctxCum.fillStyle = "#34d399";
      ctxCum.fillText(String(B.cumulative_secondary_label || "%"), 0, 0);
      ctxCum.restore();
    }
    ctxCum.textAlign = "left";

    // Min/Max envelope (Charging)
    if (hasMinMax) {
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i])), py = toPxY(Number(cumMaxArr[i]));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      for (let i = cumTimes.length - 1; i >= 0; i--) {
        ctxCum.lineTo(toPxX(Number(cumTimes[i])), toPxY(Number(cumMinArr[i])));
      }
      ctxCum.closePath();
      ctxCum.fillStyle = "rgba(255, 203, 107, 0.08)";
      ctxCum.fill();

      ctxCum.save();
      ctxCum.setLineDash([4 * dpr, 3 * dpr]);
      ctxCum.lineWidth = 1.4 * dpr;
      ctxCum.strokeStyle = "#ffcb6b";
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i])), py = toPxY(Number(cumMaxArr[i]));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      ctxCum.stroke();

      ctxCum.strokeStyle = "#ff6b6b";
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i])), py = toPxY(Number(cumMinArr[i]));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      ctxCum.stroke();
      ctxCum.restore();
    }

    // +-1 Std Dev shaded band
    if (hasStd) {
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i]));
        const py = toPxY(Number(cumPrimary[i]) + Number(cumPrimaryStd[i] || 0));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      for (let i = cumTimes.length - 1; i >= 0; i--) {
        const lowV = signedScale
          ? (Number(cumPrimary[i]) - Number(cumPrimaryStd[i] || 0))
          : Math.max(0.0, Number(cumPrimary[i]) - Number(cumPrimaryStd[i] || 0));
        ctxCum.lineTo(toPxX(Number(cumTimes[i])), toPxY(lowV));
      }
      ctxCum.closePath();
      ctxCum.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctxCum.fill();
    }

    // Secondary curve
    if (hasRightSec) {
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i])), py = toPxYRight(Number(cumSecondary[i]));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      ctxCum.strokeStyle = "#34d399";
      ctxCum.lineWidth = 1.9 * dpr;
      ctxCum.stroke();
    } else if (hasLeftSec) {
      ctxCum.beginPath();
      for (let i = 0; i < cumTimes.length; i++) {
        const px = toPxX(Number(cumTimes[i])), py = toPxY(Number(cumSecondary[i]));
        if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
      }
      ctxCum.strokeStyle = "#ffcb6b";
      ctxCum.lineWidth = 1.8 * dpr;
      ctxCum.stroke();
    }

    // Primary curve
    ctxCum.beginPath();
    for (let i = 0; i < cumTimes.length; i++) {
      const px = toPxX(Number(cumTimes[i])), py = toPxY(Number(cumPrimary[i]));
      if (i === 0) ctxCum.moveTo(px, py); else ctxCum.lineTo(px, py);
    }
    ctxCum.strokeStyle = "#4ce8ff";
    ctxCum.lineWidth = 2.2 * dpr;
    ctxCum.stroke();

    // Synced vertical playhead
    const cIdx = cumTimeToIndex(tVal);
    const curX = toPxX(tVal);
    ctxCum.save();
    ctxCum.strokeStyle = "rgba(76, 232, 255, 0.72)";
    ctxCum.lineWidth = 1.4 * dpr;
    ctxCum.setLineDash([4 * dpr, 3 * dpr]);
    ctxCum.beginPath();
    ctxCum.moveTo(curX, padT);
    ctxCum.lineTo(curX, padT + plotH);
    ctxCum.stroke();
    ctxCum.restore();

    const curV1 = Number(cumPrimary[cIdx] || 0);
    ctxCum.beginPath();
    ctxCum.arc(curX, toPxY(curV1), 4.2 * dpr, 0, 2 * Math.PI);
    ctxCum.fillStyle = "#4ce8ff";
    ctxCum.fill();
    let hudStr = `t = ${tVal.toFixed(2)}s | ${B.cumulative_primary_label}: ${formatTickVal(curV1)} ${B.cumulative_unit}`;
    if (hasRightSec && cIdx < cumSecondary.length) {
      const curV2 = Number(cumSecondary[cIdx] || 0);
      ctxCum.beginPath();
      ctxCum.arc(curX, toPxYRight(curV2), 4.0 * dpr, 0, 2 * Math.PI);
      ctxCum.fillStyle = "#34d399";
      ctxCum.fill();
      hudStr += ` | ${B.cumulative_secondary_label}: ${curV2.toFixed(2)}${cumSecUnit}`;
    } else if (hasLeftSec && cIdx < cumSecondary.length) {
      const curV2 = Number(cumSecondary[cIdx] || 0);
      ctxCum.beginPath();
      ctxCum.arc(curX, toPxY(curV2), 4.0 * dpr, 0, 2 * Math.PI);
      ctxCum.fillStyle = "#ffcb6b";
      ctxCum.fill();
      hudStr += ` | ${B.cumulative_secondary_label}: ${formatTickVal(curV2)} ${cumSecUnit}`;
    }
    if (hasMinMax && cIdx < cumMinArr.length) {
      hudStr += ` | [Min: ${formatTickVal(Number(cumMinArr[cIdx]))}, Max: ${formatTickVal(Number(cumMaxArr[cIdx]))}] V`;
    }

    ctxCum.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxCum.fillStyle = "#eef4fa";
    ctxCum.fillText(hudStr, padL + 8 * dpr, padT + 16 * dpr);

    if (
      hoverCum !== null &&
      hoverCum.x >= padL && hoverCum.x <= padL + plotW &&
      hoverCum.y >= padT && hoverCum.y <= padT + plotH
    ) {
      const tH = ((hoverCum.x - padL) / plotW) * tMax;
      const hi = cumTimeToIndex(tH);
      const tx = toPxX(Number(cumTimes[hi]));
      const ty = toPxY(Number(cumPrimary[hi]));
      ctxCum.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctxCum.lineWidth = 1 * dpr;
      ctxCum.beginPath();
      ctxCum.moveTo(tx, padT);
      ctxCum.lineTo(tx, padT + plotH);
      ctxCum.stroke();
      const stdStr = hasStd ? ` ±${formatTickVal(Number(cumPrimaryStd[hi] || 0))}` : "";
      const lines = [
        `t: ${Number(cumTimes[hi]).toFixed(2)} s`,
        `${B.cumulative_primary_label}: ${formatTickVal(Number(cumPrimary[hi]))}${stdStr} ${B.cumulative_unit}`
      ];
      if (hasRightSec && hi < cumSecondary.length) {
        lines.push(`${B.cumulative_secondary_label}: ${Number(cumSecondary[hi]).toFixed(2)}${cumSecUnit}`);
      } else if (hasLeftSec && hi < cumSecondary.length) {
        lines.push(`${B.cumulative_secondary_label}: ${formatTickVal(Number(cumSecondary[hi]))} ${cumSecUnit}`);
      }
      if (hasMinMax && hi < cumMinArr.length) {
        lines.push(`Max: ${formatTickVal(Number(cumMaxArr[hi]))} V | Min: ${formatTickVal(Number(cumMinArr[hi]))} V`);
      }
      drawTooltipBox(ctxCum, w, h, tx, ty, lines, dpr);
    }
  }

  function drawChargeShare(tVal) {
    if (!chargeShare || !chargeShareCanvas || !ctxShare) return;
    const { w, h, dpr } = syncCanvasSize(chargeShareCanvas);
    ctxShare.clearRect(0, 0, w, h);
    ctxShare.fillStyle = "#050608";
    ctxShare.fillRect(0, 0, w, h);

    const sTimes = chargeShare.times;
    const sSurf = chargeShare.surface_pct;
    const sLiq = chargeShare.liquid_pct;
    if (!sTimes || sTimes.length === 0) return;

    const padL = 62 * dpr, padR = 24 * dpr, padT = 32 * dpr, padB = 42 * dpr;
    const plotW = Math.max(60 * dpr, w - padL - padR);
    const plotH = Math.max(40 * dpr, h - padT - padB);
    const tMax = Math.max(0.1, totalDur, Number(sTimes[sTimes.length - 1] || 0));
    const toPxX = function(tv) { return padL + (Math.max(0, Math.min(tMax, tv)) / tMax) * plotW; };
    const toPxY = function(pct) { return padT + plotH - (Math.max(0, Math.min(100, pct)) / 100.0) * plotH; };

    ctxShare.strokeStyle = "rgba(120, 135, 155, 0.18)";
    ctxShare.lineWidth = 1 * dpr;
    ctxShare.fillStyle = "#9aa6b4";
    ctxShare.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (let yi = 0; yi <= 4; yi++) {
      const pct = yi * 25;
      const py = toPxY(pct);
      ctxShare.beginPath();
      ctxShare.moveTo(padL, py);
      ctxShare.lineTo(padL + plotW, py);
      ctxShare.stroke();
      ctxShare.textAlign = "right";
      ctxShare.fillText(`${pct}%`, padL - 6 * dpr, py + 3 * dpr);
    }
    ctxShare.textAlign = "center";
    for (let xi = 0; xi <= 5; xi++) {
      const tv = (tMax * xi) / 5;
      const px = toPxX(tv);
      ctxShare.beginPath();
      ctxShare.moveTo(px, padT);
      ctxShare.lineTo(px, padT + plotH);
      ctxShare.stroke();
      ctxShare.fillText(`${tv.toFixed(1)}s`, px, padT + plotH + 15 * dpr);
    }
    ctxShare.strokeStyle = "#3a4250";
    ctxShare.lineWidth = 1.2 * dpr;
    ctxShare.strokeRect(padL, padT, plotW, plotH);

    ctxShare.fillStyle = "#c5ced8";
    ctxShare.font = `${Math.round(11 * dpr)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctxShare.fillText("Time (s)", padL + plotW * 0.5, h - 8 * dpr);
    ctxShare.save();
    ctxShare.translate(15 * dpr, padT + plotH * 0.5);
    ctxShare.rotate(-Math.PI * 0.5);
    ctxShare.fillText("Charge Share (%)", 0, 0);
    ctxShare.restore();
    ctxShare.textAlign = "left";

    // Liquid charge share (cyan)
    ctxShare.beginPath();
    for (let i = 0; i < sTimes.length; i++) {
      const px = toPxX(Number(sTimes[i])), py = toPxY(Number(sLiq[i]));
      if (i === 0) ctxShare.moveTo(px, py); else ctxShare.lineTo(px, py);
    }
    ctxShare.strokeStyle = "#38bdf8";
    ctxShare.lineWidth = 2.0 * dpr;
    ctxShare.stroke();

    // Surface charge share (violet)
    ctxShare.beginPath();
    for (let i = 0; i < sTimes.length; i++) {
      const px = toPxX(Number(sTimes[i])), py = toPxY(Number(sSurf[i]));
      if (i === 0) ctxShare.moveTo(px, py); else ctxShare.lineTo(px, py);
    }
    ctxShare.strokeStyle = "#a78bfa";
    ctxShare.lineWidth = 2.2 * dpr;
    ctxShare.stroke();

    function lookupShareIdx(tv) {
      if (sTimes.length <= 1 || tv <= sTimes[0]) return 0;
      if (tv >= sTimes[sTimes.length - 1]) return sTimes.length - 1;
      let lo = 0, hi = sTimes.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (sTimes[mid] <= tv) lo = mid; else hi = mid - 1;
      }
      return lo;
    }

    const si = lookupShareIdx(tVal);
    const curX = toPxX(tVal);
    ctxShare.save();
    ctxShare.strokeStyle = "rgba(76, 232, 255, 0.72)";
    ctxShare.lineWidth = 1.4 * dpr;
    ctxShare.setLineDash([4 * dpr, 3 * dpr]);
    ctxShare.beginPath();
    ctxShare.moveTo(curX, padT);
    ctxShare.lineTo(curX, padT + plotH);
    ctxShare.stroke();
    ctxShare.restore();

    const curS = Number(sSurf[si] || 0);
    const curL = Number(sLiq[si] || 0);
    ctxShare.beginPath();
    ctxShare.arc(curX, toPxY(curS), 4.2 * dpr, 0, 2 * Math.PI);
    ctxShare.fillStyle = "#a78bfa";
    ctxShare.fill();
    ctxShare.beginPath();
    ctxShare.arc(curX, toPxY(curL), 4.0 * dpr, 0, 2 * Math.PI);
    ctxShare.fillStyle = "#38bdf8";
    ctxShare.fill();

    ctxShare.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctxShare.fillStyle = "#eef4fa";
    ctxShare.fillText(
      `t = ${tVal.toFixed(2)}s | Surface (σ_s): ${curS.toFixed(1)}% | Liquid (σ_l): ${curL.toFixed(1)}%`,
      padL + 8 * dpr,
      padT + 16 * dpr
    );

    if (
      hoverShare !== null &&
      hoverShare.x >= padL && hoverShare.x <= padL + plotW &&
      hoverShare.y >= padT && hoverShare.y <= padT + plotH
    ) {
      const tH = ((hoverShare.x - padL) / plotW) * tMax;
      const hi = lookupShareIdx(tH);
      const tx = toPxX(Number(sTimes[hi]));
      const ty = toPxY(Number(sSurf[hi]));
      ctxShare.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctxShare.lineWidth = 1 * dpr;
      ctxShare.beginPath();
      ctxShare.moveTo(tx, padT);
      ctxShare.lineTo(tx, padT + plotH);
      ctxShare.stroke();
      drawTooltipBox(ctxShare, w, h, tx, ty, [
        `t: ${Number(sTimes[hi]).toFixed(2)} s`,
        `Surface (σ_s): ${Number(sSurf[hi]).toFixed(1)}%`,
        `Liquid (σ_l): ${Number(sLiq[hi]).toFixed(1)}%`
      ], dpr);
    }
  }

  function updateUI(idx, tOverride) {
    curIdx = Math.max(0, Math.min(N - 1, idx));
    scrubber.value = String(curIdx);
    const tVal = (tOverride !== undefined) ? tOverride : Number(times[curIdx] || 0);
    timeReadout.textContent = `${tVal.toFixed(2)}s / ${totalDur.toFixed(2)}s`;
    if (lblRadialCurrentTime) lblRadialCurrentTime.textContent = `t = ${tVal.toFixed(2)}s`;
    if (lblCumulativeCurrentTime) lblCumulativeCurrentTime.textContent = `t = ${tVal.toFixed(2)}s`;
    if (lblChargeShareCurrentTime) lblChargeShareCurrentTime.textContent = `t = ${tVal.toFixed(2)}s`;
    draw2D(curIdx, tVal);
    drawRadial1D(curIdx, tVal);
    drawCumulative1D(tVal);
    drawChargeShare(tVal);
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
    curTime = Math.min(totalDur, curTime + dtReal * SPEEDS[speedIdx]);
    updateUI(timeToIndex(curTime), curTime);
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
      if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    } else {
      if (curTime >= totalDur - 1e-4) curTime = 0;
      playing = true;
      btnPlay.textContent = "Pause";
      lastRafTs = null;
      rafId = requestAnimationFrame(tick);
    }
  }
  function onResetClick() {
    playing = false;
    btnPlay.textContent = "Play";
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    curTime = 0;
    updateUI(0, 0);
  }
  function onSlowerClick() {
    speedIdx = Math.max(0, speedIdx - 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  }
  function onFasterClick() {
    speedIdx = Math.min(SPEEDS.length - 1, speedIdx + 1);
    speedLbl.textContent = `${SPEEDS[speedIdx]}x`;
  }
  function onScrubberInput() {
    playing = false;
    btnPlay.textContent = "Play";
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    const idx = Math.max(0, Math.min(N - 1, Number(scrubber.value || 0)));
    curTime = Number(times[idx] || 0);
    updateUI(idx, curTime);
  }
  function isRadialChecked() { return Boolean(chkRadialCurrentTime && chkRadialCurrentTime.checked); }
  function isCumChecked() { return Boolean(chkCumulativeCurrentTime && chkCumulativeCurrentTime.checked); }
  function isShareChecked() { return Boolean(chkChargeShareCurrentTime && chkChargeShareCurrentTime.checked); }

  function emit(actionType) {
    if (typeof opts.onAction !== "function") return;
    opts.onAction({
      type: actionType,
      frame_idx: curIdx,
      time_s: (curIdx < N) ? Number(times[curIdx]) : curTime,
      speed: SPEEDS[speedIdx],
      radial_current_time: isRadialChecked(),
      cumulative_current_time: isCumChecked(),
      charge_share_current_time: isShareChecked()
    });
  }
  function onGenVideoClick() { emit("generate_video"); }
  function onExportRadialClick() { emit("export_radial_csv"); }
  function onExportCumClick() { emit("export_cumulative_csv"); }
  function onExportShareClick() { emit("export_charge_share_csv"); }

  function pointerPos(canvas, ev) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    return { x: (ev.clientX - rect.left) * dpr, y: (ev.clientY - rect.top) * dpr };
  }
  function on2dMove(ev) { hover2d = pointerPos(wafer2dCanvas, ev); if (!playing) updateUI(curIdx, curTime); }
  function on2dLeave() { hover2d = null; if (!playing) updateUI(curIdx, curTime); }
  function on1dMove(ev) { hover1d = pointerPos(radial1dCanvas, ev); if (!playing) updateUI(curIdx, curTime); }
  function on1dLeave() { hover1d = null; if (!playing) updateUI(curIdx, curTime); }
  function onCumMove(ev) { hoverCum = pointerPos(cumulative1dCanvas, ev); if (!playing) updateUI(curIdx, curTime); }
  function onCumLeave() { hoverCum = null; if (!playing) updateUI(curIdx, curTime); }
  function onShareMove(ev) { if (!chargeShareCanvas) return; hoverShare = pointerPos(chargeShareCanvas, ev); if (!playing) updateUI(curIdx, curTime); }
  function onShareLeave() { hoverShare = null; if (!playing) updateUI(curIdx, curTime); }
  function onResize() { updateUI(curIdx, curTime); }

  btnPlay.addEventListener("click", onPlayClick);
  btnReset.addEventListener("click", onResetClick);
  btnSlower.addEventListener("click", onSlowerClick);
  btnFaster.addEventListener("click", onFasterClick);
  scrubber.addEventListener("input", onScrubberInput);
  if (btnGenVideo) btnGenVideo.addEventListener("click", onGenVideoClick);
  if (btnExportRadialCsv) btnExportRadialCsv.addEventListener("click", onExportRadialClick);
  if (btnExportCumulativeCsv) btnExportCumulativeCsv.addEventListener("click", onExportCumClick);
  if (btnExportChargeShareCsv) btnExportChargeShareCsv.addEventListener("click", onExportShareClick);
  wafer2dCanvas.addEventListener("mousemove", on2dMove);
  wafer2dCanvas.addEventListener("mouseleave", on2dLeave);
  radial1dCanvas.addEventListener("mousemove", on1dMove);
  radial1dCanvas.addEventListener("mouseleave", on1dLeave);
  cumulative1dCanvas.addEventListener("mousemove", onCumMove);
  cumulative1dCanvas.addEventListener("mouseleave", onCumLeave);
  if (chargeShareCanvas) {
    chargeShareCanvas.addEventListener("mousemove", onShareMove);
    chargeShareCanvas.addEventListener("mouseleave", onShareLeave);
  }
  window.addEventListener("resize", onResize);

  let ro = null;
  if (typeof ResizeObserver !== "undefined" && analysisPanels) {
    ro = new ResizeObserver(function() { updateUI(curIdx, curTime); });
    ro.observe(analysisPanels);
  }

  updateUI(0, 0);

  return function cleanup() {
    disposed = true;
    playing = false;
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    if (ro) { ro.disconnect(); ro = null; }
    window.removeEventListener("resize", onResize);
    btnPlay.removeEventListener("click", onPlayClick);
    btnReset.removeEventListener("click", onResetClick);
    btnSlower.removeEventListener("click", onSlowerClick);
    btnFaster.removeEventListener("click", onFasterClick);
    scrubber.removeEventListener("input", onScrubberInput);
    if (btnGenVideo) btnGenVideo.removeEventListener("click", onGenVideoClick);
    if (btnExportRadialCsv) btnExportRadialCsv.removeEventListener("click", onExportRadialClick);
    if (btnExportCumulativeCsv) btnExportCumulativeCsv.removeEventListener("click", onExportCumClick);
    if (btnExportChargeShareCsv) btnExportChargeShareCsv.removeEventListener("click", onExportShareClick);
    wafer2dCanvas.removeEventListener("mousemove", on2dMove);
    wafer2dCanvas.removeEventListener("mouseleave", on2dLeave);
    radial1dCanvas.removeEventListener("mousemove", on1dMove);
    radial1dCanvas.removeEventListener("mouseleave", on1dLeave);
    cumulative1dCanvas.removeEventListener("mousemove", onCumMove);
    cumulative1dCanvas.removeEventListener("mouseleave", onCumLeave);
    if (chargeShareCanvas) {
      chargeShareCanvas.removeEventListener("mousemove", onShareMove);
      chargeShareCanvas.removeEventListener("mouseleave", onShareLeave);
    }
  };
}
"""

_EXPLORER_COMPONENT_JS = (
    _EXPLORER_JS_CORE
    + """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (typeof parentElement._eosExplorerCleanup === "function") {
    parentElement._eosExplorerCleanup();
    parentElement._eosExplorerCleanup = null;
  }
  const dl = data && data.pending_download;
  if (dl && dl.nonce && dl.data_b64 && parentElement._eosLastDownloadNonce !== dl.nonce) {
    parentElement._eosLastDownloadNonce = dl.nonce;
    try {
      const bin = atob(dl.data_b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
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
    } catch (_err) {}
  }
  const root = parentElement.querySelector("#explorer-canvas-root");
  if (!root || !data || !data.bundle) return;
  function emitAction(payload) {
    const nonce = Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
    setTriggerValue("action", Object.assign({}, payload, { nonce: nonce }));
  }
  const cleanup = initExplorerCanvas(root, data.bundle, {
    initialSpeed: data.initial_speed,
    initialRadialCurrentTime: data.initial_radial_current_time,
    initialCumulativeCurrentTime: data.initial_cumulative_current_time,
    initialChargeShareCurrentTime: data.initial_charge_share_current_time,
    canvasHeightPx: data.canvas_height_px,
    title2d: data.title_2d,
    title1d: data.title_1d,
    titleCum: data.title_cum,
    yLabel1d: data.y_label_1d,
    videoButtonLabel: data.video_button_label,
    radialCsvButtonLabel: data.radial_csv_button_label,
    cumulativeCsvButtonLabel: data.cumulative_csv_button_label,
    onAction: emitAction
  });
  parentElement._eosExplorerCleanup = cleanup;
  return function() {
    if (typeof parentElement._eosExplorerCleanup === "function") {
      parentElement._eosExplorerCleanup();
      parentElement._eosExplorerCleanup = null;
    }
  };
}
"""
)


def _get_explorer_canvas_component() -> Any:
    """Lazily register and return the singleton Streamlit v2 explorer canvas component."""
    global _EXPLORER_COMPONENT
    if _EXPLORER_COMPONENT is None:
        import streamlit.components.v2 as st_components_v2

        _EXPLORER_COMPONENT = st_components_v2.component(
            "eos_sim_explorer_canvas",
            html=_EXPLORER_HTML,
            css=_EXPLORER_CSS,
            js=_EXPLORER_COMPONENT_JS,
            isolate_styles=True,
        )
    return _EXPLORER_COMPONENT


def render_explorer_canvas_component(
    bundle: ExplorerPlaybackBundle | dict[str, Any],
    *,
    title_2d: str,
    title_1d: str,
    title_cum: str,
    y_label_1d: str,
    video_button_label: str,
    radial_csv_button_label: str,
    cumulative_csv_button_label: str,
    initial_speed: float = 1.0,
    initial_radial_current_time: bool = False,
    initial_cumulative_current_time: bool = False,
    initial_charge_share_current_time: bool = False,
    canvas_height_px: int = 410,
    pending_download: dict[str, str] | None = None,
    key: str = "explorer_canvas_widget",
) -> dict[str, Any] | None:
    """Mount the unified 60 FPS explorer canvas component and return triggered action if any."""
    bundle_dict = bundle.to_js_dict() if isinstance(bundle, ExplorerPlaybackBundle) else bundle
    comp = _get_explorer_canvas_component()
    result = comp(
        data={
            "bundle": bundle_dict,
            "title_2d": title_2d,
            "title_1d": title_1d,
            "title_cum": title_cum,
            "y_label_1d": y_label_1d,
            "video_button_label": video_button_label,
            "radial_csv_button_label": radial_csv_button_label,
            "cumulative_csv_button_label": cumulative_csv_button_label,
            "initial_speed": float(initial_speed),
            "initial_radial_current_time": initial_radial_current_time,
            "initial_cumulative_current_time": initial_cumulative_current_time,
            "initial_charge_share_current_time": initial_charge_share_current_time,
            "canvas_height_px": max(240, canvas_height_px),
            "pending_download": pending_download,
        },
        on_action_change=lambda: None,
        key=key,
    )
    action = getattr(result, "action", None)
    return action if isinstance(action, dict) else None
