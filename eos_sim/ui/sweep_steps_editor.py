"""Interactive SVG + synchronized table editor for Nozzle Sweep Steps."""

from __future__ import annotations

import math
from typing import Any

from eos_sim.core.models import Process, Step

MIN_POS = -100.0
MAX_POS = 100.0
MIN_SPEED = 0.0
MAX_SPEED = 100.0

_SWEEP_EDITOR_COMPONENT: Any = None

_EDITOR_HTML = '<div id="sweep-root" class="sweep-root"></div>'

_EDITOR_CSS = """
:host {
    display: block;
    width: 100%;
    font-family: var(--st-font, system-ui, -apple-system, sans-serif);
    color: var(--st-text-color, #f1f5f9);
}

.sweep-root {
    display: flex;
    flex-direction: column;
    gap: 8px;
    width: 100%;
    user-select: none;
}

.sweep-content {
    display: flex;
    flex-direction: row;
    align-items: flex-start;
    gap: 10px;
    width: 100%;
}

@media (max-width: 620px) {
    .sweep-content {
        flex-direction: column;
    }
}

.chart-card {
    flex: 1.25 1 0;
    min-width: 0;
    background: var(--st-secondary-background-color, #111622);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 10px;
    padding: 8px 8px 4px 8px;
    position: relative;
}

.chart-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 4px 4px 4px;
}

.chart-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--st-text-color, #f8fafc);
}

.drag-badge {
    font-size: 11px;
    font-weight: 600;
    color: #4ce8ff;
    background: rgba(76, 232, 255, 0.12);
    border: 1px solid rgba(76, 232, 255, 0.35);
    border-radius: 999px;
    padding: 1px 8px;
    opacity: 0;
    transition: opacity 0.12s ease;
    pointer-events: none;
}

.drag-badge.visible {
    opacity: 1;
}

.sweep-svg {
    width: 100%;
    height: auto;
    display: block;
    touch-action: none;
    overflow: visible;
}

.grid-line {
    stroke: rgba(148, 163, 184, 0.16);
    stroke-width: 1;
}

.zero-line {
    stroke: rgba(148, 163, 184, 0.38);
    stroke-width: 1.2;
}

.axis-tick {
    fill: rgba(203, 213, 225, 0.72);
    font-size: 13px;
}

.axis-label {
    fill: rgba(226, 232, 240, 0.85);
    font-size: 14px;
    font-weight: 600;
}

.sweep-polyline {
    fill: none;
    stroke: #4ce8ff;
    stroke-width: 2.5;
    stroke-linejoin: round;
    stroke-linecap: round;
}

.pt-group {
    cursor: grab;
}

.pt-group.dragging {
    cursor: grabbing;
}

.pt-hit {
    fill: transparent;
}

.pt-handle {
    fill: #f97316;
    stroke: #ffffff;
    stroke-width: 1.8;
    transition: r 0.12s ease, stroke-width 0.12s ease, fill 0.12s ease;
}

.pt-group:hover .pt-handle,
.pt-group.hovered .pt-handle {
    r: 7.5;
    stroke: #4ce8ff;
    stroke-width: 2.4;
}

.pt-group.dragging .pt-handle {
    r: 8.5;
    fill: #fb923c;
    stroke: #4ce8ff;
    stroke-width: 2.8;
}

.pt-label {
    fill: #f8fafc;
    font-size: 13px;
    font-weight: 700;
    text-anchor: middle;
    pointer-events: none;
}

.val-msg {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    font-weight: 500;
    color: #fecaca;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.45);
    border-radius: 6px;
    padding: 5px 9px;
}

.val-msg.visible {
    display: flex;
}

.sort-btn {
    flex: 0 0 auto;
    padding: 3px 8px;
    border-radius: 5px;
    border: 1px solid rgba(252, 165, 165, 0.55);
    background: rgba(239, 68, 68, 0.22);
    color: #fee2e2;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
}

.sort-btn:hover {
    background: rgba(239, 68, 68, 0.36);
    color: #ffffff;
}

.table-card {
    flex: 0.95 1 0;
    min-width: 220px;
    background: var(--st-secondary-background-color, #111622);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 10px;
    overflow: hidden;
}

.steps-table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
}

.steps-table th {
    font-size: 11px;
    font-weight: 600;
    text-align: left;
    color: rgba(203, 213, 225, 0.78);
    background: rgba(15, 23, 42, 0.35);
    padding: 6px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.2);
}

.steps-table th.col-del {
    width: 30px;
    text-align: center;
}

.steps-table th.col-idx {
    width: 28px;
    text-align: center;
}

.steps-table td {
    padding: 4px 6px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    vertical-align: middle;
}

.steps-table tr:last-child td {
    border-bottom: none;
}

.steps-table tbody tr {
    transition: background-color 0.12s ease;
}

.steps-table tbody tr:hover,
.steps-table tbody tr.active-row {
    background: rgba(76, 232, 255, 0.08);
}

.cell-del {
    text-align: center;
}

.cell-idx {
    text-align: center;
    font-size: 12px;
    font-weight: 700;
    color: rgba(203, 213, 225, 0.8);
}

.del-btn {
    width: 24px;
    height: 24px;
    border-radius: 5px;
    border: 1px solid rgba(148, 163, 184, 0.24);
    background: rgba(15, 23, 42, 0.25);
    color: rgba(226, 232, 240, 0.85);
    font-size: 12px;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease;
}

.del-btn:hover:not(:disabled) {
    background: rgba(248, 113, 113, 0.22);
    border-color: #f87171;
    color: #fecaca;
}

.del-btn:disabled {
    opacity: 0.32;
    cursor: not-allowed;
}

.num-input {
    width: 100%;
    box-sizing: border-box;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid rgba(148, 163, 184, 0.26);
    background: rgba(15, 23, 42, 0.45);
    color: var(--st-text-color, #f8fafc);
    font-size: 13px;
    font-variant-numeric: tabular-nums;
    outline: none;
    transition: border-color 0.12s ease, box-shadow 0.12s ease;
}

.num-input:focus {
    border-color: #4ce8ff;
    box-shadow: 0 0 0 1px rgba(76, 232, 255, 0.45);
}

.num-input.invalid {
    border-color: #f87171;
    box-shadow: 0 0 0 1px rgba(248, 113, 113, 0.45);
}

.table-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 8px;
    background: rgba(15, 23, 42, 0.28);
    border-top: 1px solid rgba(148, 163, 184, 0.16);
}

.add-btn {
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid rgba(76, 232, 255, 0.45);
    background: rgba(76, 232, 255, 0.12);
    color: #67e8f9;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 0.12s ease, border-color 0.12s ease;
}

.add-btn:hover:not(:disabled) {
    background: rgba(76, 232, 255, 0.22);
    border-color: #4ce8ff;
    color: #ffffff;
}

.add-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
}
"""

_EDITOR_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    const root = parentElement.querySelector("#sweep-root");
    if (!root) {
        return;
    }

    const incomingSteps = (data && Array.isArray(data.steps))
        ? data.steps.map((s) => ({ pos: Number(s.pos), speed: Number(s.speed) }))
        : [{ pos: 0, speed: 0 }];
    const procIdx = (data && typeof data.process_index === "number") ? data.process_index : 0;
    const propSig = JSON.stringify({ p: procIdx, s: incomingSteps });

    if (!root._state) {
        root._state = {
            lastPropSig: null,
            pendingCommittedSigs: [],
            isDragging: false,
            hasFocus: false,
        };
    }
    const st = root._state;
    if (st.lastPropSig === propSig) {
        return;
    }
    const committedIdx = st.pendingCommittedSigs.indexOf(propSig);
    if (committedIdx !== -1) {
        st.lastPropSig = propSig;
        st.pendingCommittedSigs = st.pendingCommittedSigs.slice(committedIdx + 1);
        return;
    }
    st.lastPropSig = propSig;
    st.pendingCommittedSigs = [];
    st.isDragging = false;
    st.hasFocus = false;

    const SVG_NS = "http://www.w3.org/2000/svg";
    const VB_W = 560;
    const VB_H = 224;
    const PAD_L = 50;
    const PAD_R = 16;
    const PAD_T = 18;
    const PAD_B = 40;
    const PLOT_W = VB_W - PAD_L - PAD_R;
    const PLOT_H = VB_H - PAD_T - PAD_B;

    let localSteps = incomingSteps.map((s) => ({ pos: s.pos, speed: s.speed }));
    let dragIndex = -1;
    let hoveredIndex = -1;

    function posToX(pos) {
        return PAD_L + ((pos + 100) / 200) * PLOT_W;
    }

    function speedToY(spd) {
        return PAD_T + (1 - spd / 100) * PLOT_H;
    }

    function xToPos(x) {
        return ((x - PAD_L) / PLOT_W) * 200 - 100;
    }

    function yToSpeed(y) {
        return (1 - (y - PAD_T) / PLOT_H) * 100;
    }

    function isStrictlyAscending(steps) {
        for (let i = 1; i < steps.length; i++) {
            if (!(steps[i].pos > steps[i - 1].pos)) {
                return false;
            }
        }
        return true;
    }

    function formatNum(v) {
        return String(Math.round(v * 100) / 100);
    }

    function commitSteps() {
        const snapshot = localSteps.map((s) => ({ pos: s.pos, speed: s.speed }));
        const sig = JSON.stringify({ p: procIdx, s: snapshot });
        st.pendingCommittedSigs.push(sig);
        if (st.pendingCommittedSigs.length > 8) {
            st.pendingCommittedSigs.shift();
        }
        const nonce = Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
        setTriggerValue("steps_update", {
            steps: snapshot,
            nonce: nonce,
        });
    }

    function createSvgEl(tag, attrs) {
        const el = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            Object.keys(attrs).forEach((k) => el.setAttribute(k, String(attrs[k])));
        }
        return el;
    }

    root.replaceChildren();

    const contentRow = document.createElement("div");
    contentRow.className = "sweep-content";
    root.appendChild(contentRow);

    // Chart Card
    const chartCard = document.createElement("div");
    chartCard.className = "chart-card";

    const chartHeader = document.createElement("div");
    chartHeader.className = "chart-header";

    const chartTitle = document.createElement("div");
    chartTitle.className = "chart-title";
    chartTitle.textContent = "Process " + (procIdx + 1) + " Sweep Profile";

    const dragBadge = document.createElement("div");
    dragBadge.className = "drag-badge";

    chartHeader.appendChild(chartTitle);
    chartHeader.appendChild(dragBadge);
    chartCard.appendChild(chartHeader);

    const svg = createSvgEl("svg", {
        class: "sweep-svg",
        viewBox: "0 0 " + VB_W + " " + VB_H,
    });

    // Horizontal gridlines & Y ticks
    [0, 20, 40, 60, 80, 100].forEach((spd) => {
        const y = speedToY(spd);
        svg.appendChild(
            createSvgEl("line", {
                class: "grid-line",
                x1: PAD_L,
                y1: y,
                x2: VB_W - PAD_R,
                y2: y,
            })
        );
        const tick = createSvgEl("text", {
            class: "axis-tick",
            x: PAD_L - 6,
            y: y + 3.5,
            "text-anchor": "end",
        });
        tick.textContent = String(spd);
        svg.appendChild(tick);
    });

    // Vertical zero line & X ticks
    svg.appendChild(
        createSvgEl("line", {
            class: "zero-line",
            x1: posToX(0),
            y1: PAD_T,
            x2: posToX(0),
            y2: PAD_T + PLOT_H,
        })
    );

    [-100, -75, -50, -25, 0, 25, 50, 75, 100].forEach((pos) => {
        const x = posToX(pos);
        const tick = createSvgEl("text", {
            class: "axis-tick",
            x: x,
            y: PAD_T + PLOT_H + 16,
            "text-anchor": "middle",
        });
        tick.textContent = String(pos);
        svg.appendChild(tick);
    });

    const xAxisLbl = createSvgEl("text", {
        class: "axis-label",
        x: PAD_L + PLOT_W / 2,
        y: VB_H - 3,
        "text-anchor": "middle",
    });
    xAxisLbl.textContent = "Position (%)";
    svg.appendChild(xAxisLbl);

    const yAxisLbl = createSvgEl("text", {
        class: "axis-label",
        x: 12,
        y: PAD_T + PLOT_H / 2,
        "text-anchor": "middle",
        transform: "rotate(-90 12 " + (PAD_T + PLOT_H / 2) + ")",
    });
    yAxisLbl.textContent = "Speed (%)";
    svg.appendChild(yAxisLbl);

    const polyline = createSvgEl("polyline", { class: "sweep-polyline" });
    svg.appendChild(polyline);

    const pointsLayer = createSvgEl("g", {});
    svg.appendChild(pointsLayer);
    chartCard.appendChild(svg);

    // Validation banner
    const valMsg = document.createElement("div");
    valMsg.className = "val-msg";
    const valText = document.createElement("span");
    const sortBtn = document.createElement("button");
    sortBtn.type = "button";
    sortBtn.className = "sort-btn";
    sortBtn.textContent = "Sort Ascending";
    sortBtn.style.display = "none";
    valMsg.appendChild(valText);
    valMsg.appendChild(sortBtn);
    root.appendChild(valMsg);

    function showError(msg, allowSort) {
        if (!msg) {
            valText.textContent = "";
            sortBtn.style.display = "none";
            valMsg.classList.remove("visible");
        } else {
            valText.textContent = msg;
            sortBtn.style.display = allowSort ? "inline-block" : "none";
            valMsg.classList.add("visible");
        }
    }

    function sortStepsAscending() {
        localSteps.sort((a, b) => a.pos - b.pos);
        for (let idx = 1; idx < localSteps.length; idx++) {
            if (!(localSteps[idx].pos > localSteps[idx - 1].pos)) {
                localSteps[idx].pos = Math.min(
                    100,
                    Math.round((localSteps[idx - 1].pos + 0.5) * 100) / 100
                );
            }
        }
        for (let idx = localSteps.length - 2; idx >= 0; idx--) {
            if (!(localSteps[idx].pos < localSteps[idx + 1].pos)) {
                localSteps[idx].pos = Math.max(
                    -100,
                    Math.round((localSteps[idx + 1].pos - 0.5) * 100) / 100
                );
            }
        }
    }

    if (!isStrictlyAscending(localSteps)) {
        showError(
            "Loaded steps have non-ascending pos; sort ascending before saving edits.",
            true
        );
    }

    // Table Card
    const tableCard = document.createElement("div");
    tableCard.className = "table-card";

    const table = document.createElement("table");
    table.className = "steps-table";

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");

    const thDel = document.createElement("th");
    thDel.className = "col-del";
    thDel.textContent = "";

    const thIdx = document.createElement("th");
    thIdx.className = "col-idx";
    thIdx.textContent = "#";

    const thPos = document.createElement("th");
    thPos.textContent = "Position (%)";

    const thSpd = document.createElement("th");
    thSpd.textContent = "speed (%)";

    headRow.appendChild(thDel);
    headRow.appendChild(thIdx);
    headRow.appendChild(thPos);
    headRow.appendChild(thSpd);
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    table.appendChild(tbody);
    tableCard.appendChild(table);

    const footer = document.createElement("div");
    footer.className = "table-footer";

    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "add-btn";
    addBtn.textContent = "+ Add Step";

    footer.appendChild(addBtn);
    tableCard.appendChild(footer);
    contentRow.appendChild(tableCard);
    contentRow.appendChild(chartCard);

    let pointRefs = [];
    let rowRefs = [];

    function updateHoverHighlight() {
        pointRefs.forEach((p, idx) => {
            if (idx === hoveredIndex || idx === dragIndex) {
                p.group.classList.add("hovered");
            } else {
                p.group.classList.remove("hovered");
            }
        });
        rowRefs.forEach((r, idx) => {
            if (idx === hoveredIndex || idx === dragIndex) {
                r.tr.classList.add("active-row");
            } else {
                r.tr.classList.remove("active-row");
            }
        });
    }

    function updateChartGeometry() {
        const ptsAttr = localSteps
            .map((s) => posToX(s.pos).toFixed(2) + "," + speedToY(s.speed).toFixed(2))
            .join(" ");
        polyline.setAttribute("points", ptsAttr);

        pointRefs.forEach((p, i) => {
            const s = localSteps[i];
            const cx = posToX(s.pos);
            const cy = speedToY(s.speed);
            p.hit.setAttribute("cx", cx);
            p.hit.setAttribute("cy", cy);
            p.circle.setAttribute("cx", cx);
            p.circle.setAttribute("cy", cy);
            p.label.setAttribute("x", cx);
            p.label.setAttribute("y", Math.max(PAD_T + 10, cy - 11));
        });
    }

    function computeNextStepInsertion() {
        const n = localSteps.length;
        if (n === 0) {
            return { idx: 0, pos: 0 };
        }
        const lastPos = localSteps[n - 1].pos;
        if (lastPos < 100) {
            const cand = (100 - lastPos >= 1)
                ? Math.min(100, Math.round(lastPos + 10))
                : (lastPos + 100) / 2;
            return { idx: n, pos: cand };
        }
        const firstPos = localSteps[0].pos;
        if (firstPos > -100) {
            const cand = (firstPos - (-100) >= 1)
                ? Math.max(-100, Math.round(firstPos - 10))
                : (-100 + firstPos) / 2;
            return { idx: 0, pos: cand };
        }
        let bestIdx = -1;
        let bestGap = 0;
        for (let i = 0; i < n - 1; i++) {
            const gap = localSteps[i + 1].pos - localSteps[i].pos;
            if (gap > bestGap) {
                bestGap = gap;
                bestIdx = i;
            }
        }
        if (bestIdx >= 0 && bestGap > 0.1) {
            const mid = Math.round(((localSteps[bestIdx].pos + localSteps[bestIdx + 1].pos) / 2) * 100) / 100;
            if (mid > localSteps[bestIdx].pos && mid < localSteps[bestIdx + 1].pos) {
                return { idx: bestIdx + 1, pos: mid };
            }
        }
        return null;
    }

    function rebuildAll() {
        pointsLayer.replaceChildren();
        tbody.replaceChildren();
        pointRefs = [];
        rowRefs = [];

        localSteps.forEach((step, i) => {
            // SVG Point
            const g = createSvgEl("g", { class: "pt-group" });
            const hit = createSvgEl("circle", { class: "pt-hit", r: 14 });
            const circle = createSvgEl("circle", { class: "pt-handle", r: 5.5 });
            const label = createSvgEl("text", { class: "pt-label" });
            label.textContent = String(i + 1);

            g.appendChild(hit);
            g.appendChild(circle);
            g.appendChild(label);
            pointsLayer.appendChild(g);
            pointRefs.push({ group: g, hit: hit, circle: circle, label: label });

            g.addEventListener("pointerenter", () => {
                hoveredIndex = i;
                updateHoverHighlight();
            });
            g.addEventListener("pointerleave", () => {
                if (hoveredIndex === i) {
                    hoveredIndex = -1;
                    updateHoverHighlight();
                }
            });

            g.addEventListener("pointerdown", (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragIndex = i;
                st.isDragging = true;
                g.classList.add("dragging");
                try {
                    g.setPointerCapture(e.pointerId);
                } catch (_) {}

                const prevPos = i > 0 ? localSteps[i - 1].pos : -100;
                const nextPos = i < localSteps.length - 1 ? localSteps[i + 1].pos : 100;
                const leftValid = (i === 0) || (prevPos < localSteps[i].pos);
                const rightValid = (i === localSteps.length - 1) || (localSteps[i].pos < nextPos);
                let minPos = -100;
                let maxPos = 100;
                if (leftValid && rightValid) {
                    minPos = i > 0
                        ? prevPos + Math.min(1, (localSteps[i].pos - prevPos) * 0.5)
                        : -100;
                    maxPos = i < localSteps.length - 1
                        ? nextPos - Math.min(1, (nextPos - localSteps[i].pos) * 0.5)
                        : 100;
                }

                dragBadge.textContent =
                    "Step " + (i + 1) + ": pos " + formatNum(localSteps[i].pos) + "%, speed " + formatNum(localSteps[i].speed) + "%";
                dragBadge.classList.add("visible");
                updateHoverHighlight();

                function onMove(ev) {
                    if (dragIndex !== i) {
                        return;
                    }
                    const rect = svg.getBoundingClientRect();
                    if (!rect.width || !rect.height) {
                        return;
                    }
                    const svgX = ((ev.clientX - rect.left) / rect.width) * VB_W;
                    const svgY = ((ev.clientY - rect.top) / rect.height) * VB_H;

                    const rawPos = Math.max(minPos, Math.min(maxPos, xToPos(svgX)));
                    const intPos = Math.round(rawPos);
                    const newPos = (intPos >= minPos && intPos <= maxPos)
                        ? intPos
                        : Math.round(rawPos * 10) / 10;
                    const newSpd = Math.max(0, Math.min(100, Math.round(yToSpeed(svgY))));

                    localSteps[i].pos = newPos;
                    localSteps[i].speed = newSpd;

                    if (rowRefs[i]) {
                        rowRefs[i].posInput.value = formatNum(newPos);
                        rowRefs[i].posInput.classList.remove("invalid");
                        rowRefs[i].spdInput.value = formatNum(newSpd);
                    }
                    dragBadge.textContent =
                        "Step " + (i + 1) + ": pos " + formatNum(newPos) + "%, speed " + formatNum(newSpd) + "%";
                    showError(null);
                    updateChartGeometry();
                }

                function onUp(ev) {
                    if (dragIndex !== i) {
                        return;
                    }
                    dragIndex = -1;
                    st.isDragging = false;
                    g.classList.remove("dragging");
                    dragBadge.classList.remove("visible");
                    try {
                        g.releasePointerCapture(ev.pointerId);
                    } catch (_) {}
                    g.removeEventListener("pointermove", onMove);
                    g.removeEventListener("pointerup", onUp);
                    g.removeEventListener("pointercancel", onUp);
                    updateHoverHighlight();
                    if (isStrictlyAscending(localSteps)) {
                        commitSteps();
                    } else {
                        showError(
                            "Steps must have strictly ascending pos to save.",
                            true
                        );
                    }
                }

                g.addEventListener("pointermove", onMove);
                g.addEventListener("pointerup", onUp);
                g.addEventListener("pointercancel", onUp);
            });

            // Table Row
            const tr = document.createElement("tr");
            tr.addEventListener("mouseenter", () => {
                hoveredIndex = i;
                updateHoverHighlight();
            });
            tr.addEventListener("mouseleave", () => {
                if (hoveredIndex === i) {
                    hoveredIndex = -1;
                    updateHoverHighlight();
                }
            });

            const tdDel = document.createElement("td");
            tdDel.className = "cell-del";
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "del-btn";
            delBtn.textContent = "✕";
            delBtn.title = localSteps.length > 1 ? "Delete step " + (i + 1) : "At least one step is required";
            delBtn.disabled = localSteps.length <= 1;
            delBtn.addEventListener("click", () => {
                if (localSteps.length <= 1) {
                    return;
                }
                localSteps.splice(i, 1);
                showError(null);
                rebuildAll();
                commitSteps();
            });
            tdDel.appendChild(delBtn);

            const tdIdx = document.createElement("td");
            tdIdx.className = "cell-idx";
            tdIdx.textContent = String(i + 1);

            const tdPos = document.createElement("td");
            const posInput = document.createElement("input");
            posInput.type = "number";
            posInput.className = "num-input";
            posInput.min = "-100";
            posInput.max = "100";
            posInput.step = "1";
            posInput.value = formatNum(step.pos);

            posInput.addEventListener("focus", () => {
                st.hasFocus = true;
            });
            posInput.addEventListener("blur", () => {
                st.hasFocus = false;
            });
            posInput.addEventListener("keydown", (e) => {
                if (e.key === "Enter") {
                    posInput.blur();
                }
            });
            posInput.addEventListener("change", () => {
                const parsed = parseFloat(posInput.value);
                if (!Number.isFinite(parsed)) {
                    posInput.value = formatNum(localSteps[i].pos);
                    return;
                }
                const clamped = Math.max(-100, Math.min(100, parsed));
                if (i > 0 && !(clamped > localSteps[i - 1].pos)) {
                    posInput.classList.add("invalid");
                    showError(
                        "Step " + (i + 1) + " pos (" + formatNum(clamped) + ") must be greater than Step " + i + " pos (" + formatNum(localSteps[i - 1].pos) + ")."
                    );
                    posInput.value = formatNum(localSteps[i].pos);
                    return;
                }
                if (i < localSteps.length - 1 && !(clamped < localSteps[i + 1].pos)) {
                    posInput.classList.add("invalid");
                    showError(
                        "Step " + (i + 1) + " pos (" + formatNum(clamped) + ") must be less than Step " + (i + 2) + " pos (" + formatNum(localSteps[i + 1].pos) + ")."
                    );
                    posInput.value = formatNum(localSteps[i].pos);
                    return;
                }
                posInput.classList.remove("invalid");
                showError(null);
                localSteps[i].pos = clamped;
                posInput.value = formatNum(clamped);
                updateChartGeometry();
                commitSteps();
            });
            tdPos.appendChild(posInput);

            const tdSpd = document.createElement("td");
            const spdInput = document.createElement("input");
            spdInput.type = "number";
            spdInput.className = "num-input";
            spdInput.min = "0";
            spdInput.max = "100";
            spdInput.step = "1";
            spdInput.value = formatNum(step.speed);

            spdInput.addEventListener("focus", () => {
                st.hasFocus = true;
            });
            spdInput.addEventListener("blur", () => {
                st.hasFocus = false;
            });
            spdInput.addEventListener("keydown", (e) => {
                if (e.key === "Enter") {
                    spdInput.blur();
                }
            });
            spdInput.addEventListener("input", () => {
                const parsed = parseFloat(spdInput.value);
                if (!Number.isFinite(parsed)) {
                    return;
                }
                localSteps[i].speed = Math.max(0, Math.min(100, parsed));
                updateChartGeometry();
            });
            spdInput.addEventListener("change", () => {
                const parsed = parseFloat(spdInput.value);
                if (!Number.isFinite(parsed)) {
                    spdInput.value = formatNum(localSteps[i].speed);
                    return;
                }
                const clamped = Math.max(0, Math.min(100, parsed));
                localSteps[i].speed = clamped;
                spdInput.value = formatNum(clamped);
                updateChartGeometry();
                if (!isStrictlyAscending(localSteps)) {
                    showError(
                        "Cannot save speed edit while pos order is non-ascending.",
                        true
                    );
                    return;
                }
                commitSteps();
            });
            tdSpd.appendChild(spdInput);

            tr.appendChild(tdDel);
            tr.appendChild(tdIdx);
            tr.appendChild(tdPos);
            tr.appendChild(tdSpd);
            tbody.appendChild(tr);

            rowRefs.push({ tr: tr, posInput: posInput, spdInput: spdInput });
        });

        addBtn.disabled = computeNextStepInsertion() === null;
        updateChartGeometry();
        updateHoverHighlight();
    }

    sortBtn.onclick = () => {
        sortStepsAscending();
        showError(null);
        rebuildAll();
        if (isStrictlyAscending(localSteps)) {
            commitSteps();
        }
    };

    addBtn.onclick = () => {
        const ins = computeNextStepInsertion();
        if (!ins) {
            showError("No available ascending pos slot between -100 and 100.");
            return;
        }
        const refSpeed = (ins.idx > 0)
            ? localSteps[ins.idx - 1].speed
            : (localSteps.length > 0 ? localSteps[0].speed : 20);
        localSteps.splice(ins.idx, 0, { pos: ins.pos, speed: refSpeed });
        showError(null);
        rebuildAll();
        commitSteps();
    };

    rebuildAll();
}
"""


def is_strictly_ascending_steps(steps: list[Step]) -> bool:
    """Return True iff every step's pos is strictly greater than the previous step's pos."""
    return all(steps[i].pos > steps[i - 1].pos for i in range(1, len(steps)))


def compute_next_step_pos(steps: list[Step]) -> tuple[int, float] | None:
    """Compute (insert_index, pos) that preserves strictly ascending pos within [-100, 100]."""
    if not steps:
        return (0, 0.0)

    last_pos = float(steps[-1].pos)
    if last_pos < MAX_POS:
        if MAX_POS - last_pos >= 1.0:
            new_pos = float(min(MAX_POS, round(last_pos + 10.0)))
        else:
            new_pos = round((last_pos + MAX_POS) / 2.0, 2)
        if new_pos > last_pos:
            return (len(steps), new_pos)

    first_pos = float(steps[0].pos)
    if first_pos > MIN_POS:
        if first_pos - MIN_POS >= 1.0:
            new_pos = float(max(MIN_POS, round(first_pos - 10.0)))
        else:
            new_pos = round((MIN_POS + first_pos) / 2.0, 2)
        if new_pos < first_pos:
            return (0, new_pos)

    best_idx = -1
    best_gap = 0.0
    for idx in range(len(steps) - 1):
        gap = float(steps[idx + 1].pos) - float(steps[idx].pos)
        if gap > best_gap:
            best_gap = gap
            best_idx = idx

    if best_idx >= 0 and best_gap > 0.1:
        mid = round((float(steps[best_idx].pos) + float(steps[best_idx + 1].pos)) / 2.0, 2)
        if steps[best_idx].pos < mid < steps[best_idx + 1].pos:
            return (best_idx + 1, mid)

    return None


def validate_and_build_steps(
    raw_steps: list[dict[str, Any]] | None,
) -> tuple[list[Step] | None, str | None]:
    """Validate raw {pos, speed} dicts and enforce strictly ascending pos order."""
    if not isinstance(raw_steps, list) or len(raw_steps) == 0:
        return None, "At least one sweep step is required."

    parsed: list[Step] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            return None, f"Step {idx + 1} payload is invalid."
        try:
            pos_val = float(item["pos"])
            spd_val = float(item["speed"])
        except (KeyError, TypeError, ValueError):
            return None, f"Step {idx + 1} has non-numeric pos or speed."
        if not (math.isfinite(pos_val) and math.isfinite(spd_val)):
            return None, f"Step {idx + 1} must use finite numbers."

        pos_c = max(MIN_POS, min(MAX_POS, pos_val))
        spd_c = max(MIN_SPEED, min(MAX_SPEED, spd_val))
        if idx > 0 and not (pos_c > parsed[idx - 1].pos):
            return (
                None,
                f"Step {idx + 1} pos ({pos_c:.1f}) must be > Step {idx} pos ({parsed[idx - 1].pos:.1f}).",
            )
        parsed.append(Step(pos=pos_c, speed=spd_c))

    return parsed, None


def build_sweep_editor_payload(steps: list[Step], process_index: int) -> dict[str, Any]:
    """Build JSON-serializable payload for the interactive sweep steps editor."""
    display_steps = steps if steps else [Step(pos=0.0, speed=0.0)]
    return {
        "process_index": process_index,
        "steps": [{"pos": float(s.pos), "speed": float(s.speed)} for s in display_steps],
    }


def apply_sweep_steps_update(proc: Process, payload: dict[str, Any]) -> bool:
    """Validate and apply a sweep steps update payload to a Process; return True if updated."""
    validated, _ = validate_and_build_steps(payload.get("steps"))
    if validated is None:
        return False
    proc.steps = validated
    return True


def _get_sweep_editor_component() -> Any:
    """Lazily register and return the singleton Streamlit v2 sweep steps editor component."""
    global _SWEEP_EDITOR_COMPONENT
    if _SWEEP_EDITOR_COMPONENT is None:
        import streamlit.components.v2 as components_v2

        _SWEEP_EDITOR_COMPONENT = components_v2.component(
            "eos_sim_sweep_steps_editor",
            html=_EDITOR_HTML,
            css=_EDITOR_CSS,
            js=_EDITOR_JS,
            isolate_styles=True,
        )
    return _SWEEP_EDITOR_COMPONENT


def render_sweep_steps_editor(
    steps: list[Step],
    process_index: int,
    *,
    key: str,
) -> dict[str, Any] | None:
    """Mount the unified SVG + table sweep steps editor and return any triggered update."""
    comp = _get_sweep_editor_component()
    result = comp(
        data=build_sweep_editor_payload(steps, process_index),
        on_steps_update_change=lambda: None,
        key=key,
    )
    payload = getattr(result, "steps_update", None)
    return payload if isinstance(payload, dict) else None
