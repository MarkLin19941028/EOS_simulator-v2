"""Interactive horizontal Process Strip component for Recipe & Machine Editor."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from eos_sim.core.models import FluidProperties, Process, SpinParams, Step

_PROCESS_STRIP_COMPONENT: Any = None

_STRIP_HTML = '<div id="strip-root" class="strip-root"></div>'

_STRIP_CSS = """
:host {
    display: block;
    width: 100%;
    font-family: var(--st-font, system-ui, -apple-system, sans-serif);
}

.strip-root {
    display: flex;
    align-items: stretch;
    overflow-x: auto;
    padding: 8px 4px 12px 4px;
    gap: 0;
    user-select: none;
    scrollbar-width: thin;
}

.insert-slot {
    flex: 0 0 26px;
    min-height: 98px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    cursor: pointer;
    border-radius: 6px;
    transition: flex-basis 0.14s ease, background-color 0.14s ease;
}

.insert-slot.edge {
    flex: 0 0 34px;
}

.slot-line {
    position: absolute;
    top: 6px;
    bottom: 6px;
    left: 50%;
    width: 2px;
    transform: translateX(-50%);
    background: rgba(76, 232, 255, 0.78);
    border-radius: 2px;
    opacity: 0;
    transition: opacity 0.14s ease, width 0.12s ease, box-shadow 0.14s ease;
    pointer-events: none;
}

.slot-plus {
    position: relative;
    z-index: 2;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    font-weight: 700;
    line-height: 1;
    color: #0b1620;
    background: #4ce8ff;
    border: 1.5px solid #ffffff;
    box-shadow: 0 2px 8px rgba(76, 232, 255, 0.45);
    opacity: 0;
    transform: scale(0.8);
    transition: opacity 0.14s ease, transform 0.14s ease;
    pointer-events: none;
}

.insert-slot:hover .slot-line,
.insert-slot:focus-visible .slot-line {
    opacity: 1;
}

.insert-slot:hover .slot-plus,
.insert-slot:focus-visible .slot-plus {
    opacity: 1;
    transform: scale(1);
}

.insert-slot.drag-over .slot-line {
    opacity: 1;
    width: 3px;
    background: #4ce8ff;
    box-shadow: 0 0 10px rgba(76, 232, 255, 0.95);
}

.insert-slot.drag-over .slot-plus {
    opacity: 0;
}

.proc-card {
    flex: 0 0 188px;
    border-radius: 10px;
    border: 1.5px solid rgba(148, 163, 184, 0.28);
    background: var(--st-secondary-background-color, #1e2430);
    color: var(--st-text-color, #f1f5f9);
    padding: 8px 10px 10px 10px;
    cursor: grab;
    display: flex;
    flex-direction: column;
    gap: 7px;
    position: relative;
    box-sizing: border-box;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease, opacity 0.15s ease;
}

.proc-card:hover {
    border-color: rgba(76, 232, 255, 0.65);
}

.proc-card.selected {
    border-color: #4ce8ff;
    box-shadow: 0 0 0 1px rgba(76, 232, 255, 0.55), 0 4px 16px rgba(76, 232, 255, 0.18);
}

.proc-card.dragging {
    opacity: 0.42;
    transform: scale(0.97);
    cursor: grabbing;
}

.card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    padding-bottom: 5px;
}

.process-title {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
}

.drag-grip {
    font-size: 13px;
    line-height: 1;
    opacity: 0.55;
    letter-spacing: -1px;
}

.process-badge {
    font-size: 12px;
    font-weight: 700;
    color: var(--st-text-color, #f8fafc);
}

.proc-card.selected .process-badge {
    color: #4ce8ff;
}

.card-actions {
    display: flex;
    align-items: center;
    gap: 4px;
}

.card-btn {
    width: 24px;
    height: 22px;
    border-radius: 5px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(15, 23, 42, 0.28);
    color: var(--st-text-color, #e2e8f0);
    font-size: 12px;
    line-height: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
    transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease;
}

.card-btn:hover:not(:disabled) {
    border-color: #4ce8ff;
    background: rgba(76, 232, 255, 0.16);
    color: #ffffff;
}

.card-btn.delete:hover:not(:disabled) {
    border-color: #f87171;
    background: rgba(248, 113, 113, 0.18);
    color: #fecaca;
}

.card-btn:disabled {
    opacity: 0.35;
    cursor: not-allowed;
}

.card-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 8px;
}

.info-cell {
    display: flex;
    flex-direction: column;
    min-width: 0;
}

.info-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.62;
    line-height: 1.2;
}

.info-value {
    font-size: 12px;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.proc-card.arm-missing {
    border-color: #f59e0b;
    box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.45);
}

.proc-card.arm-missing .info-value.arm-wet {
    color: #fbbf24;
}

.info-value.arm-wet {
    color: #67e8f9;
}

.info-value.arm-dry {
    color: #fbbf24;
}
"""

_STRIP_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    const root = parentElement.querySelector("#strip-root");
    if (!root) {
        return;
    }

    const cards = (data && Array.isArray(data.cards)) ? data.cards : [];
    let dragFromIndex = null;
    const slotElements = [];

    function emit(payload) {
        const nonce = Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
        setTriggerValue("action", Object.assign({}, payload, { nonce: nonce }));
    }

    function clearDragHighlights() {
        slotElements.forEach((el) => el.classList.remove("drag-over"));
    }

    function highlightSlot(slotIdx) {
        clearDragHighlights();
        if (slotIdx >= 0 && slotIdx < slotElements.length) {
            slotElements[slotIdx].classList.add("drag-over");
        }
    }

    function buildSlot(slotIdx, isEdge) {
        const slot = document.createElement("div");
        slot.className = isEdge ? "insert-slot edge" : "insert-slot";
        slot.title = "Insert Process here";
        slot.setAttribute("role", "button");
        slot.setAttribute("tabindex", "0");
        slot.setAttribute("aria-label", "Insert process at position " + (slotIdx + 1));

        const line = document.createElement("div");
        line.className = "slot-line";

        const plus = document.createElement("div");
        plus.className = "slot-plus";
        plus.textContent = "+";

        slot.appendChild(line);
        slot.appendChild(plus);

        slot.addEventListener("click", (e) => {
            e.stopPropagation();
            emit({ type: "insert", index: slotIdx });
        });

        slot.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                emit({ type: "insert", index: slotIdx });
            }
        });

        slot.addEventListener("dragover", (e) => {
            if (dragFromIndex === null) {
                return;
            }
            e.preventDefault();
            if (e.dataTransfer) {
                e.dataTransfer.dropEffect = "move";
            }
            highlightSlot(slotIdx);
        });

        slot.addEventListener("dragleave", () => {
            slot.classList.remove("drag-over");
        });

        slot.addEventListener("drop", (e) => {
            if (dragFromIndex === null) {
                return;
            }
            e.preventDefault();
            e.stopPropagation();
            const fromIdx = dragFromIndex;
            dragFromIndex = null;
            clearDragHighlights();
            emit({ type: "reorder", from_index: fromIdx, to_index: slotIdx });
        });

        slotElements.push(slot);
        return slot;
    }

    function buildInfoCell(label, value, valueClass) {
        const cell = document.createElement("div");
        cell.className = "info-cell";

        const lbl = document.createElement("span");
        lbl.className = "info-label";
        lbl.textContent = label;

        const val = document.createElement("span");
        val.className = valueClass ? ("info-value " + valueClass) : "info-value";
        val.textContent = value;
        val.title = value;

        cell.appendChild(lbl);
        cell.appendChild(val);
        return cell;
    }

    function buildCard(card) {
        const el = document.createElement("div");
        const cardClasses = ["proc-card"];
        if (card.selected) {
            cardClasses.push("selected");
        }
        if (card.arm_missing) {
            cardClasses.push("arm-missing");
        }
        el.className = cardClasses.join(" ");
        el.draggable = true;
        el.setAttribute("role", "button");
        el.setAttribute("tabindex", "0");
        el.setAttribute("aria-label", "Select process " + card.process_number);

        const header = document.createElement("div");
        header.className = "card-header";

        const titleWrap = document.createElement("div");
        titleWrap.className = "process-title";

        const grip = document.createElement("span");
        grip.className = "drag-grip";
        grip.textContent = "⋮⋮";

        const badge = document.createElement("span");
        badge.className = "process-badge";
        badge.textContent = "Process " + card.process_number;

        titleWrap.appendChild(grip);
        titleWrap.appendChild(badge);

        const actions = document.createElement("div");
        actions.className = "card-actions";

        const dupBtn = document.createElement("button");
        dupBtn.type = "button";
        dupBtn.className = "card-btn duplicate";
        dupBtn.textContent = "⧉";
        dupBtn.title = "Duplicate process";
        dupBtn.setAttribute("aria-label", "Duplicate process " + card.process_number);
        dupBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            emit({ type: "duplicate", index: card.index });
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "card-btn delete";
        delBtn.textContent = "✕";
        delBtn.title = card.can_delete ? "Delete process" : "At least one process is required";
        delBtn.setAttribute("aria-label", "Delete process " + card.process_number);
        delBtn.disabled = !card.can_delete;
        delBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (card.can_delete) {
                emit({ type: "delete", index: card.index });
            }
        });

        actions.appendChild(dupBtn);
        actions.appendChild(delBtn);

        header.appendChild(titleWrap);
        header.appendChild(actions);

        const grid = document.createElement("div");
        grid.className = "card-grid";
        grid.appendChild(
            buildInfoCell(
                card.arm_missing ? "Arm ⚠" : "Arm",
                card.arm_label,
                card.is_dry ? "arm-dry" : "arm-wet"
            )
        );
        grid.appendChild(buildInfoCell("Fluid", card.fluid_label, ""));
        grid.appendChild(buildInfoCell("RPM", card.rpm_label, ""));
        grid.appendChild(buildInfoCell("Time", card.time_label, ""));

        el.appendChild(header);
        el.appendChild(grid);

        el.addEventListener("click", () => {
            emit({ type: "select", index: card.index });
        });

        el.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                emit({ type: "select", index: card.index });
            }
        });

        el.addEventListener("dragstart", (e) => {
            dragFromIndex = card.index;
            el.classList.add("dragging");
            if (e.dataTransfer) {
                e.dataTransfer.effectAllowed = "move";
                e.dataTransfer.setData("text/plain", String(card.index));
            }
        });

        el.addEventListener("dragend", () => {
            dragFromIndex = null;
            el.classList.remove("dragging");
            clearDragHighlights();
        });

        el.addEventListener("dragover", (e) => {
            if (dragFromIndex === null) {
                return;
            }
            e.preventDefault();
            if (e.dataTransfer) {
                e.dataTransfer.dropEffect = "move";
            }
            const rect = el.getBoundingClientRect();
            const targetSlot = (e.clientX < rect.left + rect.width / 2) ? card.index : (card.index + 1);
            highlightSlot(targetSlot);
        });

        el.addEventListener("drop", (e) => {
            if (dragFromIndex === null) {
                return;
            }
            e.preventDefault();
            e.stopPropagation();
            const rect = el.getBoundingClientRect();
            const targetSlot = (e.clientX < rect.left + rect.width / 2) ? card.index : (card.index + 1);
            const fromIdx = dragFromIndex;
            dragFromIndex = null;
            el.classList.remove("dragging");
            clearDragHighlights();
            emit({ type: "reorder", from_index: fromIdx, to_index: targetSlot });
        });

        return el;
    }

    root.replaceChildren();
    if (cards.length === 0) {
        root.appendChild(buildSlot(0, true));
        return;
    }

    root.appendChild(buildSlot(0, true));
    cards.forEach((card, idx) => {
        root.appendChild(buildCard(card));
        root.appendChild(buildSlot(idx + 1, idx === cards.length - 1));
    });
}
"""


def default_new_process() -> Process:
    """Create a default dry-spin DIW process when inserting via the strip."""
    return Process(
        arm_id=0,
        flow_rate_ml_min=0.0,
        total_duration_s=5.0,
        spin_params=SpinParams(mode="Simple", rpm=1000.0),
        fluid=FluidProperties.diw(),
    )


def clone_process(proc: Process) -> Process:
    """Deep-copy a Process including SpinParams, sweep steps, and FluidProperties."""
    return Process(
        arm_id=proc.arm_id,
        flow_rate_ml_min=float(proc.flow_rate_ml_min),
        side_flow_rate_ml_min=float(proc.side_flow_rate_ml_min),
        total_duration_s=float(proc.total_duration_s),
        spin_params=SpinParams(
            mode=proc.spin_params.mode,
            rpm=float(proc.spin_params.rpm),
            start_rpm=float(proc.spin_params.start_rpm),
            end_rpm=float(proc.spin_params.end_rpm),
        ),
        start_from_center=proc.start_from_center,
        steps=[Step(pos=float(s.pos), speed=float(s.speed)) for s in proc.steps],
        fluid=proc.fluid.copy(),
    )


def build_process_cards_payload(
    processes: list[Process],
    selected_idx: int,
    *,
    available_arm_ids: Collection[int] | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable summary cards for the horizontal process strip."""
    n = len(processes)
    clamped = 0 if n == 0 else max(0, min(selected_idx, n - 1))
    valid_arms = set(available_arm_ids) if available_arm_ids is not None else None
    cards: list[dict[str, Any]] = []
    for idx, proc in enumerate(processes):
        if proc.spin_params.mode == "Speed Ramp":
            rpm_label = f"{proc.spin_params.start_rpm:.0f}→{proc.spin_params.end_rpm:.0f} RPM"
        else:
            rpm_label = f"{proc.spin_params.rpm:.0f} RPM"
        arm_missing = (
            valid_arms is not None and proc.arm_id != 0 and proc.arm_id not in valid_arms
        )
        cards.append(
            {
                "index": idx,
                "process_number": idx + 1,
                "arm_label": "Dry Spin" if proc.arm_id == 0 else f"Arm {proc.arm_id}",
                "arm_missing": arm_missing,
                "is_dry": proc.arm_id == 0,
                "fluid_label": proc.fluid.name,
                "rpm_label": rpm_label,
                "time_label": f"{proc.total_duration_s:.1f} s",
                "selected": idx == clamped,
                "can_delete": n > 1,
            }
        )
    return {"cards": cards, "selected_index": clamped}


def apply_process_strip_action(
    processes: list[Process], selected_idx: int, action: dict[str, Any]
) -> tuple[int, bool]:
    """Apply a process strip interaction event and return (new_selected_idx, structure_changed)."""
    n = len(processes)
    clamped = 0 if n == 0 else max(0, min(selected_idx, n - 1))
    act_type = action.get("type")

    if act_type == "select":
        if n == 0:
            return 0, False
        idx = max(0, min(int(action.get("index", 0)), n - 1))
        return idx, False

    if act_type == "insert":
        insert_at = max(0, min(n, int(action.get("index", n))))
        processes.insert(insert_at, default_new_process())
        return insert_at, True

    if act_type == "duplicate":
        idx = int(action.get("index", -1))
        if not (0 <= idx < n):
            return clamped, False
        processes.insert(idx + 1, clone_process(processes[idx]))
        return idx + 1, True

    if act_type == "delete":
        if n <= 1:
            return clamped, False
        idx = int(action.get("index", -1))
        if not (0 <= idx < n):
            return clamped, False
        processes.pop(idx)
        new_n = len(processes)
        if idx < clamped:
            new_sel = clamped - 1
        else:
            new_sel = min(clamped, new_n - 1)
        return max(0, new_sel), True

    if act_type == "reorder":
        from_idx = int(action.get("from_index", -1))
        to_slot = int(action.get("to_index", -1))
        if not (0 <= from_idx < n) or not (0 <= to_slot <= n):
            return clamped, False
        dest = to_slot - 1 if to_slot > from_idx else to_slot
        dest = max(0, min(n - 1, dest))
        if dest == from_idx:
            return clamped, False
        moved = processes.pop(from_idx)
        processes.insert(dest, moved)
        return dest, True

    return clamped, False


def _get_process_strip_component() -> Any:
    """Lazily register and return the singleton Streamlit v2 process strip component."""
    global _PROCESS_STRIP_COMPONENT
    if _PROCESS_STRIP_COMPONENT is None:
        import streamlit.components.v2 as components_v2

        _PROCESS_STRIP_COMPONENT = components_v2.component(
            "eos_sim_process_strip",
            html=_STRIP_HTML,
            css=_STRIP_CSS,
            js=_STRIP_JS,
            isolate_styles=True,
        )
    return _PROCESS_STRIP_COMPONENT


def render_process_strip(
    processes: list[Process],
    selected_idx: int,
    *,
    available_arm_ids: Collection[int] | None = None,
    key: str = "recipe_process_strip",
) -> dict[str, Any] | None:
    """Mount the horizontal interactive process strip and return any triggered action."""
    comp = _get_process_strip_component()
    result = comp(
        data=build_process_cards_payload(
            processes, selected_idx, available_arm_ids=available_arm_ids
        ),
        on_action_change=lambda: None,
        key=key,
    )
    action = getattr(result, "action", None)
    return action if isinstance(action, dict) else None
