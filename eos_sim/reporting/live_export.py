"""Headless MP4 and PNG exporters matching the HTML5 Live Preview & Moving Pattern canvases."""

from __future__ import annotations

from bisect import bisect_right
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from eos_sim.physics.preview import (
    LivePreviewBundle,
    PreviewFilmData,
    substep_wafer_trajectory,
)

# Exact 10-stop Viridis LUT from eos_sim.ui.live_preview
_VIRIDIS_STOPS: tuple[tuple[int, int, int], ...] = (
    (68, 1, 84),
    (72, 40, 120),
    (62, 74, 137),
    (49, 104, 142),
    (38, 130, 142),
    (31, 158, 137),
    (53, 183, 121),
    (109, 205, 89),
    (180, 222, 44),
    (253, 231, 37),
)


def _build_rgb_lut(stops: tuple[tuple[int, int, int], ...]) -> NDArray[np.uint8]:
    lut = np.zeros((256, 3), dtype=np.uint8)
    n_stops = len(stops)
    for k in range(256):
        pos = (k / 255.0) * (n_stops - 1)
        lo = min(n_stops - 2, math.floor(pos))
        frac = pos - lo
        c0 = stops[lo]
        c1 = stops[lo + 1]
        lut[k, 0] = round(c0[0] + (c1[0] - c0[0]) * frac)
        lut[k, 1] = round(c0[1] + (c1[1] - c0[1]) * frac)
        lut[k, 2] = round(c0[2] + (c1[2] - c0[2]) * frac)
    return lut


_PLASMA_STOPS: tuple[tuple[int, int, int], ...] = (
    (13, 8, 135),
    (75, 3, 161),
    (125, 3, 168),
    (168, 34, 150),
    (203, 70, 121),
    (229, 107, 93),
    (248, 148, 65),
    (253, 195, 40),
    (240, 249, 33),
)

_RDBU_STOPS: tuple[tuple[int, int, int], ...] = (
    (5, 48, 97),
    (33, 102, 172),
    (67, 147, 195),
    (146, 197, 222),
    (247, 247, 247),
    (244, 165, 130),
    (214, 96, 77),
    (178, 24, 43),
    (103, 0, 31),
)

_VIRIDIS_RGB_LUT = _build_rgb_lut(_VIRIDIS_STOPS)
_VIRIDIS_BGR_LUT = _VIRIDIS_RGB_LUT[:, ::-1].copy()
_PLASMA_BGR_LUT = _build_rgb_lut(_PLASMA_STOPS)[:, ::-1].copy()
_RDBU_BGR_LUT = _build_rgb_lut(_RDBU_STOPS)[:, ::-1].copy()

_BG_BGR = (8, 6, 5)  # #050608
_WAFER_BGR = (42, 37, 35)  # #23252a
_CYAN_BGR = (255, 232, 76)  # #4ce8ff
_ARM_ACT_BGR = (163, 153, 148)  # #9499a3
_ARM_IDLE_BGR = (122, 113, 108)  # #6c717a
_TIP_SPRAY_BGR = (0, 230, 255)  # #ffe600
_TIP_SIDE_SPRAY_BGR = (94, 63, 244)  # #f43f5e
_TIP_ACT_BGR = (0, 170, 255)  # #ffaa00
_TIP_IDLE_BGR = (140, 132, 128)  # #80848c
_GRID_BGR = (30, 26, 23)  # rgba(120,135,155,0.16) over #050608
_RING_BGR = (74, 67, 61)  # rgba(150,170,190,0.25) over #23252a


def _load_mono_font(size_px: int) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, bool]:
    size = max(8, size_px)
    candidates: list[Path] = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf")
    except Exception:
        pass
    candidates.extend(
        [
            Path("/System/Library/Fonts/Menlo.ttc"),
            Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
            Path("C:/Windows/Fonts/consola.ttf"),
            Path("C:/Windows/Fonts/cour.ttf"),
        ]
    )
    for cand in candidates:
        if cand.exists():
            try:
                return ImageFont.truetype(str(cand), size=size), True
            except Exception:
                continue
    return ImageFont.load_default(), False


def _load_sans_font(size_px: int) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, bool]:
    size = max(8, size_px)
    candidates: list[Path] = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
    except Exception:
        pass
    candidates.extend(
        [
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
        ]
    )
    for cand in candidates:
        if cand.exists():
            try:
                return ImageFont.truetype(str(cand), size=size), True
            except Exception:
                continue
    return ImageFont.load_default(), False


class _Viewport:
    """World-to-pixel viewport matching live_preview.js makeViewport."""

    def __init__(
        self,
        w: int,
        h: int,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        pad_px: float,
    ) -> None:
        uw = max(1.0, float(w) - 2.0 * float(pad_px))
        uh = max(1.0, float(h) - 2.0 * float(pad_px))
        self.scale = min(uw / (xmax - xmin), uh / (ymax - ymin))
        self.cx_world = 0.5 * (xmin + xmax)
        self.cy_world = 0.5 * (ymin + ymax)
        self.cx_px = 0.5 * float(w)
        self.cy_px = 0.5 * float(h)

    def to_x(self, x: float) -> float:
        return self.cx_px + (x - self.cx_world) * self.scale

    def to_y(self, y: float) -> float:
        return self.cy_px - (y - self.cy_world) * self.scale

    def to_pt(self, x: float, y: float) -> tuple[int, int]:
        return round(self.to_x(x)), round(self.to_y(y))


def _sample_payload_at_time(payload: dict[str, Any], t: float) -> dict[str, Any]:
    """Interpolate frame telemetry at simulation time t (matching JS sampleAtTime)."""
    frames = payload.get("frames") or {}
    times = frames.get("t") or [0.0]
    n = len(times)
    if n <= 0:
        return {
            "t": 0.0,
            "proc": 1,
            "state": "",
            "step": "",
            "pt": 0.0,
            "pd": 0.0,
            "rpm": 0.0,
            "ang": 0.0,
            "arm": 0,
            "spray": 0,
            "main_spray": 0,
            "side_spray": 0,
            "side_flow": 0.0,
            "cx": None,
            "cy": None,
            "wx": None,
            "wy": None,
            "bx": None,
            "by": None,
            "scx": None,
            "scy": None,
            "swx": None,
            "swy": None,
            "cov": 0.0,
        }

    t_clamped = max(float(times[0]), min(float(times[-1]), float(t)))
    if n == 1 or t_clamped <= float(times[0]):
        i0 = 0
    elif t_clamped >= float(times[-1]):
        i0 = n - 1
    else:
        i0 = max(0, min(n - 1, bisect_right(times, t_clamped) - 1))
    i1 = min(n - 1, i0 + 1)

    dt_frame = float(times[i1]) - float(times[i0])
    u = max(0.0, min(1.0, (t_clamped - float(times[i0])) / dt_frame)) if (i1 > i0 and dt_frame > 1e-9) else 0.0

    f_proc = frames.get("proc") or [1] * n
    f_state = frames.get("state") or [""] * n
    f_step = frames.get("step") or [""] * n
    f_pt = frames.get("pt") or [0.0] * n
    f_pd = frames.get("pd") or [0.0] * n
    f_rpm = frames.get("rpm") or [0.0] * n
    f_ang = frames.get("ang") or [0.0] * n
    f_arm = frames.get("arm") or [0] * n
    f_spray = frames.get("spray") or [0] * n
    f_main_spray = frames.get("main_spray") or f_spray
    f_side_spray = frames.get("side_spray") or [0] * n
    f_side_flow = frames.get("side_flow") or [0.0] * n
    f_cx = frames.get("cx") or [None] * n
    f_cy = frames.get("cy") or [None] * n
    f_bx = frames.get("bx") or [None] * n
    f_by = frames.get("by") or [None] * n
    f_scx = frames.get("scx") or [None] * n
    f_scy = frames.get("scy") or [None] * n
    f_cov = frames.get("cov") or [0.0] * n

    same_proc = int(f_proc[i0]) == int(f_proc[i1])
    ang0 = float(f_ang[i0] or 0.0)
    ang1 = float(f_ang[i1] or 0.0)
    ang = ang0 + (ang1 - ang0) * u if same_proc else ang0

    rpm0 = float(f_rpm[i0] or 0.0)
    rpm1 = float(f_rpm[i1] or 0.0)
    rpm = rpm0 + (rpm1 - rpm0) * u if same_proc else rpm0

    pt0 = float(f_pt[i0] or 0.0)
    pt1 = float(f_pt[i1] or 0.0)
    pt = pt0 + (pt1 - pt0) * u if (same_proc and str(f_state[i0]) == str(f_state[i1])) else pt0

    cov0 = float(f_cov[i0] or 0.0)
    cov1 = float(f_cov[i1] or 0.0)
    cov = cov0 + (cov1 - cov0) * u

    side_flow0 = float(f_side_flow[i0] or 0.0) if i0 < len(f_side_flow) else 0.0
    side_flow1 = float(f_side_flow[i1] or 0.0) if i1 < len(f_side_flow) else side_flow0
    side_flow = side_flow0 + (side_flow1 - side_flow0) * u if same_proc else side_flow0

    def _interp_pair(arr_x: list[Any], arr_y: list[Any]) -> tuple[float | None, float | None]:
        x0 = float(arr_x[i0]) if (i0 < len(arr_x) and arr_x[i0] is not None) else None
        y0 = float(arr_y[i0]) if (i0 < len(arr_y) and arr_y[i0] is not None) else None
        x1 = float(arr_x[i1]) if (i1 < len(arr_x) and arr_x[i1] is not None) else None
        y1 = float(arr_y[i1]) if (i1 < len(arr_y) and arr_y[i1] is not None) else None
        if (
            same_proc
            and int(f_arm[i0]) == int(f_arm[i1])
            and x0 is not None
            and y0 is not None
            and x1 is not None
            and y1 is not None
        ):
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        return x0, y0

    cx, cy = _interp_pair(f_cx, f_cy)
    bx, by = _interp_pair(f_bx, f_by)
    scx, scy = _interp_pair(f_scx, f_scy)

    wx: float | None = None
    wy: float | None = None
    if cx is not None and cy is not None:
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        wx = cx * cos_a + cy * sin_a
        wy = -cx * sin_a + cy * cos_a

    swx: float | None = None
    swy: float | None = None
    if scx is not None and scy is not None:
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        swx = scx * cos_a + scy * sin_a
        swy = -scx * sin_a + scy * cos_a

    main_spray = int(f_main_spray[i0] or 0) if i0 < len(f_main_spray) else int(f_spray[i0] or 0)
    side_spray = int(f_side_spray[i0] or 0) if i0 < len(f_side_spray) else 0

    return {
        "t": t_clamped,
        "proc": int(f_proc[i0] or 1),
        "state": str(f_state[i0] or ""),
        "step": str(f_step[i0] or ""),
        "pt": pt,
        "pd": float(f_pd[i0] or 0.0),
        "rpm": rpm,
        "ang": ang,
        "arm": int(f_arm[i0] or 0),
        "spray": int(f_spray[i0] or 0),
        "main_spray": main_spray,
        "side_spray": side_spray,
        "side_flow": side_flow,
        "cx": cx,
        "cy": cy,
        "wx": wx,
        "wy": wy,
        "bx": bx,
        "by": by,
        "scx": scx,
        "scy": scy,
        "swx": swx,
        "swy": swy,
        "cov": cov,
    }


def _substep_wafer_trajectory(
    payload: dict[str, Any], *, channel: Literal["main", "side"] = "main"
) -> tuple[list[float], list[float], list[int]]:
    """Build angularly sub-stepped wafer-frame trajectory matching live_preview.js."""
    frames = payload.get("frames") or {}
    wafer = payload.get("wafer") or {}
    r_mm = float(wafer.get("radius_mm", 150.0))
    if channel == "side":
        f_spr = frames.get("side_spray") or ()
        f_x = frames.get("scx") or ()
        f_y = frames.get("scy") or ()
    else:
        f_spr = frames.get("main_spray") or frames.get("spray") or ()
        f_x = frames.get("cx") or ()
        f_y = frames.get("cy") or ()
    return substep_wafer_trajectory(
        frames.get("proc") or (),
        f_spr,
        frames.get("ang") or (),
        f_x,
        f_y,
        wafer_radius_mm=r_mm,
    )


def _draw_side_tip_bgr(
    canvas: NDArray[np.uint8],
    pt: tuple[int, int],
    radius_px: int,
    outline_thick: int,
) -> None:
    cv2.circle(canvas, pt, radius_px, _TIP_SIDE_SPRAY_BGR, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt, radius_px, (255, 255, 255), thickness=outline_thick, lineType=cv2.LINE_AA)


def _draw_notch_bgr(
    img_bgr: NDArray[np.uint8],
    vp: _Viewport,
    radius_mm: float,
    depth_mm: float,
    half_w_mm: float,
    angle_rad: float,
) -> None:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    pts_world = (
        (radius_mm, 0.0),
        (radius_mm - depth_mm, half_w_mm),
        (radius_mm - depth_mm, -half_w_mm),
    )
    pts_px = []
    for x0, y0 in pts_world:
        xw = x0 * c - y0 * s
        yw = x0 * s + y0 * c
        pts_px.append([round(vp.to_x(xw)), round(vp.to_y(yw))])
    poly = np.array(pts_px, dtype=np.int32).reshape((-1, 1, 2))
    thick = max(1, round(max(1.3, vp.scale * 1.4)))
    cv2.polylines(img_bgr, [poly], isClosed=True, color=_CYAN_BGR, thickness=thick, lineType=cv2.LINE_AA)


def _draw_hud_and_badge(
    img_bgr: NDArray[np.uint8],
    hud_lines: list[str],
    badge_text: str,
    scale_ui: float,
) -> NDArray[np.uint8]:
    """Render top-left monospace HUD lines and top-right badge using Pillow."""
    w = img_bgr.shape[1]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    hud_font, has_ttf_hud = _load_mono_font(round(12 * scale_ui))
    badge_font, has_ttf_badge = _load_sans_font(round(11 * scale_ui))

    for li, line in enumerate(hud_lines):
        x = 12.0 * scale_ui
        y = (20.0 + li * 16.0) * scale_ui
        if has_ttf_hud:
            draw.text((x, y), line, font=hud_font, fill=(238, 244, 250, 255), anchor="ls")
        else:
            draw.text((x, y - 10.0 * scale_ui), line, font=hud_font, fill=(238, 244, 250, 255))

    if badge_text:
        pad_x = 6.0 * scale_ui
        pad_y = 2.0 * scale_ui
        bbox = draw.textbbox((0, 0), badge_text, font=badge_font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
        bx1 = w - 10.0 * scale_ui
        bx0 = bx1 - tw - 2.0 * pad_x
        by0 = 7.0 * scale_ui
        by1 = by0 + th + 2.0 * pad_y + 2.0 * scale_ui
        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=max(2, round(4 * scale_ui)),
            fill=(5, 6, 8, 184),
        )
        tx = bx0 + pad_x
        ty = by0 + pad_y
        if has_ttf_badge:
            draw.text((tx, ty), badge_text, font=badge_font, fill=(154, 166, 180, 255))
        else:
            draw.text((tx, ty), badge_text, font=badge_font, fill=(154, 166, 180, 255))

    composed = Image.alpha_composite(pil_img, overlay).convert("RGB")
    out_bgr: NDArray[np.uint8] = np.asarray(
        cv2.cvtColor(np.asarray(composed, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        dtype=np.uint8,
    )
    return out_bgr


def _draw_dashed_circle_bgr(
    img_bgr: NDArray[np.uint8],
    cx: int,
    cy: int,
    radius_px: float,
    color_bgr: tuple[int, int, int],
    thickness: int,
    dash_px: float,
) -> None:
    if radius_px <= 1.0:
        return
    circumference = 2.0 * math.pi * radius_px
    n_seg = max(12, round(circumference / max(2.0, 2.0 * dash_px)))
    for s_idx in range(n_seg):
        a0 = (2.0 * math.pi * s_idx) / n_seg
        a1 = (2.0 * math.pi * (s_idx + 0.5)) / n_seg
        p0 = (round(cx + radius_px * math.cos(a0)), round(cy + radius_px * math.sin(a0)))
        p1 = (round(cx + radius_px * math.cos(a1)), round(cy + radius_px * math.sin(a1)))
        cv2.line(img_bgr, p0, p1, color_bgr, thickness=thickness, lineType=cv2.LINE_AA)


def _unwrap_preview_payload(
    payload: LivePreviewBundle | dict[str, Any], *, include_film: bool
) -> tuple[dict[str, Any], PreviewFilmData | None]:
    if isinstance(payload, LivePreviewBundle):
        payload_dict = {
            "recipe_name": payload.recipe_name,
            "spin_dir": payload.spin_dir,
            "total_duration_s": payload.total_duration_s,
            "wafer": payload.wafer,
            "arms": payload.arms,
            "frames": payload.frames,
        }
        film_obj = payload.film if include_film else None
        return payload_dict, film_obj
    raw_film = payload.get("film") if include_film else None
    film_obj = PreviewFilmData.from_dict(raw_film) if isinstance(raw_film, dict) else None
    return payload, film_obj


def _validate_video_params(
    playback_speed: float,
    output_fps: float,
    frame_size: tuple[int, int],
) -> tuple[float, float, int, int]:
    speed = float(playback_speed)
    fps = float(output_fps)
    if speed <= 0.0:
        raise ValueError(f"playback_speed must be > 0, got {playback_speed}")
    if fps <= 0.0:
        raise ValueError(f"output_fps must be > 0, got {output_fps}")
    w, h = frame_size[0], frame_size[1]
    if w <= 0 or h <= 0:
        raise ValueError(f"frame_size dimensions must be > 0, got {frame_size}")
    return speed, fps, w, h


def _build_sim_times(total_dur: float, speed: float, fps: float) -> list[float]:
    if total_dur <= 0.0:
        return [0.0]
    real_dur = total_dur / speed
    n_frames = max(2, round(real_dur * fps) + 1)
    sim_times = [min(total_dur, (k * speed) / fps) for k in range(n_frames)]
    if sim_times[-1] < total_dur - 1e-6:
        sim_times.append(total_dur)
    return sim_times


def _lookup_film_frame_idx(film_times: list[float], t_val: float) -> int:
    if len(film_times) == 1 or t_val <= film_times[0]:
        return 0
    if t_val >= film_times[-1]:
        return len(film_times) - 1
    return max(0, min(len(film_times) - 1, bisect_right(film_times, t_val) - 1))


def _compute_disc_roi(
    ox: int,
    oy: int,
    r_px: int,
    w: int,
    h: int,
) -> tuple[int, int, int, int, NDArray[np.bool_] | None]:
    x0_roi = max(0, ox - r_px)
    y0_roi = max(0, oy - r_px)
    x1_roi = min(w, ox + r_px)
    y1_roi = min(h, oy + r_px)
    roi_w = max(0, x1_roi - x0_roi)
    roi_h = max(0, y1_roi - y0_roi)
    disc_mask_roi: NDArray[np.bool_] | None = None
    if roi_w > 0 and roi_h > 0:
        yy_roi, xx_roi = np.ogrid[y0_roi:y1_roi, x0_roi:x1_roi]
        disc_mask_roi = ((xx_roi - ox) ** 2 + (yy_roi - oy) ** 2) <= (r_px * r_px)
    return x0_roi, y0_roi, x1_roi, y1_roi, disc_mask_roi


def _quantized_slice_to_bgr_and_alpha(
    q_slice: NDArray[np.uint8],
    diam: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    wet_small = (q_slice > 0).astype(np.float32)
    lut_idx = np.where(
        q_slice > 0,
        np.clip(np.rint(((q_slice.astype(np.float32) - 1.0) / 254.0) * 255.0), 0, 255).astype(
            np.uint8
        ),
        0,
    )
    bgr_small = _VIRIDIS_BGR_LUT[lut_idx]
    bgr_resized = np.asarray(
        cv2.resize(bgr_small, (diam, diam), interpolation=cv2.INTER_LINEAR),
        dtype=np.uint8,
    )
    alpha_resized = np.asarray(
        cv2.resize(wet_small, (diam, diam), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    return bgr_resized, alpha_resized


def _blend_film_onto_frame(
    frame: NDArray[np.uint8],
    film_bgr: NDArray[np.uint8],
    film_wet: NDArray[np.bool_],
    ox: int,
    oy: int,
    r_px: int,
    x0_roi: int,
    y0_roi: int,
    x1_roi: int,
    y1_roi: int,
    disc_mask_roi: NDArray[np.bool_],
    alpha: float = 232.0 / 255.0,
) -> None:
    sx0 = x0_roi - (ox - r_px)
    sy0 = y0_roi - (oy - r_px)
    sx1 = sx0 + (x1_roi - x0_roi)
    sy1 = sy0 + (y1_roi - y0_roi)
    film_crop = film_bgr[sy0:sy1, sx0:sx1]
    blend_mask = disc_mask_roi & film_wet[sy0:sy1, sx0:sx1]
    if np.any(blend_mask):
        roi = frame[y0_roi:y1_roi, x0_roi:x1_roi]
        roi[blend_mask] = (
            roi[blend_mask].astype(np.float32) * (1.0 - alpha)
            + film_crop[blend_mask].astype(np.float32) * alpha
        ).astype(np.uint8)


def render_live_preview_video_mp4(
    filepath: str | Path,
    payload: LivePreviewBundle | dict[str, Any],
    *,
    show_film: bool = True,
    playback_speed: float = 1.0,
    output_fps: float = 30.0,
    frame_size: tuple[int, int] = (840, 624),
) -> Path:
    """Export the left Live Recipe Simulation (Chamber Frame) canvas to an MP4 matching live UI settings."""
    speed, fps, w, h = _validate_video_params(playback_speed, output_fps, frame_size)

    payload_dict, film_obj = _unwrap_preview_payload(payload, include_film=show_film)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    scale_ui = float(h) / 410.0
    vp = _Viewport(w, h, -350.0, 350.0, -280.0, 240.0, 14.0 * scale_ui)
    wafer = payload_dict.get("wafer") or {}
    r_mm = float(wafer.get("radius_mm", 150.0))
    notch_depth = float(wafer.get("notch_depth_mm", 15.0))
    notch_half_w = float(wafer.get("notch_half_width_mm", 7.5))
    arms = payload_dict.get("arms") or []

    # Pre-render static chamber grid background once
    bg_bgr = np.full((h, w, 3), _BG_BGR, dtype=np.uint8)
    y_top_grid = round(vp.to_y(230.0))
    y_bot_grid = round(vp.to_y(-270.0))
    x_left_grid = round(vp.to_x(-340.0))
    x_right_grid = round(vp.to_x(340.0))
    for gx in range(-300, 301, 100):
        px = round(vp.to_x(float(gx)))
        cv2.line(bg_bgr, (px, y_top_grid), (px, y_bot_grid), _GRID_BGR, thickness=1)
    for gy in range(-200, 201, 100):
        py = round(vp.to_y(float(gy)))
        cv2.line(bg_bgr, (x_left_grid, py), (x_right_grid, py), _GRID_BGR, thickness=1)

    # Tick labels via Pillow
    tick_font, has_ttf_tick = _load_mono_font(round(10 * scale_ui))
    bg_pil = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    tick_overlay = Image.new("RGBA", bg_pil.size, (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tick_overlay)
    tick_fill = (160, 175, 195, 115)
    for gx in range(-300, 301, 100):
        tx = vp.to_x(float(gx)) - 10.0 * scale_ui
        ty = vp.to_y(-275.0) + 9.0 * scale_ui
        if has_ttf_tick:
            tdraw.text((tx, ty), str(gx), font=tick_font, fill=tick_fill, anchor="ls")
        else:
            tdraw.text((tx, ty - 8.0 * scale_ui), str(gx), font=tick_font, fill=tick_fill)
    for gy in range(-200, 201, 100):
        tx = vp.to_x(-345.0)
        ty = vp.to_y(float(gy)) + 3.0 * scale_ui
        if has_ttf_tick:
            tdraw.text((tx, ty), str(gy), font=tick_font, fill=tick_fill, anchor="ls")
        else:
            tdraw.text((tx, ty - 8.0 * scale_ui), str(gy), font=tick_font, fill=tick_fill)
    bg_composed = Image.alpha_composite(bg_pil, tick_overlay).convert("RGB")
    static_bg_bgr: NDArray[np.uint8] = np.asarray(
        cv2.cvtColor(np.asarray(bg_composed, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        dtype=np.uint8,
    )

    ox, oy = vp.to_pt(0.0, 0.0)
    r_px = max(2, round(r_mm * vp.scale))
    rim_thick = max(1, round(2.0 * scale_ui))
    center_dot_r = max(2, round(3.2 * scale_ui))
    arm_thick = max(2, round(4.6 * scale_ui))

    # Decode optional liquid film keyframes via typed PreviewFilmData
    film_gn = 0
    film_times: list[float] = []
    film_angs: list[float] = []
    film_arr: NDArray[np.uint8] | None = None
    if film_obj is not None:
        decoded = film_obj.decode_film_frames()
        if decoded is not None:
            film_gn = film_obj.gn
            film_times = list(film_obj.times)
            film_angs = list(film_obj.angs)
            film_arr = decoded

    # Precompute wafer disc ROI bounds and circular clip mask for film blending
    x0_roi, y0_roi, x1_roi, y1_roi, disc_mask_roi = _compute_disc_roi(ox, oy, r_px, w, h)

    cached_film_idx = -1
    cached_film_bgr_full: NDArray[np.uint8] | None = None
    cached_film_wet_full: NDArray[np.bool_] | None = None

    total_dur = max(0.0, float(payload_dict.get("total_duration_s", 0.0)))
    sim_times = _build_sim_times(total_dur, speed, fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {path}")

    try:
        for t_sim in sim_times:
            frame = static_bg_bgr.copy()
            s = _sample_payload_at_time(payload_dict, t_sim)
            ang = float(s["ang"])

            # Wafer disc
            cv2.circle(frame, (ox, oy), r_px, _WAFER_BGR, thickness=-1, lineType=cv2.LINE_AA)

            # Film overlay when show_film is True
            if show_film and film_arr is not None and film_times and disc_mask_roi is not None:
                f_idx = _lookup_film_frame_idx(film_times, float(s["t"]))

                if f_idx != cached_film_idx or cached_film_bgr_full is None or cached_film_wet_full is None:
                    diam = max(2, 2 * r_px)
                    bgr_resized, alpha_resized = _quantized_slice_to_bgr_and_alpha(
                        film_arr[f_idx], diam
                    )
                    film_ang = film_angs[f_idx] if f_idx < len(film_angs) else ang
                    rot_mat = cv2.getRotationMatrix2D((diam * 0.5, diam * 0.5), math.degrees(film_ang), 1.0)
                    bgr_rot = cv2.warpAffine(
                        bgr_resized, rot_mat, (diam, diam), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
                    )
                    alpha_rot = cv2.warpAffine(
                        alpha_resized, rot_mat, (diam, diam), flags=cv2.INTER_LINEAR, borderValue=0.0
                    )
                    cached_film_bgr_full = np.asarray(bgr_rot, dtype=np.uint8)
                    cached_film_wet_full = alpha_rot > 0.25
                    cached_film_idx = f_idx

                if cached_film_bgr_full is not None and cached_film_wet_full is not None:
                    _blend_film_onto_frame(
                        frame,
                        cached_film_bgr_full,
                        cached_film_wet_full,
                        ox,
                        oy,
                        r_px,
                        x0_roi,
                        y0_roi,
                        x1_roi,
                        y1_roi,
                        disc_mask_roi,
                    )

            # Wafer rim, center dot, rotating notch
            cv2.circle(frame, (ox, oy), r_px, _CYAN_BGR, thickness=rim_thick, lineType=cv2.LINE_AA)
            cv2.circle(frame, (ox, oy), center_dot_r, _CYAN_BGR, thickness=-1, lineType=cv2.LINE_AA)
            _draw_notch_bgr(frame, vp, r_mm, notch_depth, notch_half_w, ang)

            # Dispense arms (single and Y-branch dual-nozzle)
            active_arm = int(s["arm"])
            is_main_spraying = int(s["main_spray"]) == 1
            is_side_spraying = int(s["side_spray"]) == 1
            cx_val = s["cx"]
            cy_val = s["cy"]
            for arm in arms:
                arm_id = int(arm["arm_id"])
                pivot = arm["pivot_mm"]
                home = arm["home_mm"]
                is_act = (arm_id == active_arm) and (cx_val is not None) and (cy_val is not None)
                tip_x = float(cx_val) if is_act else float(home[0])
                tip_y = float(cy_val) if is_act else float(home[1])

                p_pt = vp.to_pt(float(pivot[0]), float(pivot[1]))
                t_pt = vp.to_pt(tip_x, tip_y)
                arm_col = _ARM_ACT_BGR if is_act else _ARM_IDLE_BGR
                cv2.line(
                    frame,
                    p_pt,
                    t_pt,
                    arm_col,
                    thickness=arm_thick,
                    lineType=cv2.LINE_AA,
                )

                side_geo = arm.get("side_nozzle")
                if isinstance(side_geo, dict):
                    h_br = side_geo.get("home_branch_mm")
                    h_sd = side_geo.get("home_side_mm")
                    if h_br is not None and h_sd is not None:
                        bx_val = float(s["bx"]) if (is_act and s["bx"] is not None) else float(h_br[0])
                        by_val = float(s["by"]) if (is_act and s["by"] is not None) else float(h_br[1])
                        sx_val = float(s["scx"]) if (is_act and s["scx"] is not None) else float(h_sd[0])
                        sy_val = float(s["scy"]) if (is_act and s["scy"] is not None) else float(h_sd[1])
                        cv2.line(
                            frame,
                            vp.to_pt(bx_val, by_val),
                            vp.to_pt(sx_val, sy_val),
                            arm_col,
                            thickness=max(2, round(3.8 * scale_ui)),
                            lineType=cv2.LINE_AA,
                        )
                        side_r = max(2, round((6.5 if is_act else 5.2) * scale_ui))
                        if is_act and is_side_spraying:
                            side_col = _TIP_SIDE_SPRAY_BGR
                        elif is_act:
                            side_col = _TIP_ACT_BGR
                        else:
                            side_col = _TIP_IDLE_BGR
                        cv2.circle(
                            frame,
                            vp.to_pt(sx_val, sy_val),
                            side_r,
                            side_col,
                            thickness=-1,
                            lineType=cv2.LINE_AA,
                        )

                tip_r = max(3, round((7.5 if is_act else 6.0) * scale_ui))
                if is_act and is_main_spraying:
                    tip_col = _TIP_SPRAY_BGR
                elif is_act:
                    tip_col = _TIP_ACT_BGR
                else:
                    tip_col = _TIP_IDLE_BGR
                cv2.circle(frame, t_pt, tip_r, tip_col, thickness=-1, lineType=cv2.LINE_AA)

            hud_lines = [
                f"Time: {s['t']:.2f}s",
                f"Process: {s['proc']}",
                f"State: {s['state']}",
                f"Step: {s['step'] or '-'}",
                f"Process Time: {s['pt']:.2f}s / {s['pd']:.2f}s",
                f"RPM: {round(s['rpm'])}",
            ]
            frame = _draw_hud_and_badge(
                frame,
                hud_lines,
                "Live Recipe Simulation (Chamber Frame)",
                scale_ui,
            )
            writer.write(frame)
    finally:
        writer.release()

    return path


def _format_tick_val(val: float) -> str:
    if abs(val) < 1e-9:
        return "0"
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 10.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def render_live_liquid_film_video_mp4(
    filepath: str | Path,
    payload: LivePreviewBundle | dict[str, Any],
    *,
    playback_speed: float = 1.0,
    output_fps: float = 30.0,
    frame_size: tuple[int, int] = (840, 624),
) -> Path:
    """Export the 2D Liquid Film (Wafer Frame) canvas to an MP4 matching the live UI panel."""
    speed, fps, w, h = _validate_video_params(playback_speed, output_fps, frame_size)

    payload_dict, film_obj = _unwrap_preview_payload(payload, include_film=True)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    scale_ui = float(h) / 410.0
    cb_margin_r = 72.0 * scale_ui
    plot_w = max(120.0 * scale_ui, float(w) - cb_margin_r)
    wafer = payload_dict.get("wafer") or {}
    r_mm = float(wafer.get("radius_mm", 150.0))
    vp = _Viewport(
        round(plot_w),
        h,
        -r_mm * 1.12,
        r_mm * 1.12,
        -r_mm * 1.12,
        r_mm * 1.12,
        16.0 * scale_ui,
    )

    # Pre-render static wafer-frame grid, colorbar, and labels once
    bg_bgr = np.full((h, w, 3), _BG_BGR, dtype=np.uint8)
    y_bot_grid = round(vp.to_y(-r_mm * 1.05))
    y_top_grid = round(vp.to_y(r_mm * 1.05))
    x_left_grid = round(vp.to_x(-r_mm * 1.05))
    x_right_grid = round(vp.to_x(r_mm * 1.05))
    ticks = (-100, -50, 0, 50, 100)
    for g in ticks:
        if abs(g) <= r_mm:
            px = round(vp.to_x(float(g)))
            cv2.line(bg_bgr, (px, y_top_grid), (px, y_bot_grid), _GRID_BGR, thickness=1)
            py = round(vp.to_y(float(g)))
            cv2.line(bg_bgr, (x_left_grid, py), (x_right_grid, py), _GRID_BGR, thickness=1)

    cb_x = round(plot_w + 10.0 * scale_ui)
    cb_w = max(6, round(14.0 * scale_ui))
    cb_top = round(44.0 * scale_ui)
    cb_bot = round(float(h) - 24.0 * scale_ui)
    cb_h = max(round(40.0 * scale_ui), cb_bot - cb_top)
    cb_bot = cb_top + cb_h
    steps = 64
    for si in range(steps):
        frac = 1.0 - (si / float(steps - 1))
        lut_idx = min(255, max(0, round(frac * 255.0)))
        col_bgr = tuple(int(c) for c in _VIRIDIS_BGR_LUT[lut_idx])
        y0_s = round(cb_top + (si / float(steps)) * cb_h)
        y1_s = max(y0_s + 1, round(cb_top + ((si + 1) / float(steps)) * cb_h))
        cv2.rectangle(bg_bgr, (cb_x, y0_s), (cb_x + cb_w, y1_s), col_bgr, thickness=-1)
    cv2.rectangle(bg_bgr, (cb_x, cb_top), (cb_x + cb_w, cb_bot), (80, 66, 58), thickness=max(1, round(scale_ui)))

    tick_font, has_ttf_tick = _load_mono_font(round(10 * scale_ui))
    bg_pil = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    tick_overlay = Image.new("RGBA", bg_pil.size, (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tick_overlay)
    tick_fill = (160, 175, 195, 115)
    for g in ticks:
        if abs(g) <= r_mm:
            tx = vp.to_x(float(g)) - 10.0 * scale_ui
            ty = vp.to_y(-r_mm * 1.06) + 9.0 * scale_ui
            if has_ttf_tick:
                tdraw.text((tx, ty), str(g), font=tick_font, fill=tick_fill, anchor="ls")
            else:
                tdraw.text((tx, ty - 8.0 * scale_ui), str(g), font=tick_font, fill=tick_fill)
            tx_y = vp.to_x(-r_mm * 1.09)
            ty_y = vp.to_y(float(g)) + 3.0 * scale_ui
            if has_ttf_tick:
                tdraw.text((tx_y, ty_y), str(g), font=tick_font, fill=tick_fill, anchor="ls")
            else:
                tdraw.text((tx_y, ty_y - 8.0 * scale_ui), str(g), font=tick_font, fill=tick_fill)

    cb_label_fill = (197, 206, 216, 255)
    vmax_um = film_obj.vmax_um if film_obj is not None else 10.0
    if has_ttf_tick:
        tdraw.text((cb_x, cb_top - 6.0 * scale_ui), "um", font=tick_font, fill=cb_label_fill, anchor="ls")
    else:
        tdraw.text((cb_x, cb_top - 16.0 * scale_ui), "um", font=tick_font, fill=cb_label_fill)
    n_ticks = 4
    for ti in range(n_ticks + 1):
        frac = ti / float(n_ticks)
        val = vmax_um * (1.0 - frac)
        ty = cb_top + frac * cb_h + 3.0 * scale_ui
        tx = cb_x + cb_w + 5.0 * scale_ui
        lbl = _format_tick_val(val)
        if has_ttf_tick:
            tdraw.text((tx, ty), lbl, font=tick_font, fill=cb_label_fill, anchor="ls")
        else:
            tdraw.text((tx, ty - 8.0 * scale_ui), lbl, font=tick_font, fill=cb_label_fill)

    bg_composed = Image.alpha_composite(bg_pil, tick_overlay).convert("RGB")
    static_bg_bgr: NDArray[np.uint8] = np.asarray(
        cv2.cvtColor(np.asarray(bg_composed, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        dtype=np.uint8,
    )

    ox, oy = vp.to_pt(0.0, 0.0)
    r_px = max(2, round(r_mm * vp.scale))
    rim_thick = max(1, round(1.8 * scale_ui))

    film_gn = 0
    film_times: list[float] = []
    film_wet_arr: tuple[float, ...] = ()
    film_min_arr: tuple[float, ...] = ()
    film_max_arr: tuple[float, ...] = ()
    film_mean_arr: tuple[float, ...] = ()
    film_arr: NDArray[np.uint8] | None = None
    flipped_wafer_mask: NDArray[np.bool_] | None = None
    if film_obj is not None:
        decoded = film_obj.decode_film_frames()
        if decoded is not None:
            film_gn = film_obj.gn
            film_times = list(film_obj.times)
            film_wet_arr = film_obj.wet_coverage_pct
            film_min_arr = film_obj.min_thickness_um
            film_max_arr = film_obj.max_thickness_um
            film_mean_arr = film_obj.mean_thickness_um
            film_arr = decoded
            cell_world = (2.0 * r_mm) / float(film_gn)
            wx_centers = -r_mm + (np.arange(film_gn, dtype=np.float64) + 0.5) * cell_world
            wy_centers = r_mm - (np.arange(film_gn, dtype=np.float64) + 0.5) * cell_world
            wx_g, wy_g = np.meshgrid(wx_centers, wy_centers, indexing="xy")
            flipped_wafer_mask = (wx_g * wx_g + wy_g * wy_g) <= (r_mm * r_mm)

    x0_roi, y0_roi, x1_roi, y1_roi, disc_mask_roi = _compute_disc_roi(ox, oy, r_px, w, h)

    cached_film_idx = -1
    cached_film_bgr_full: NDArray[np.uint8] | None = None
    cached_film_wet_full: NDArray[np.bool_] | None = None
    cached_front_segs: list[tuple[tuple[int, int], tuple[int, int]]] = []

    total_dur = max(0.0, float(payload_dict.get("total_duration_s", 0.0)))
    sim_times = _build_sim_times(total_dur, speed, fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {path}")

    try:
        for t_sim in sim_times:
            frame = static_bg_bgr.copy()
            s = _sample_payload_at_time(payload_dict, t_sim)

            cv2.circle(frame, (ox, oy), r_px, _WAFER_BGR, thickness=-1, lineType=cv2.LINE_AA)

            f_idx = -1
            has_film = False
            if film_arr is not None and film_times and disc_mask_roi is not None:
                f_idx = _lookup_film_frame_idx(film_times, float(s["t"]))
                has_film = True

                if f_idx != cached_film_idx or cached_film_bgr_full is None or cached_film_wet_full is None:
                    q_slice = film_arr[f_idx]
                    diam = max(2, 2 * r_px)
                    bgr_resized, alpha_resized = _quantized_slice_to_bgr_and_alpha(q_slice, diam)
                    cached_film_bgr_full = bgr_resized
                    cached_film_wet_full = alpha_resized > 0.25

                    cached_front_segs = []
                    wet_pct_chk = float(film_wet_arr[f_idx]) if f_idx < len(film_wet_arr) else 0.0
                    if 0.0 < wet_pct_chk < 100.0 and flipped_wafer_mask is not None and film_gn > 1:
                        wet_grid = (q_slice > 0) & flipped_wafer_mask
                        dry_grid = (q_slice == 0) & flipped_wafer_mask
                        cell_px = (2.0 * float(r_px)) / float(film_gn)
                        x0_disc = float(ox - r_px)
                        y0_disc = float(oy - r_px)
                        v_edges = (wet_grid[:, :-1] & dry_grid[:, 1:]) | (dry_grid[:, :-1] & wet_grid[:, 1:])
                        v_rows, v_cols = np.nonzero(v_edges)
                        for r_i, c_i in zip(v_rows.tolist(), v_cols.tolist()):
                            ex = round(x0_disc + (c_i + 1) * cell_px)
                            ey0 = round(y0_disc + r_i * cell_px)
                            ey1 = round(y0_disc + (r_i + 1) * cell_px)
                            cached_front_segs.append(((ex, ey0), (ex, ey1)))
                        h_edges = (wet_grid[:-1, :] & dry_grid[1:, :]) | (dry_grid[:-1, :] & wet_grid[1:, :])
                        h_rows, h_cols = np.nonzero(h_edges)
                        for r_i, c_i in zip(h_rows.tolist(), h_cols.tolist()):
                            ey = round(y0_disc + (r_i + 1) * cell_px)
                            ex0 = round(x0_disc + c_i * cell_px)
                            ex1 = round(x0_disc + (c_i + 1) * cell_px)
                            cached_front_segs.append(((ex0, ey), (ex1, ey)))

                    cached_film_idx = f_idx

                if cached_film_bgr_full is not None and cached_film_wet_full is not None:
                    _blend_film_onto_frame(
                        frame,
                        cached_film_bgr_full,
                        cached_film_wet_full,
                        ox,
                        oy,
                        r_px,
                        x0_roi,
                        y0_roi,
                        x1_roi,
                        y1_roi,
                        disc_mask_roi,
                    )

                if cached_front_segs:
                    front_thick = max(1, round(max(1.5, 2.0 * scale_ui)))
                    for p0, p1 in cached_front_segs:
                        cv2.line(frame, p0, p1, (48, 59, 255), thickness=front_thick, lineType=cv2.LINE_AA)

            # Wafer edge rim
            cv2.circle(frame, (ox, oy), r_px, (188, 180, 174), thickness=rim_thick, lineType=cv2.LINE_AA)

            # Active Nozzle markers in wafer frame (no trajectory)
            if s["wx"] is not None and s["wy"] is not None and int(s["main_spray"]) == 1:
                n_pt = vp.to_pt(float(s["wx"]), float(s["wy"]))
                noz_r = max(3, round(5.8 * scale_ui))
                cv2.circle(frame, n_pt, noz_r, (0, 149, 255), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(
                    frame,
                    n_pt,
                    noz_r,
                    (255, 255, 255),
                    thickness=max(1, round(1.6 * scale_ui)),
                    lineType=cv2.LINE_AA,
                )
            if s["swx"] is not None and s["swy"] is not None and int(s["side_spray"]) == 1:
                _draw_side_tip_bgr(
                    frame,
                    vp.to_pt(float(s["swx"]), float(s["swy"])),
                    max(2, round(5.0 * scale_ui)),
                    max(1, round(1.4 * scale_ui)),
                )

            wet_pct = float(film_wet_arr[f_idx]) if (has_film and f_idx < len(film_wet_arr)) else 0.0
            min_um = float(film_min_arr[f_idx]) if (has_film and f_idx < len(film_min_arr)) else 0.0
            max_um = float(film_max_arr[f_idx]) if (has_film and f_idx < len(film_max_arr)) else 0.0
            mean_um = float(film_mean_arr[f_idx]) if (has_film and f_idx < len(film_mean_arr)) else 0.0
            hud_lines = [
                f"Time: {s['t']:.2f}s | {round(s['rpm'])} RPM",
                f"Wet Coverage: {wet_pct:.1f}%",
                f"Min Thickness: {min_um:.2f} um",
                f"Max Thickness: {max_um:.2f} um",
                f"Mean Thickness: {mean_um:.2f} um",
            ]
            frame = _draw_hud_and_badge(frame, hud_lines, "Liquid Film", scale_ui)
            writer.write(frame)
    finally:
        writer.release()

    return path


def render_live_moving_pattern_png(
    filepath: str | Path,
    payload: LivePreviewBundle | dict[str, Any],
    *,
    image_size: tuple[int, int] = (840, 624),
) -> Path:
    """Export the final Moving Pattern (Wafer Frame) PNG matching the live Moving Pattern canvas."""
    w, h = image_size[0], image_size[1]
    if w <= 0 or h <= 0:
        raise ValueError(f"image_size dimensions must be > 0, got {image_size}")

    payload_dict, _ = _unwrap_preview_payload(payload, include_film=False)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    scale_ui = float(h) / 410.0
    vp = _Viewport(w, h, -175.0, 175.0, -175.0, 175.0, 14.0 * scale_ui)
    wafer = payload_dict.get("wafer") or {}
    r_mm = float(wafer.get("radius_mm", 150.0))
    notch_depth = float(wafer.get("notch_depth_mm", 15.0))
    notch_half_w = float(wafer.get("notch_half_width_mm", 7.5))

    img: NDArray[np.uint8] = np.full((h, w, 3), _BG_BGR, dtype=np.uint8)
    ox, oy = vp.to_pt(0.0, 0.0)
    r_px = max(2, round(r_mm * vp.scale))
    rim_thick = max(1, round(2.0 * scale_ui))

    # Wafer disc + rim
    cv2.circle(img, (ox, oy), r_px, _WAFER_BGR, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ox, oy), r_px, _CYAN_BGR, thickness=rim_thick, lineType=cv2.LINE_AA)

    # Faint dashed concentric rings at 50 mm and 100 mm
    ring_thick = max(1, round(1.0 * scale_ui))
    for ring_r in (50.0, 100.0):
        if ring_r < r_mm:
            _draw_dashed_circle_bgr(
                img,
                ox,
                oy,
                ring_r * vp.scale,
                _RING_BGR,
                ring_thick,
                4.0 * scale_ui,
            )

    # Center dot & fixed notch at wafer angle 0
    center_dot_r = max(2, round(3.2 * scale_ui))
    cv2.circle(img, (ox, oy), center_dot_r, _CYAN_BGR, thickness=-1, lineType=cv2.LINE_AA)
    _draw_notch_bgr(img, vp, r_mm, notch_depth, notch_half_w, 0.0)

    # Complete wafer-frame trajectories (main and side)
    def _draw_channel_polyline(
        px_list: list[float],
        py_list: list[float],
        brk_list: list[int],
        color_bgr: tuple[int, int, int],
        thick: int,
    ) -> None:
        if not px_list:
            return
        seg_pts: list[list[int]] = []
        for idx, (wx_p, wy_p, brk) in enumerate(zip(px_list, py_list, brk_list)):
            pt = [round(vp.to_x(wx_p)), round(vp.to_y(wy_p))]
            if (brk == 1 or idx == 0) and seg_pts:
                if len(seg_pts) >= 2:
                    arr = np.array(seg_pts, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img, [arr], isClosed=False, color=color_bgr, thickness=thick, lineType=cv2.LINE_AA)
                seg_pts = [pt]
            else:
                seg_pts.append(pt)
        if len(seg_pts) >= 2:
            arr = np.array(seg_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [arr], isClosed=False, color=color_bgr, thickness=thick, lineType=cv2.LINE_AA)

    traj_thick = max(1, round(1.9 * scale_ui))
    pat_x, pat_y, pat_break = _substep_wafer_trajectory(payload_dict, channel="main")
    _draw_channel_polyline(pat_x, pat_y, pat_break, _CYAN_BGR, traj_thick)

    pat_sx, pat_sy, pat_sbreak = _substep_wafer_trajectory(payload_dict, channel="side")
    _draw_channel_polyline(pat_sx, pat_sy, pat_sbreak, _TIP_SIDE_SPRAY_BGR, max(1, round(1.8 * scale_ui)))

    # Final state readout & nozzle markers
    total_dur = max(0.0, float(payload_dict.get("total_duration_s", 0.0)))
    s_end = _sample_payload_at_time(payload_dict, total_dur)
    r_noz_text = "N/A"
    if s_end["wx"] is not None and s_end["wy"] is not None:
        wx_e = float(s_end["wx"])
        wy_e = float(s_end["wy"])
        r_noz_text = f"{math.hypot(wx_e, wy_e):.1f} mm"
        n_pt = vp.to_pt(wx_e, wy_e)
        noz_r = max(3, round(5.8 * scale_ui))
        noz_col = _TIP_SPRAY_BGR if int(s_end["main_spray"]) == 1 else _TIP_ACT_BGR
        cv2.circle(img, n_pt, noz_r, noz_col, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(
            img,
            n_pt,
            noz_r,
            (255, 255, 255),
            thickness=max(1, round(1.3 * scale_ui)),
            lineType=cv2.LINE_AA,
        )
    if s_end["swx"] is not None and s_end["swy"] is not None and int(s_end["side_spray"]) == 1:
        _draw_side_tip_bgr(
            img,
            vp.to_pt(float(s_end["swx"]), float(s_end["swy"])),
            max(2, round(5.0 * scale_ui)),
            max(1, round(1.2 * scale_ui)),
        )

    f_cov = (payload_dict.get("frames") or {}).get("cov") or []
    final_cov = float(f_cov[-1]) if f_cov else float(s_end["cov"])
    hud_lines = [
        f"Process Time: {float(s_end['pt']):.2f}s / {float(s_end['pd']):.2f}s",
        f"r = {r_noz_text}",
        f"Nozzle Coverage: {final_cov:.1f}%",
    ]
    img = _draw_hud_and_badge(img, hud_lines, "Live Moving Pattern (Wafer Frame)", scale_ui)

    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write Moving Pattern PNG to {path}")
    return path


def _lut_for_colormap(colormap: str) -> NDArray[np.uint8]:
    if colormap == "plasma":
        return _PLASMA_BGR_LUT
    if colormap == "rdbu":
        return _RDBU_BGR_LUT
    return _VIRIDIS_BGR_LUT


def render_explorer_video_mp4(
    filepath: str | Path,
    bundle: Any,
    *,
    playback_speed: float = 1.0,
    output_fps: float = 30.0,
    frame_size: tuple[int, int] = (840, 624),
) -> Path:
    """Export an ExplorerPlaybackBundle 2D wafer animation to MP4 matching the dark canvas."""
    import base64

    speed, fps, w, h = _validate_video_params(playback_speed, output_fps, frame_size)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    scale_ui = float(h) / 410.0
    cb_margin_r = 76.0 * scale_ui
    plot_w = max(120.0 * scale_ui, float(w) - cb_margin_r)
    r_mm = float(bundle.wafer_radius_mm)
    vp = _Viewport(
        round(plot_w),
        h,
        -r_mm * 1.12,
        r_mm * 1.12,
        -r_mm * 1.12,
        r_mm * 1.12,
        16.0 * scale_ui,
    )

    bgr_lut = _lut_for_colormap(str(bundle.colormap))
    bg_bgr = np.full((h, w, 3), _BG_BGR, dtype=np.uint8)
    y_bot_grid = round(vp.to_y(-r_mm * 1.05))
    y_top_grid = round(vp.to_y(r_mm * 1.05))
    x_left_grid = round(vp.to_x(-r_mm * 1.05))
    x_right_grid = round(vp.to_x(r_mm * 1.05))
    ticks = (-100, -50, 0, 50, 100)
    for g in ticks:
        if abs(g) <= r_mm:
            px = round(vp.to_x(float(g)))
            cv2.line(bg_bgr, (px, y_top_grid), (px, y_bot_grid), _GRID_BGR, thickness=1)
            py = round(vp.to_y(float(g)))
            cv2.line(bg_bgr, (x_left_grid, py), (x_right_grid, py), _GRID_BGR, thickness=1)

    cb_x = round(plot_w + 10.0 * scale_ui)
    cb_w = max(6, round(14.0 * scale_ui))
    cb_top = round(44.0 * scale_ui)
    cb_bot = round(float(h) - 24.0 * scale_ui)
    cb_h = max(round(40.0 * scale_ui), cb_bot - cb_top)
    cb_bot = cb_top + cb_h
    steps = 64
    for si in range(steps):
        frac = 1.0 - (si / float(steps - 1))
        lut_idx = min(255, max(0, round(frac * 255.0)))
        col_bgr = tuple(int(c) for c in bgr_lut[lut_idx])
        y0_s = round(cb_top + (si / float(steps)) * cb_h)
        y1_s = max(y0_s + 1, round(cb_top + ((si + 1) / float(steps)) * cb_h))
        cv2.rectangle(bg_bgr, (cb_x, y0_s), (cb_x + cb_w, y1_s), col_bgr, thickness=-1)
    cv2.rectangle(bg_bgr, (cb_x, cb_top), (cb_x + cb_w, cb_bot), (80, 66, 58), thickness=max(1, round(scale_ui)))

    tick_font, has_ttf_tick = _load_mono_font(round(10 * scale_ui))
    bg_pil = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    tick_overlay = Image.new("RGBA", bg_pil.size, (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tick_overlay)
    tick_fill = (160, 175, 195, 115)
    for g in ticks:
        if abs(g) <= r_mm:
            tx = vp.to_x(float(g)) - 10.0 * scale_ui
            ty = vp.to_y(-r_mm * 1.06) + 9.0 * scale_ui
            if has_ttf_tick:
                tdraw.text((tx, ty), str(g), font=tick_font, fill=tick_fill, anchor="ls")
            else:
                tdraw.text((tx, ty - 8.0 * scale_ui), str(g), font=tick_font, fill=tick_fill)
            tx_y = vp.to_x(-r_mm * 1.09)
            ty_y = vp.to_y(float(g)) + 3.0 * scale_ui
            if has_ttf_tick:
                tdraw.text((tx_y, ty_y), str(g), font=tick_font, fill=tick_fill, anchor="ls")
            else:
                tdraw.text((tx_y, ty_y - 8.0 * scale_ui), str(g), font=tick_font, fill=tick_fill)

    cb_label_fill = (197, 206, 216, 255)
    unit_lbl = str(bundle.unit)
    if has_ttf_tick:
        tdraw.text((cb_x, cb_top - 6.0 * scale_ui), unit_lbl, font=tick_font, fill=cb_label_fill, anchor="ls")
    else:
        tdraw.text((cb_x, cb_top - 16.0 * scale_ui), unit_lbl, font=tick_font, fill=cb_label_fill)

    vmax = float(bundle.vmax)
    vmin = -vmax if bundle.signed_scale else 0.0
    n_ticks = 4
    for ti in range(n_ticks + 1):
        frac = ti / float(n_ticks)
        val = vmax - frac * (vmax - vmin)
        ty = cb_top + frac * cb_h + 3.0 * scale_ui
        tx = cb_x + cb_w + 5.0 * scale_ui
        lbl = f"{val:+.2g}" if bundle.signed_scale else _format_tick_val(val)
        if has_ttf_tick:
            tdraw.text((tx, ty), lbl, font=tick_font, fill=cb_label_fill, anchor="ls")
        else:
            tdraw.text((tx, ty - 8.0 * scale_ui), lbl, font=tick_font, fill=cb_label_fill)

    bg_composed = Image.alpha_composite(bg_pil, tick_overlay).convert("RGB")
    static_bg_bgr: NDArray[np.uint8] = np.asarray(
        cv2.cvtColor(np.asarray(bg_composed, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        dtype=np.uint8,
    )

    ox, oy = vp.to_pt(0.0, 0.0)
    r_px = max(2, round(r_mm * vp.scale))
    rim_thick = max(1, round(1.8 * scale_ui))
    x0_roi, y0_roi, x1_roi, y1_roi, disc_mask_roi = _compute_disc_roi(ox, oy, r_px, w, h)

    frames_u8 = bundle.decode_frames_u8()
    bundle_times = list(bundle.times)
    total_dur = max(0.0, float(bundle.total_duration_s))
    sim_times = _build_sim_times(total_dur, speed, fps)

    def_x = def_y = def_s = None
    if bundle.pre_defects:
        n_f = len(bundle_times)
        n_p = int(bundle.pre_defects["sample_count"])
        def_x = np.frombuffer(base64.b64decode(bundle.pre_defects["x_b64"]), dtype="<f4").reshape(n_f, n_p)
        def_y = np.frombuffer(base64.b64decode(bundle.pre_defects["y_b64"]), dtype="<f4").reshape(n_f, n_p)
        def_s = np.frombuffer(base64.b64decode(bundle.pre_defects["state_b64"]), dtype=np.int8).reshape(n_f, n_p)

    badge_title = {
        "etching": "2D Etching Amount",
        "pre": "2D Cleaning Dose & Defect Map",
        "charging": "2D Surface Potential (KPFM)",
    }.get(str(bundle.module_name), str(bundle.module_name).title())

    cached_idx = -1
    cached_bgr: NDArray[np.uint8] | None = None
    cached_mask: NDArray[np.bool_] | None = None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {path}")

    try:
        for t_sim in sim_times:
            frame = static_bg_bgr.copy()
            cv2.circle(frame, (ox, oy), r_px, _WAFER_BGR, thickness=-1, lineType=cv2.LINE_AA)

            f_idx = _lookup_film_frame_idx(bundle_times, t_sim) if bundle_times else -1
            if frames_u8 is not None and f_idx >= 0 and disc_mask_roi is not None:
                if f_idx != cached_idx or cached_bgr is None or cached_mask is None:
                    diam = max(2, 2 * r_px)
                    bgr_small = bgr_lut[frames_u8[f_idx]]
                    cached_bgr = np.asarray(
                        cv2.resize(bgr_small, (diam, diam), interpolation=cv2.INTER_LINEAR),
                        dtype=np.uint8,
                    )
                    cached_mask = np.ones((diam, diam), dtype=np.bool_)
                    cached_idx = f_idx
                _blend_film_onto_frame(
                    frame,
                    cached_bgr,
                    cached_mask,
                    ox,
                    oy,
                    r_px,
                    x0_roi,
                    y0_roi,
                    x1_roi,
                    y1_roi,
                    disc_mask_roi,
                    alpha=0.95,
                )

            if def_x is not None and def_y is not None and def_s is not None and f_idx >= 0:
                xs_p = def_x[f_idx]
                ys_p = def_y[f_idx]
                ss_p = def_s[f_idx]
                dot_r = max(1, round(1.8 * scale_ui))
                for k in range(ss_p.shape[0]):
                    st_val = int(ss_p[k])
                    if st_val >= 2:
                        continue
                    px_d = round(vp.to_x(float(xs_p[k])))
                    py_d = round(vp.to_y(float(ys_p[k])))
                    col_d = (80, 80, 255) if st_val == 0 else (255, 232, 76)
                    cv2.circle(frame, (px_d, py_d), dot_r, col_d, thickness=-1, lineType=cv2.LINE_AA)

            if bundle.edge_exclusion_mm > 0 and bundle.edge_exclusion_mm < r_mm:
                _draw_dashed_circle_bgr(
                    frame,
                    ox,
                    oy,
                    (r_mm - bundle.edge_exclusion_mm) * vp.scale,
                    (180, 180, 180),
                    max(1, round(1.0 * scale_ui)),
                    5.0 * scale_ui,
                )

            for ring_r in (50.0, 100.0):
                if ring_r < r_mm:
                    _draw_dashed_circle_bgr(
                        frame,
                        ox,
                        oy,
                        ring_r * vp.scale,
                        (140, 132, 124),
                        max(1, round(1.0 * scale_ui)),
                        4.0 * scale_ui,
                    )

            cv2.circle(frame, (ox, oy), r_px, (188, 180, 174), thickness=rim_thick, lineType=cv2.LINE_AA)

            if f_idx >= 0:
                nx = bundle.nozzle_x_mm[f_idx]
                ny = bundle.nozzle_y_mm[f_idx]
                if nx is not None and ny is not None:
                    n_pt = vp.to_pt(float(nx), float(ny))
                    noz_r = max(3, round(5.5 * scale_ui))
                    cv2.circle(frame, n_pt, noz_r, (0, 149, 255), thickness=-1, lineType=cv2.LINE_AA)
                    cv2.circle(frame, n_pt, noz_r, (255, 255, 255), thickness=max(1, round(1.5 * scale_ui)), lineType=cv2.LINE_AA)

                t_cur = float(bundle_times[f_idx])
                rpm_cur = float(bundle.rpm[f_idx])
                m_val = float(bundle.frame_mean[f_idx])
                ext_val = float(bundle.frame_metric_extra[f_idx])
                if bundle.module_name == "etching":
                    hud_lines = [
                        f"Time: {t_cur:.2f}s | {round(rpm_cur)} RPM",
                        f"Mean Etching: {m_val:.4g} {unit_lbl}",
                        f"U%: {ext_val:.2f}%",
                    ]
                elif bundle.module_name == "pre":
                    hud_lines = [
                        f"Time: {t_cur:.2f}s | {round(rpm_cur)} RPM",
                        f"PRE%: {ext_val:.2f}%",
                        f"Mean Dose: {m_val:.4g} {unit_lbl}",
                    ]
                else:
                    hud_lines = [
                        f"Time: {t_cur:.2f}s | {round(rpm_cur)} RPM",
                        f"Mean V: {m_val:+.3g} V",
                        f"Max |V|: {ext_val:.3g} V",
                    ]
            else:
                hud_lines = [f"Time: {t_sim:.2f}s"]

            frame = _draw_hud_and_badge(frame, hud_lines, badge_title, scale_ui)
            writer.write(frame)
    finally:
        writer.release()

    return path
