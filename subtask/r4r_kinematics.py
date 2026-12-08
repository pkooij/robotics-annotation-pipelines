"""Deterministic r4r Forward-Kinematics & Camera-Projection steerable signal extractor.

Given an r4r-calibrated episode (camera poses/intrinsics/distortion + EE poses + gripper openings),
computes ZERO-VLM-COST exact geometric annotations in Steerable Policies & LeRobot language format:
  1. Atomic motions (`style="motion"`, `camera=None`) in REP-103 robot base frame (LAP / Steerable Policies)
  2. 2D gripper traces (`style="trace"`, `camera="observation.images.<cam>"`) projected via camera extrinsics + intrinsics
  3. 2D grasp/release/contact anchor points (`style="vqa"`, `camera="observation.images.<cam>"`)
  4. Kinematic changepoint priors & 1 Hz structured state timeline for the Research-Optimized Harness
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(".")
EPISODES_DIR = ROOT / "data" / "episodes"
DERIVED_DIR = ROOT / "data" / "r4r_derived"


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert [qx, qy, qz, qw] quaternion (or N×4) to 3×3 (or N×3×3) rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-8, q / np.where(norms > 1e-8, norms, 1.0), np.array([0, 0, 0, 1.0]))
    return Rotation.from_quat(safe).as_matrix()


def project_3d_to_2d(
    pts_ep: np.ndarray,
    cam_pose: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray | None,
    lens: str,
    src_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points in episode frame [N, 3] into camera normalized [0..1000] coords.

    cam_pose: [tx, ty, tz, qx, qy, qz, qw] (episode_from_camera, OpenCV axes: x right, y down, z forward).
    intrinsics: [fx, fy, cx, cy] in source video pixels.
    Returns (uv_1000 [N, 2], valid [N] bool).
    """
    pts_ep = np.atleast_2d(np.asarray(pts_ep, dtype=np.float64))
    t_cam = cam_pose[:3]
    R_cam = quat_xyzw_to_rotmat(cam_pose[3:7])  # episode_from_camera
    # Transform episode -> camera frame: p_c = R_cam^T (p_e - t_cam)
    p_c = (pts_ep - t_cam) @ R_cam  # (N, 3)

    z = p_c[:, 2]
    in_front = np.isfinite(p_c).all(axis=1) & (z > 0.05)
    x = np.where(in_front, p_c[:, 0] / np.where(in_front, z, 1.0), 0.0)
    y = np.where(in_front, p_c[:, 1] / np.where(in_front, z, 1.0), 0.0)

    if distortion is not None and np.all(np.isfinite(distortion)) and np.any(np.abs(distortion) > 1e-7):
        d = np.asarray(distortion, dtype=np.float64).ravel()
        r2 = x * x + y * y
        if lens == "fisheye" and len(d) >= 4:
            r = np.sqrt(r2)
            theta = np.arctan(r)
            t2 = theta * theta
            theta_d = theta * (1.0 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4)
            scale = np.where(r > 1e-8, theta_d / np.where(r > 1e-8, r, 1.0), 1.0)
            xd, yd = x * scale, y * scale
        else:
            k1 = d[0] if len(d) > 0 else 0.0
            k2 = d[1] if len(d) > 1 else 0.0
            p1 = d[2] if len(d) > 2 else 0.0
            p2 = d[3] if len(d) > 3 else 0.0
            k3 = d[4] if len(d) > 4 else 0.0
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    else:
        xd, yd = x, y

    fx, fy, cx, cy = intrinsics[:4]
    u = fx * xd + cx
    v = fy * yd + cy

    src_w, src_h = src_wh
    # Guard against intrinsics defined at a different raster than src_wh:
    # if cx is clearly near half of a different raster, infer raster from 2*cx, 2*cy
    eff_w = float(src_w) if src_w > 0 else max(2.0 * cx, 1.0)
    eff_h = float(src_h) if src_h > 0 else max(2.0 * cy, 1.0)
    if cx > eff_w * 0.9 or cy > eff_h * 0.9 or (cx > 20 and cx < eff_w * 0.25):
        eff_w = max(2.0 * cx, 1.0)
        eff_h = max(2.0 * cy, 1.0)

    u_norm = (u / eff_w) * 1000.0
    v_norm = (v / eff_h) * 1000.0
    valid = in_front & (u_norm >= 0.0) & (u_norm <= 1000.0) & (v_norm >= 0.0) & (v_norm <= 1000.0)
    uv_1000 = np.stack([np.clip(u_norm, 0.0, 1000.0), np.clip(v_norm, 0.0, 1000.0)], axis=-1)
    return uv_1000, valid


def smooth_1d(arr: np.ndarray, win: int = 5) -> np.ndarray:
    if len(arr) < win or win <= 1:
        return arr.copy()
    # Fill NaNs linearly before smoothing
    x = arr.copy()
    finite = np.isfinite(x)
    if not finite.any():
        return x
    if not finite.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[finite], x[finite])
    kernel = np.ones(win) / win
    return np.convolve(np.pad(x, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")


def describe_delta_motion(arm: str, dpos: np.ndarray, dyaw_deg: float, grip_event: str | None) -> str | None:
    """Turn 3D REP-103 displacement (x forward, y left, z up) + gripper change into LAP/Steerable atomic motion."""
    parts: list[str] = []
    # Threshold 2.5 cm per axis
    dx_cm, dy_cm, dz_cm = dpos[0] * 100.0, dpos[1] * 100.0, dpos[2] * 100.0
    if abs(dx_cm) >= 2.5:
        parts.append(f"{'forward' if dx_cm > 0 else 'backward'} {abs(dx_cm):.0f}cm")
    if abs(dy_cm) >= 2.5:
        parts.append(f"{'left' if dy_cm > 0 else 'right'} {abs(dy_cm):.0f}cm")
    if abs(dz_cm) >= 2.5:
        parts.append(f"{'up' if dz_cm > 0 else 'down'} {abs(dz_cm):.0f}cm")
    if abs(dyaw_deg) >= 20.0:
        parts.append(f"rotate {'counter-clockwise' if dyaw_deg > 0 else 'clockwise'} {abs(dyaw_deg):.0f}deg")

    arm_label = f"{arm} arm" if arm in ("left", "right") else "arm"
    motion_phrase = f"move {arm_label} " + ", ".join(parts) if parts else ""
    if grip_event == "close":
        grip_phrase = f"close {arm} gripper" if arm in ("left", "right") else "close gripper"
    elif grip_event == "open":
        grip_phrase = f"open {arm} gripper" if arm in ("left", "right") else "open gripper"
    else:
        grip_phrase = ""

    if motion_phrase and grip_phrase:
        return f"{motion_phrase} and {grip_phrase}"
    return motion_phrase or grip_phrase or None


def detect_gripper_events(
    t: np.ndarray, grip: np.ndarray, fps: float
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect gripper close/open transitions with hysteresis on continuous r4r opening (metres)."""
    finite = np.isfinite(grip)
    if finite.sum() < 10:
        return [], np.full(len(t), np.nan)
    g_smooth = smooth_1d(grip, max(3, int(round(fps * 0.2))))
    g_min, g_max = float(np.nanpercentile(g_smooth, 5)), float(np.nanpercentile(g_smooth, 95))
    span = g_max - g_min
    if span < 0.004:  # constant gripper (e.g. suction or unused)
        return [], np.zeros_like(g_smooth)
    g_norm = np.clip((g_smooth - g_min) / span, 0.0, 1.0)

    # Schmitt trigger: open > 0.65, closed < 0.35
    state = "open" if g_norm[0] >= 0.5 else "closed"
    events: list[dict[str, Any]] = []
    last_t = -999.0
    for i in range(1, len(t)):
        if state == "open" and g_norm[i] < 0.35 and (t[i] - last_t) >= 0.6:
            state = "closed"
            last_t = float(t[i])
            events.append({"frame": int(i), "t": round(float(t[i]), 3), "type": "grasp_close", "g_norm": round(float(g_norm[i]), 3)})
        elif state == "closed" and g_norm[i] > 0.65 and (t[i] - last_t) >= 0.6:
            state = "open"
            last_t = float(t[i])
            events.append({"frame": int(i), "t": round(float(t[i]), 3), "type": "grasp_release", "g_norm": round(float(g_norm[i]), 3)})
    return events, g_norm


def extract_episode_kinematics(ep_meta: dict[str, Any]) -> dict[str, Any]:
    ep_uid = ep_meta["ep_uid"]
    ep_dir = EPISODES_DIR / ep_uid
    npz = np.load(ep_dir / "kinematics.npz")
    t = np.asarray(npz["timestamp"], dtype=np.float64)
    n = len(t)
    fps = float(ep_meta["fps"])
    dur = float(t[-1]) if n > 1 else float(ep_meta["duration_s"])
    arms: list[str] = ep_meta["arms"]
    main_cam_short = ep_meta["main_camera_short"]
    main_cam_key = ep_meta["main_camera"]
    src_wh = tuple(ep_meta["source_video_wh"])
    cam_lenses = ep_meta.get("camera_lenses", {})

    cam_pose = np.asarray(npz[f"cam_{main_cam_short}_pose"], dtype=np.float64)
    cam_intr = np.asarray(npz[f"cam_{main_cam_short}_intrinsics"], dtype=np.float64)
    cam_dist = np.asarray(npz[f"cam_{main_cam_short}_distortion"], dtype=np.float64) if f"cam_{main_cam_short}_distortion" in npz else None
    lens = cam_lenses.get(main_cam_short, "pinhole")

    arm_speeds: dict[str, np.ndarray] = {}
    arm_positions: dict[str, np.ndarray] = {}
    arm_yaws: dict[str, np.ndarray] = {}
    arm_grip_norm: dict[str, np.ndarray] = {}
    all_contact_points: list[dict[str, Any]] = []
    all_atomic_motions: list[dict[str, Any]] = []
    candidate_cuts: list[dict[str, Any]] = []

    dt = np.maximum(np.gradient(t), 1e-4)

    for arm in arms:
        pose = np.asarray(npz[f"ee_{arm}_pose"], dtype=np.float64)
        pos = np.column_stack([smooth_1d(pose[:, k], max(3, int(round(fps * 0.15)))) for k in range(3)])
        arm_positions[arm] = pos
        vel = np.gradient(pos, axis=0) / dt[:, None]
        speed = np.linalg.norm(vel, axis=1)
        arm_speeds[arm] = smooth_1d(speed, max(3, int(round(fps * 0.25))))

        # Extract yaw for rotation atomic motions
        rots = quat_xyzw_to_rotmat(pose[:, 3:7])
        yaws = np.degrees(np.arctan2(rots[:, 1, 0], rots[:, 0, 0]))
        arm_yaws[arm] = yaws

        grip_key = f"ee_{arm}_gripper" if f"ee_{arm}_gripper" in npz else (f"ee_{arm}_aperture" if f"ee_{arm}_aperture" in npz else None)
        if grip_key:
            g_events, g_norm = detect_gripper_events(t, np.asarray(npz[grip_key], dtype=np.float64), fps)
        else:
            g_events, g_norm = [], np.full(n, np.nan)
        arm_grip_norm[arm] = g_norm

        # 1. Project gripper grasp/release contact points into main camera!
        for ev in g_events:
            fi = ev["frame"]
            uv_1000, valid = project_3d_to_2d(
                pos[fi : fi + 1], cam_pose[fi], cam_intr[fi],
                cam_dist[fi] if cam_dist is not None else None, lens, src_wh
            )
            pt_entry = {
                "t": ev["t"],
                "frame": fi,
                "arm": arm,
                "event": ev["type"],
                "xyz_m": [round(float(v), 4) for v in pos[fi]],
                "camera": main_cam_key,
                "point_1000": [int(round(uv_1000[0, 0])), int(round(uv_1000[0, 1]))] if valid[0] else None,
                "visible": bool(valid[0]),
            }
            all_contact_points.append(pt_entry)
            candidate_cuts.append({"t": ev["t"], "reason": f"{arm}_{ev['type']}"})

        # 2. Extract atomic motions over 1.2s windows (or between gripper events)
        win_s = 1.2
        win_frames = max(4, int(round(win_s * fps)))
        grip_by_frame = {ev["frame"]: ("close" if ev["type"] == "grasp_close" else "open") for ev in g_events}
        for start_i in range(0, n - 1, win_frames):
            end_i = min(n - 1, start_i + win_frames)
            if end_i <= start_i:
                continue
            dpos = pos[end_i] - pos[start_i]
            dyaw = ((yaws[end_i] - yaws[start_i] + 180.0) % 360.0) - 180.0
            ge = None
            for gf, gtype in grip_by_frame.items():
                if start_i <= gf <= end_i:
                    ge = gtype
                    break
            txt = describe_delta_motion(arm, dpos, float(dyaw), ge)
            if txt:
                all_atomic_motions.append(
                    {
                        "start": round(float(t[start_i]), 3),
                        "end": round(float(t[end_i]), 3),
                        "arm": arm,
                        "text": txt,
                        "delta_cm": [round(float(dpos[k] * 100.0), 1) for k in range(3)],
                    }
                )

    # 3. Detect velocity-minima rest/pause cuts across all arms (like grounded-data-pipe/task_segments.py)
    resting = np.ones(n, dtype=bool)
    for arm in arms:
        resting &= arm_speeds[arm] < 0.045  # <4.5 cm/s
    idx = 0
    while idx < n:
        if not resting[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n and resting[end + 1]:
            end += 1
        if t[end] - t[idx] >= 0.45:
            mid = round(float(0.5 * (t[idx] + t[end])), 3)
            if 0.5 < mid < dur - 0.5:
                candidate_cuts.append({"t": mid, "reason": "kinematic_pause"})
                # Also add a pause/contact anchor point if no gripper events exist (e.g. pushing/dexterous)
                if len(all_contact_points) < 2:
                    mid_i = int((idx + end) // 2)
                    for arm in arms:
                        uv_1000, valid = project_3d_to_2d(
                            arm_positions[arm][mid_i : mid_i + 1], cam_pose[mid_i], cam_intr[mid_i],
                            cam_dist[mid_i] if cam_dist is not None else None, lens, src_wh
                        )
                        if valid[0]:
                            all_contact_points.append({
                                "t": mid, "frame": mid_i, "arm": arm, "event": "pause_anchor",
                                "xyz_m": [round(float(v), 4) for v in arm_positions[arm][mid_i]],
                                "camera": main_cam_key,
                                "point_1000": [int(round(uv_1000[0, 0])), int(round(uv_1000[0, 1]))],
                                "visible": True,
                            })
        idx = end + 1

    # 4. Compute 2D projected gripper traces every 1.5s over a 2.0s future horizon (8 waypoints)
    traces: list[dict[str, Any]] = []
    trace_step_s = 1.5 if dur <= 45.0 else 2.5
    horizon_s = 2.0
    n_wp = 8
    t_grid = np.arange(0.0, max(0.1, dur - 0.3), trace_step_s)
    for ts in t_grid:
        fi = int(np.searchsorted(t, ts))
        fi = min(fi, n - 1)
        future_ts = np.linspace(t[fi], min(dur, t[fi] + horizon_s), n_wp)
        future_fis = np.clip(np.searchsorted(t, future_ts), 0, n - 1)
        for arm in arms:
            # Skip idle arm traces (total path length < 2cm)
            pts3d = arm_positions[arm][future_fis]
            path_len = float(np.sum(np.linalg.norm(np.diff(pts3d, axis=0), axis=1)))
            if path_len < 0.02:
                continue
            uv_1000, valid = project_3d_to_2d(
                pts3d, cam_pose[fi], cam_intr[fi],
                cam_dist[fi] if cam_dist is not None else None, lens, src_wh
            )
            if valid.sum() >= 3:
                pts_2d = [[int(round(uv_1000[k, 0])), int(round(uv_1000[k, 1]))] for k in range(n_wp) if valid[k]]
                traces.append(
                    {
                        "t": round(float(t[fi]), 3),
                        "end_t": round(float(t[future_fis[-1]]), 3),
                        "arm": arm,
                        "camera": main_cam_key,
                        "path_cm": round(path_len * 100.0, 1),
                        "points_1000": pts_2d,
                    }
                )

    # Also compute dense per-frame 2D EE trajectory (at 5 Hz) for smooth live canvas rendering in the Space!
    viz_fps = 5.0
    viz_ts = np.arange(0.0, dur + 1e-6, 1.0 / viz_fps)
    viz_fis = np.clip(np.searchsorted(t, viz_ts), 0, n - 1)
    viz_tracks: dict[str, list[list[int] | None]] = {}
    for arm in arms:
        arm_uvs = []
        for fi in viz_fis:
            uv, val = project_3d_to_2d(
                arm_positions[arm][fi : fi + 1], cam_pose[fi], cam_intr[fi],
                cam_dist[fi] if cam_dist is not None else None, lens, src_wh
            )
            arm_uvs.append([int(round(uv[0, 0])), int(round(uv[0, 1]))] if val[0] else None)
        viz_tracks[arm] = arm_uvs

    # 5. Build compact 1 Hz kinematic timeline summary for the Optimized Research Harness
    timeline_1hz: list[dict[str, Any]] = []
    for sec in range(0, int(math.ceil(dur)) + 1):
        fi = min(n - 1, int(np.searchsorted(t, float(sec))))
        entry: dict[str, Any] = {"t": round(float(t[fi]), 1)}
        for arm in arms:
            sp = round(float(arm_speeds[arm][fi]), 2)
            gn = arm_grip_norm[arm][fi]
            g_str = "n/a" if not np.isfinite(gn) else ("closed" if gn < 0.35 else ("open" if gn > 0.65 else "mid"))
            entry[arm] = {"speed_mps": sp, "grip": g_str}
        timeline_1hz.append(entry)

    # Deduplicate candidate cuts within 0.6s
    candidate_cuts.sort(key=lambda x: x["t"])
    dedup_cuts: list[dict[str, Any]] = []
    for c in candidate_cuts:
        if not dedup_cuts or (c["t"] - dedup_cuts[-1]["t"]) >= 0.6:
            dedup_cuts.append(c)
        else:
            # Prefer grasp_close / grasp_release over generic pause
            if "grasp" in c["reason"] and "pause" in dedup_cuts[-1]["reason"]:
                dedup_cuts[-1] = c

    all_atomic_motions.sort(key=lambda x: (x["start"], x["arm"]))
    all_contact_points.sort(key=lambda x: x["t"])

    result = {
        "ep_uid": ep_uid,
        "duration_s": round(dur, 3),
        "arms": arms,
        "main_camera": main_cam_key,
        "atomic_motions": all_atomic_motions,
        "contact_points": all_contact_points,
        "traces": traces,
        "candidate_cuts": dedup_cuts,
        "timeline_1hz": timeline_1hz,
        "viz_fps": viz_fps,
        "viz_tracks_1000": viz_tracks,
    }
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    (DERIVED_DIR / f"{ep_uid}.json").write_text(json.dumps(result))
    return result


def main() -> None:
    manifest = json.loads((ROOT / "data" / "manifest_200.json").read_text())
    eps = manifest["episodes"]
    ok = 0
    tot_motions = tot_points = tot_traces = 0
    for ep in eps:
        res = extract_episode_kinematics(ep)
        ok += 1
        tot_motions += len(res["atomic_motions"])
        tot_points += len(res["contact_points"])
        tot_traces += len(res["traces"])
    print(
        f"Extracted r4r kinematics for {ok}/{len(eps)} episodes: "
        f"{tot_motions} atomic motions, {tot_points} 2D contact points, {tot_traces} 2D traces"
    )


if __name__ == "__main__":
    main()
