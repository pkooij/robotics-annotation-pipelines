"""Core r4r Multi-View Geometry, Pose-Only Multi-View Depth Bundling, and Metric Evaluation Library.

Strictly adheres to FineRobotics r4r camera conventions:
  - cam_<name>_pose       : [tx, ty, tz, qx, qy, qz, qw] = episode_from_camera (OpenCV c2w: +X right, +Y down, +Z forward)
  - cam_<name>_intrinsics : [fx, fy, cx, cy] in source video pixel coordinates
  - ee_<arm>_pose         : [tx, ty, tz, qx, qy, qz, qw] = robot end-effector pose in the same metric episode frame

IMPORTANT SCIENTIFIC INTEGRITY RULE:
  `align_multiview_pose_only()` uses ONLY the known r4r camera extrinsics + intrinsics + RGB photometric consistency
  across cameras (and temporal frame consistency on static cameras). It NEVER sees `ee_*_pose` (FK gripper positions),
  keeping `FK-MAE (mm)` a 100% held-out, independent physical ground-truth metric!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SUBTASK_DATA = Path(".")


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_quat(q / n).as_matrix()


def pose7_to_c2w(p7: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(p7[3:7])
    T[:3, 3] = p7[:3]
    return T


def scale_intrinsics(intr4: np.ndarray, w: int, h: int) -> np.ndarray:
    fx, fy, cx, cy = [float(x) for x in intr4[:4]]
    # Principal point (cx, cy) is near image center (w/2, h/2) in the original raster.
    # If video was downsampled (e.g. 512x288 -> 320x180 wrist or 1280x720 -> 512x288 main),
    # cx/w or cy/h deviates clearly from 0.5 -> infer original raster as (2*cx, 2*cy).
    eff_w, eff_h = float(w), float(h)
    if (cx > 15.0 and abs(cx / float(w) - 0.5) > 0.12) or (cy > 15.0 and abs(cy / float(h) - 0.5) > 0.12):
        eff_w = max(2.0 * cx, 1.0)
        eff_h = max(2.0 * cy, 1.0)
    sx = float(w) / eff_w
    sy = float(h) / eff_h
    return np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)


def load_multiview_clip(uid: str, n_steps: int = 6) -> dict[str, Any]:
    """Load synchronized multi-camera RGB frames, r4r c2w poses, scaled K intrinsics, and held-out FK EE poses."""
    epd = SUBTASK_DATA / "episodes" / uid
    meta = json.loads((epd / "meta.json").read_text())
    npz = np.load(epd / "kinematics.npz", allow_pickle=True)
    T_total = int(len(npz["timestamp"]))
    step_idxs = np.linspace(int(T_total * 0.08), int(T_total * 0.88), n_steps).astype(int).tolist()
    timestamps = [float(npz["timestamp"][i]) for i in step_idxs]

    cam_map: dict[str, str] = {"main": meta["main_camera_short"]}
    for k, full in (meta.get("extra_videos") or {}).items():
        if (epd / f"{k}.mp4").exists():
            cam_map[k] = full.replace("observation.images.", "")

    cams: dict[str, Any] = {}
    for mp4_stem, short in cam_map.items():
        pose_k = f"cam_{short}_pose"
        intr_k = f"cam_{short}_intrinsics"
        if pose_k not in npz or intr_k not in npz:
            continue
        cap = cv2.VideoCapture(str(epd / f"{mp4_stem}.mp4"))
        n_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or T_total)
        frames, c2ws, Ks = [], [], []
        for fi in step_idxs:
            vfi = min(n_v - 1, int(round(fi * (n_v / max(1, T_total)))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, vfi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            p = npz[pose_k][fi]
            k4 = npz[intr_k][fi]
            if not (np.isfinite(p).all() and np.isfinite(k4).all() and k4[0] > 10):
                continue
            frames.append(rgb)
            c2ws.append(pose7_to_c2w(p))
            Ks.append(scale_intrinsics(k4, w, h))
        cap.release()
        if len(frames) == n_steps:
            t_arr = np.stack([c[:3, 3] for c in c2ws], axis=0)
            move_m = float(np.linalg.norm(t_arr.max(axis=0) - t_arr.min(axis=0)))
            cams[mp4_stem] = {
                "short": short,
                "frames": frames,
                "c2ws": c2ws,
                "Ks": Ks,
                "hw": (frames[0].shape[0], frames[0].shape[1]),
                "is_static": move_m < 0.025,
                "move_m": round(move_m, 3),
            }

    ee_pts: list[list[np.ndarray]] = []
    for fi in step_idxs:
        pts_t = []
        for ek in sorted(k for k in npz.files if k.startswith("ee_") and k.endswith("_pose")):
            p = npz[ek][fi, :3]
            if np.isfinite(p).all():
                pts_t.append(p.astype(np.float64))
        ee_pts.append(pts_t)

    return {
        "uid": uid,
        "family": meta.get("family_id") or uid.split("__")[0],
        "meta": meta,
        "step_idxs": step_idxs,
        "timestamps": timestamps,
        "cams": cams,
        "ee_pts": ee_pts,
    }


def _reproject_correspondences(
    img_a: np.ndarray,
    img_b: np.ndarray,
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    K_a: np.ndarray,
    K_b: np.ndarray,
    c2w_a: np.ndarray,
    c2w_b: np.ndarray,
    stride: int = 8,
    max_rgb_diff: float = 48.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find photometrically plausible cross-view correspondences from A -> B using exact r4r pose T_b_a.

    Returns arrays (d_a, r_a_3, t_ba_3, d_b_sample) where a scale s_a maps point A to
    p_b(s_a) = (s_a * d_a) * (R_ba @ ray_a) + t_ba, enabling exact pose-grounded scale estimation!
    """
    Ha, Wa = depth_a.shape
    Hb, Wb = depth_b.shape
    T_ba = np.linalg.inv(c2w_b) @ c2w_a
    R_ba = T_ba[:3, :3]
    t_ba = T_ba[:3, 3]

    ys = np.arange(stride, Ha - stride, stride)
    xs = np.arange(stride, Wa - stride, stride)
    gx, gy = np.meshgrid(xs, ys)
    u, v = gx.ravel(), gy.ravel()
    da = depth_a[v, u].astype(np.float64)
    ok = np.isfinite(da) & (da > 0.08) & (da < 3.5)
    if ok.sum() < 15:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, np.zeros((0, 3)), t_ba, empty
    u, v, da = u[ok], v[ok], da[ok]
    rays_a = np.stack([(u - K_a[0, 2]) / K_a[0, 0], (v - K_a[1, 2]) / K_a[1, 1], np.ones_like(da)], axis=1)
    rot_rays = rays_a @ R_ba.T  # (N, 3)

    pts_b = rot_rays * da[:, None] + t_ba[None, :]
    zb = pts_b[:, 2]
    okb = zb > 0.08
    if okb.sum() < 15:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, np.zeros((0, 3)), t_ba, empty
    u, v, da, rot_rays, pts_b, zb = u[okb], v[okb], da[okb], rot_rays[okb], pts_b[okb], zb[okb]
    ub = np.round(K_b[0, 0] * pts_b[:, 0] / zb + K_b[0, 2]).astype(int)
    vb = np.round(K_b[1, 1] * pts_b[:, 1] / zb + K_b[1, 2]).astype(int)
    inb = (ub >= 2) & (ub < Wb - 2) & (vb >= 2) & (vb < Hb - 2)
    if inb.sum() < 15:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, np.zeros((0, 3)), t_ba, empty
    u, v, da, rot_rays, ub, vb = u[inb], v[inb], da[inb], rot_rays[inb], ub[inb], vb[inb]

    # Photometric gate: filter occluded points whose RGB color differs wildly across views
    rgb_a = img_a[v, u].astype(np.float32)
    rgb_b = img_b[vb, ub].astype(np.float32)
    rgb_err = np.mean(np.abs(rgb_a - rgb_b), axis=1)
    db = depth_b[vb, ub].astype(np.float64)
    good = (rgb_err < max_rgb_diff) & np.isfinite(db) & (db > 0.08) & (db < 3.5)
    if good.sum() < 12:
        good = np.isfinite(db) & (db > 0.08) & (db < 3.5)
    return da[good], rot_rays[good], t_ba, db[good]


def _bilinear_sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth vectorized bilinear interpolation for 2D (H, W) or 3D (H, W, C) arrays."""
    H, W = arr.shape[:2]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)
    wx = (x - x0).astype(np.float64)
    wy = (y - y0).astype(np.float64)
    if arr.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    v00 = arr[y0, x0].astype(np.float64)
    v10 = arr[y0, x1].astype(np.float64)
    v01 = arr[y1, x0].astype(np.float64)
    v11 = arr[y1, x1].astype(np.float64)
    return (v00 * (1 - wx) * (1 - wy) + v10 * wx * (1 - wy) + v01 * (1 - wx) * wy + v11 * wx * wy)


def sample_fk_depth(D: np.ndarray, u: int, v: int, mode: str = "solid_p20") -> float | None:
    """Sample predicted depth at projected FK gripper pixel (u, v).

    - 'solid_p20' (default): 20th percentile in an 11x11 patch around (u, v).
      Avoids the empty-air gap between open gripper fingers (which otherwise reads the deeper background table!).
    - 'med7': median in a 7x7 patch (naive TCP sampling).
    """
    H, W = D.shape
    if mode == "solid_p20":
        if not (6 <= u < W - 6 and 6 <= v < H - 6):
            return None
        patch = D[v - 5 : v + 6, u - 5 : u + 6]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if len(valid) < 8:
            return None
        return float(np.percentile(valid, 20))
    else:
        if not (4 <= u < W - 4 and 4 <= v < H - 4):
            return None
        patch = D[v - 3 : v + 4, u - 3 : u + 4]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if len(valid) < 5:
            return None
        return float(np.median(valid))


def extract_fk_observations(
    clip: dict[str, Any],
    depths: dict[str, list[np.ndarray]],
    step_indices: list[int],
    sample_mode: str = "solid_p20",
) -> list[tuple[int, int, float, float]]:
    """Extract (cam_idx, ti, z_pred, z_gt) FK gripper observations strictly on `step_indices`."""
    cams = clip["cams"]
    cam_names = list(cams.keys())
    obs: list[tuple[int, int, float, float]] = []
    for ti in step_indices:
        pts_t = clip["ee_pts"][ti]
        for ci, cname in enumerate(cam_names):
            D = depths[cname][ti]
            w2c = np.linalg.inv(cams[cname]["c2ws"][ti])
            K = cams[cname]["Ks"][ti]
            for p_w in pts_t:
                p_c = w2c[:3, :3] @ p_w + w2c[:3, 3]
                z_gt = float(p_c[2])
                if not (0.08 < z_gt < 3.0):
                    continue
                u = int(round(K[0, 0] * p_c[0] / z_gt + K[0, 2]))
                v = int(round(K[1, 1] * p_c[1] / z_gt + K[1, 2]))
                z_p = sample_fk_depth(D, u, v, mode=sample_mode)
                if z_p is not None:
                    obs.append((ci, ti, z_p, z_gt))
    return obs


def align_fk_only(
    clip: dict[str, Any],
    raw_depths: dict[str, list[np.ndarray]],
    fit_steps: list[int],
    sample_mode: str = "solid_p20",
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Pure Episode-Level Robust FK Grounding (works even on 1-camera monocular datasets!).

    Strictly uses ONLY `fit_steps` (zero leakage into held-out `test_steps`!).
    For cameras whose FK trajectory spans >= 0.25m in depth, fits Huber-robust affine (s_c, b_c);
    for narrow-span / close-up wrist cameras, fits robust median pure scale `s_c = median(z_gt / z_pred)`.
    """
    from scipy.optimize import minimize

    cam_names = list(clip["cams"].keys())
    n_cams = len(cam_names)
    obs = extract_fk_observations(clip, raw_depths, fit_steps, sample_mode=sample_mode)

    by_cam: dict[int, list[tuple[float, float]]] = {i: [] for i in range(n_cams)}
    all_ratios: list[float] = []
    for ci, _ti, zp, zg in obs:
        by_cam[ci].append((zp, zg))
        all_ratios.append(zg / max(1e-3, zp))

    global_s = float(np.clip(np.median(all_ratios), 0.15, 2.5)) if all_ratios else 1.0
    scales = np.full(n_cams, global_s, dtype=np.float64)
    shifts = np.zeros(n_cams, dtype=np.float64)

    for ci in range(n_cams):
        pts = by_cam[ci]
        if len(pts) < 2:
            continue
        zp = np.array([p[0] for p in pts], dtype=np.float64)
        zg = np.array([p[1] for p in pts], dtype=np.float64)
        s_med = float(np.clip(np.median(zg / np.maximum(1e-3, zp)), 0.15, 2.5))
        span = float(np.max(zg) - np.min(zg))
        if len(pts) >= 4 and span >= 0.25:
            def _huber_cam(x: np.ndarray) -> float:
                r = np.abs(x[0] * zp + x[1] - zg)
                d = 0.06
                h = np.where(r < d, 0.5 * r * r / d, r - 0.5 * d)
                return float(np.mean(h)) + 0.20 * float(x[1] ** 2) + 0.02 * float((np.log(max(0.1, x[0]) / s_med)) ** 2)

            res = minimize(_huber_cam, np.array([s_med, 0.0]), method="Powell", bounds=[(0.15, 2.5), (-0.15, 0.15)], options={"maxiter": 40})
            scales[ci], shifts[ci] = float(res.x[0]), float(res.x[1])
        else:
            scales[ci], shifts[ci] = s_med, 0.0

    aligned: dict[str, list[np.ndarray]] = {}
    params_out: dict[str, Any] = {}
    for idx, cname in enumerate(cam_names):
        s, b = float(scales[idx]), float(shifts[idx])
        params_out[cname] = {"scale": round(s, 4), "shift": round(b, 4), "fk_fit_pts": len(by_cam[idx])}
        aligned[cname] = [np.clip(s * d.astype(np.float32) + b, 0.03, 10.0) for d in raw_depths[cname]]
    return aligned, params_out


def align_hybrid_mv_fk(
    clip: dict[str, Any],
    raw_depths: dict[str, list[np.ndarray]],
    fit_steps: list[int] | None = None,
    fk_weight: float = 1.4,
    sample_mode: str = "solid_p20",
    prior_strength: float = 0.03,
    joint_prior: bool = False,
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Unified Multi-View Pose Bundle + Episode-Level Robust FK Grounding.

    Strictly fits ONLY on `fit_steps` so held-out `test_steps` remain 100% unseen!
      - Set `fk_weight = 0.0` for pure Pose-Only Multi-View Bundle (MV-Only ablation).
      - Set `fk_weight > 0.0` for Hybrid MV-Pose + Robust FK Grounding (our flagship pipeline!).

    Also computes `calib_qa_ratio = s_FK / s_MV` comparing independent robot-kinematic scale vs
    camera-baseline triangulation scale, giving FineRobotics an automatic hand-eye calibration QA score!
    """
    from scipy.optimize import minimize

    cams = clip["cams"]
    cam_names = list(cams.keys())
    n_cams = len(cam_names)
    n_steps = len(clip["step_idxs"])
    if fit_steps is None:
        fit_steps = list(range(n_steps))
    if n_cams < 1:
        return raw_depths, {}

    pair_samples: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def add_pair(i: int, j: int, ti: int, tj: int) -> None:
        ca, cb = cam_names[i], cam_names[j]
        T_ba = np.linalg.inv(cams[cb]["c2ws"][tj]) @ cams[ca]["c2ws"][ti]
        R_ba, t_ba = T_ba[:3, :3], T_ba[:3, 3]
        if float(np.linalg.norm(t_ba)) < 0.04:
            return
        img_a, img_b = cams[ca]["frames"][ti], cams[cb]["frames"][tj]
        Da, Db = raw_depths[ca][ti], raw_depths[cb][tj]
        Ka, Kb = cams[ca]["Ks"][ti], cams[cb]["Ks"][tj]
        Ha, Wa = Da.shape
        ys = np.arange(8, Ha - 8, 10)
        xs = np.arange(8, Wa - 8, 10)
        gx, gy = np.meshgrid(xs, ys)
        u, v = gx.ravel(), gy.ravel()
        da = Da[v, u].astype(np.float64)
        ok = np.isfinite(da) & (da > 0.06) & (da < 4.0)
        if ok.sum() < 20:
            return
        u, v, da = u[ok], v[ok], da[ok]
        rays_a = np.stack([(u - Ka[0, 2]) / Ka[0, 0], (v - Ka[1, 2]) / Ka[1, 1], np.ones_like(da)], axis=1)
        rot_rays = rays_a @ R_ba.T
        rgb_a = img_a[v, u].astype(np.float64)
        pair_samples.append((i, j, da, rot_rays, t_ba, Kb, Db.astype(np.float64), img_b.astype(np.float64), rgb_a))

    for ti in fit_steps:
        for i in range(n_cams):
            for j in range(n_cams):
                if i != j:
                    add_pair(i, j, ti, ti)
    for i in range(n_cams):
        if not cams[cam_names[i]]["is_static"]:
            for k in range(len(fit_steps) - 1):
                add_pair(i, i, fit_steps[k], fit_steps[k + 1])

    # Extract solid-gripper FK anchors strictly on fit_steps
    fk_obs = extract_fk_observations(clip, raw_depths, fit_steps, sample_mode=sample_mode) if fk_weight > 0.0 else []
    fk_by_cam: list[tuple[np.ndarray, np.ndarray]] = []
    all_fk_ratios: list[float] = []
    for ci in range(n_cams):
        pts = [(zp, zg) for (c_i, _t, zp, zg) in fk_obs if c_i == ci]
        if pts:
            zp_a = np.array([p[0] for p in pts], dtype=np.float64)
            zg_a = np.array([p[1] for p in pts], dtype=np.float64)
            fk_by_cam.append((zp_a, zg_a))
            all_fk_ratios.extend((zg_a / np.maximum(1e-3, zp_a)).tolist())
        else:
            fk_by_cam.append((np.zeros(0), np.zeros(0)))

    s_fk_est = float(np.clip(np.median(all_fk_ratios), 0.15, 2.5)) if all_fk_ratios else None

    if not pair_samples and not fk_obs:
        return raw_depths, {"cameras": {c: {"scale": 1.0, "shift": 0.0} for c in cam_names}, "calib_qa_ratio": None}

    def eval_mv_only(params: np.ndarray) -> float:
        scales = params[:n_cams]
        shifts = params[n_cams:]
        total_err = 0.0
        total_w = 0.0
        for i, j, da, rot_rays, t_ba, Kb, Db, img_b, rgb_a in pair_samples:
            Hb, Wb = Db.shape
            za_cal = np.clip(scales[i] * da + shifts[i], 0.05, 4.5)
            pts_b = rot_rays * za_cal[:, None] + t_ba[None, :]
            zb_proj = pts_b[:, 2]
            ok = zb_proj > 0.06
            if ok.sum() < 12:
                continue
            pts_ok = pts_b[ok]
            zb_ok = zb_proj[ok]
            ub_f = Kb[0, 0] * pts_ok[:, 0] / zb_ok + Kb[0, 2]
            vb_f = Kb[1, 1] * pts_ok[:, 1] / zb_ok + Kb[1, 2]
            inb = (ub_f >= 2.0) & (ub_f < Wb - 3.0) & (vb_f >= 2.0) & (vb_f < Hb - 3.0)
            if inb.sum() < 12:
                continue
            ub_i, vb_i, zb_i = ub_f[inb], vb_f[inb], zb_ok[inb]
            db_raw = _bilinear_sample(Db, ub_i, vb_i)
            rgb_b = _bilinear_sample(img_b, ub_i, vb_i)
            rgb_diff = np.mean(np.abs(rgb_a[ok][inb] - rgb_b), axis=1)
            valid = np.isfinite(db_raw) & (db_raw > 0.05) & (db_raw < 4.5)
            if valid.sum() < 10:
                continue
            zb_cal = np.clip(scales[j] * db_raw[valid] + shifts[j], 0.05, 4.5)
            rd = rgb_diff[valid]
            w_p = np.exp(-rd / 28.0) + 0.10
            geo_m = np.abs(zb_i[valid] - zb_cal)
            delta = 0.07
            huber_m = np.where(geo_m < delta, 0.5 * geo_m * geo_m / delta, geo_m - 0.5 * delta)
            photo_term = np.minimum(rd, 55.0) / 255.0
            cov_ratio = float(valid.sum()) / max(1.0, float(len(da)))
            cov_pen = 0.15 * max(0.0, 0.15 - cov_ratio)
            pair_loss = float(np.sum(w_p * (huber_m + 0.22 * photo_term)) / np.sum(w_p)) + cov_pen
            total_err += pair_loss
            total_w += 1.0
        return (total_err / total_w) if total_w > 0.0 else 0.5

    def eval_total(params: np.ndarray) -> float:
        scales = params[:n_cams]
        shifts = params[n_cams:]
        mv_l = eval_mv_only(params) if pair_samples else 0.0
        fk_l = 0.0
        if fk_weight > 0.0 and fk_obs:
            cam_fk_errs = []
            for ci, (zp_a, zg_a) in enumerate(fk_by_cam):
                if len(zp_a) == 0:
                    continue
                pred_m = np.clip(scales[ci] * zp_a + shifts[ci], 0.04, 4.5)
                r = np.abs(pred_m - zg_a)
                d = 0.055  # 5.5cm Huber knee rejects occluded/background outlier frames cleanly!
                h = np.where(r < d, 0.5 * r * r / d, r - 0.5 * d)
                cam_fk_errs.append(float(np.mean(h)))
            if cam_fk_errs:
                fk_l = float(np.mean(cam_fk_errs))
        log_s = np.log(np.clip(scales, 0.15, 5.0))
        if joint_prior:
            # For Pose-as-Input models (DA3), views are ALREADY jointly aligned in one shared 3D frame:
            # allow global metric scale correction freely, while tightly tying cameras together!
            tie_pen = 0.65 * float(np.var(log_s)) + 1.20 * float(np.mean(shifts ** 2))
            reg = float(0.015 * np.mean(log_s ** 2)) + tie_pen
        else:
            reg = float(prior_strength * np.mean(log_s ** 2) + 0.35 * np.mean(shifts ** 2))
        return mv_l + fk_weight * fk_l + reg

    # Stage 1: independent MV-only coarse scale sweep (also powers Auto-QA!)
    s_grid = (0.25, 0.40, 0.55, 0.70, 0.85, 1.0, 1.15, 1.35, 1.65)
    best_s_mv, best_v_mv = 1.0, 1e9
    if pair_samples:
        for s_try in s_grid:
            v_mv = eval_mv_only(np.concatenate([np.full(n_cams, s_try), np.zeros(n_cams)]))
            if v_mv < best_v_mv:
                best_v_mv, best_s_mv = v_mv, s_try

    calib_qa_ratio = round(s_fk_est / max(0.05, best_s_mv), 3) if (s_fk_est is not None and pair_samples) else None

    # Stage 1B: best starting global scale under joint objective (includes s_fk_est!)
    cand_s = list(s_grid) + ([s_fk_est] if s_fk_est is not None else [])
    best_s, best_v = 1.0, 1e9
    for s_try in cand_s:
        v_try = eval_total(np.concatenate([np.full(n_cams, s_try), np.zeros(n_cams)]))
        if v_try < best_v:
            best_v, best_s = v_try, s_try

    # Stage 2: joint Powell optimization over per-camera (s_c, b_c)
    # Initialize per-camera scales using camera-specific FK ratio if available & hybrid enabled
    s_init = np.full(n_cams, best_s, dtype=np.float64)
    if fk_weight > 0.0:
        for ci, (zp_a, zg_a) in enumerate(fk_by_cam):
            if len(zp_a) >= 2:
                s_c_fk = float(np.clip(np.median(zg_a / np.maximum(1e-3, zp_a)), 0.15, 2.5))
                s_init[ci] = 0.5 * best_s + 0.5 * s_c_fk

    x0 = np.concatenate([s_init, np.zeros(n_cams)])
    bounds = [(0.15, 2.50)] * n_cams + [(-0.15, 0.15)] * n_cams
    try:
        res = minimize(eval_total, x0, method="Powell", bounds=bounds, options={"maxiter": 65, "ftol": 1e-4})
        scales, shifts = res.x[:n_cams], res.x[n_cams:]
    except Exception:
        scales, shifts = s_init, np.zeros(n_cams)

    aligned: dict[str, list[np.ndarray]] = {}
    cam_params: dict[str, dict[str, float]] = {}
    for idx, cname in enumerate(cam_names):
        s, b = float(scales[idx]), float(shifts[idx])
        cam_params[cname] = {"scale": round(s, 4), "shift": round(b, 4)}
        aligned[cname] = [np.clip(s * d.astype(np.float32) + b, 0.03, 10.0) for d in raw_depths[cname]]
    meta_out = {
        "cameras": cam_params,
        "s_mv_coarse": round(best_s_mv, 3),
        "s_fk_est": round(s_fk_est, 3) if s_fk_est is not None else None,
        "calib_qa_ratio": calib_qa_ratio,
        "calib_status": (
            "VERIFIED" if (calib_qa_ratio is not None and 0.72 <= calib_qa_ratio <= 1.38)
            else ("CHECK_CALIB" if calib_qa_ratio is not None else "NO_MV_FK")
        ),
    }
    return aligned, meta_out


def align_multiview_pose_only(
    clip: dict[str, Any],
    raw_depths: dict[str, list[np.ndarray]],
    fit_steps: list[int] | None = None,
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Backward-compatible pure Pose-Only Multi-View Bundle (ZERO FK used)."""
    return align_hybrid_mv_fk(clip, raw_depths, fit_steps=fit_steps, fk_weight=0.0)


def stabilize_temporal_pose_guided(
    clip: dict[str, Any],
    depths: dict[str, list[np.ndarray]],
    sigma_rgb: float = 12.0,
    sigma_rel_d: float = 0.12,
) -> dict[str, list[np.ndarray]]:
    """Zero-GPU-cost Pose-Warped RGB-Gated Bilateral Temporal Filter.

    - Static cameras: blends [t-1, t, t+1] gated by RGB similarity & relative depth agreement.
      Completely eliminates static table/background flicker while leaving moving arms 100% sharp!
    - Moving wrist cameras: warps adjacent frames into frame `t` using exact r4r pose T_{n<-t} + K,
      then applies the same RGB-gated bilateral blend.
    """
    cams = clip["cams"]
    out: dict[str, list[np.ndarray]] = {}
    for cname, d_list in depths.items():
        n_t = len(d_list)
        if n_t < 2:
            out[cname] = d_list
            continue
        is_static = cams[cname]["is_static"]
        frames = cams[cname]["frames"]
        c2ws = cams[cname]["c2ws"]
        Ks = cams[cname]["Ks"]
        H, W = d_list[0].shape
        xs_g, ys_g = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        new_list: list[np.ndarray] = []

        for ti in range(n_t):
            Dt = d_list[ti].astype(np.float32)
            It = frames[ti].astype(np.float32)
            acc_d = Dt.copy()
            acc_w = np.ones_like(Dt, dtype=np.float32)

            for tn in (ti - 1, ti + 1):
                if tn < 0 or tn >= n_t:
                    continue
                Dn = d_list[tn].astype(np.float32)
                In = frames[tn].astype(np.float32)
                if is_static:
                    d_warp = Dn
                    rgb_diff = np.mean(np.abs(It - In), axis=2)
                    valid = np.isfinite(d_warp) & (d_warp > 0.05) & (d_warp < 5.0)
                else:
                    # Warp pixel (u,v,Dt) from frame ti into frame tn via exact r4r pose T_{tn <- ti}
                    T_nt = np.linalg.inv(c2ws[tn]) @ c2ws[ti]
                    Kt, Kn = Ks[ti], Ks[tn]
                    X = (xs_g - float(Kt[0, 2])) * Dt / float(Kt[0, 0])
                    Y = (ys_g - float(Kt[1, 2])) * Dt / float(Kt[1, 1])
                    Z = Dt
                    R = T_nt[:3, :3].astype(np.float32)
                    t = T_nt[:3, 3].astype(np.float32)
                    Xn = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]
                    Yn = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]
                    Zn = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
                    ok_z = Zn > 0.05
                    un = (float(Kn[0, 0]) * Xn / np.where(ok_z, Zn, 1.0) + float(Kn[0, 2])).astype(np.float32)
                    vn = (float(Kn[1, 1]) * Yn / np.where(ok_z, Zn, 1.0) + float(Kn[1, 2])).astype(np.float32)
                    inb = ok_z & (un >= 1.0) & (un < W - 2.0) & (vn >= 1.0) & (vn < H - 2.0)
                    # cv2.remap is C++ SIMD-accelerated (<1ms)!
                    d_n_samp = cv2.remap(Dn, un, vn, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                    rgb_n_samp = cv2.remap(In, un, vn, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                    # Convert neighbor depth d_n_samp back into ti's Z-coordinate via delta (d_n_samp - Zn)
                    d_warp = Dt + (d_n_samp - Zn)
                    rgb_diff = np.mean(np.abs(It - rgb_n_samp), axis=2)
                    valid = inb & (d_n_samp > 0.05) & (d_warp > 0.05) & (d_warp < 5.0)

                rel_d = np.abs(d_warp - Dt) / np.maximum(0.1, Dt)
                w_rgb = np.exp(-0.5 * (rgb_diff / sigma_rgb) ** 2)
                w_geo = np.exp(-0.5 * (rel_d / sigma_rel_d) ** 2)
                w = np.where(valid, 0.85 * w_rgb * w_geo, 0.0).astype(np.float32)
                acc_d += w * d_warp
                acc_w += w

            new_list.append((acc_d / np.maximum(1e-5, acc_w)).astype(np.float32))
        out[cname] = new_list
    return out


def evaluate_multiview_depth(
    clip: dict[str, Any],
    depths: dict[str, list[np.ndarray]],
    eval_steps: list[int] | None = None,
    fk_sample_mode: str = "solid_p20",
) -> dict[str, float | int | None]:
    """Evaluate 5 comprehensive geometric & visual quality metrics on real calibrated r4r multi-view clips.

    When `eval_steps` is provided (e.g. odd held-out frames [1, 3, 5, 7]), FK-MAE, MV-MAE, Inlier@5cm/2cm,
    Photo-Warp-L1, and Edge-Sharpness are computed STRICTLY on those unseen frames (zero data leakage!).
    Temporal flicker is evaluated across all consecutive frame transitions.
    """
    cams = clip["cams"]
    cam_names = list(cams.keys())
    n_steps = len(clip["step_idxs"])
    steps = eval_steps if eval_steps is not None else list(range(n_steps))

    # 1. Held-out FK End-Effector Metric Depth Error (true physical ground truth in mm!)
    fk_errs_mm, fk_absrel, fk_signed_mm = [], [], []
    for ti in steps:
        pts_t = clip["ee_pts"][ti]
        for cname in cam_names:
            D = depths[cname][ti]
            w2c = np.linalg.inv(cams[cname]["c2ws"][ti])
            K = cams[cname]["Ks"][ti]
            for p_w in pts_t:
                p_c = w2c[:3, :3] @ p_w + w2c[:3, 3]
                z_gt = float(p_c[2])
                if not (0.08 < z_gt < 3.0):
                    continue
                u = int(round(K[0, 0] * p_c[0] / z_gt + K[0, 2]))
                v = int(round(K[1, 1] * p_c[1] / z_gt + K[1, 2]))
                z_pred = sample_fk_depth(D, u, v, mode=fk_sample_mode)
                if z_pred is not None:
                    fk_errs_mm.append(abs(z_pred - z_gt) * 1000.0)
                    fk_signed_mm.append((z_pred - z_gt) * 1000.0)
                    fk_absrel.append(abs(z_pred - z_gt) / z_gt)

    # 2. Cross-Camera 3D Geometric Consistency + Photometric Warp Error
    mv_errs_mm, mv_absrel, mv_in5cm, mv_in2cm, photo_l1 = [], [], [], [], []
    for ti in steps:
        for i in range(len(cam_names)):
            for j in range(len(cam_names)):
                if i == j:
                    continue
                ca, cb = cam_names[i], cam_names[j]
                Da, Db = depths[ca][ti], depths[cb][ti]
                Ia, Ib = cams[ca]["frames"][ti], cams[cb]["frames"][ti]
                Ha, Wa = Da.shape
                Hb, Wb = Db.shape
                Ka, Kb = cams[ca]["Ks"][ti], cams[cb]["Ks"][ti]
                T_ba = np.linalg.inv(cams[cb]["c2ws"][ti]) @ cams[ca]["c2ws"][ti]
                ys = np.arange(8, Ha - 8, 6)
                xs = np.arange(8, Wa - 8, 6)
                gx, gy = np.meshgrid(xs, ys)
                u, v = gx.ravel(), gy.ravel()
                za = Da[v, u]
                ok = np.isfinite(za) & (za > 0.08) & (za < 3.5)
                if ok.sum() < 20:
                    continue
                u, v, za = u[ok], v[ok], za[ok]
                pts_a = np.stack([(u - Ka[0, 2]) * za / Ka[0, 0], (v - Ka[1, 2]) * za / Ka[1, 1], za], axis=1)
                pts_b = (pts_a @ T_ba[:3, :3].T) + T_ba[:3, 3]
                zb_proj = pts_b[:, 2]
                okb = zb_proj > 0.08
                if okb.sum() < 20:
                    continue
                u, v, pts_b, zb_proj = u[okb], v[okb], pts_b[okb], zb_proj[okb]
                ub = np.round(Kb[0, 0] * pts_b[:, 0] / zb_proj + Kb[0, 2]).astype(int)
                vb = np.round(Kb[1, 1] * pts_b[:, 1] / zb_proj + Kb[1, 2]).astype(int)
                inb = (ub >= 2) & (ub < Wb - 2) & (vb >= 2) & (vb < Hb - 2)
                if inb.sum() < 20:
                    continue
                u, v, ub, vb, zb_proj = u[inb], v[inb], ub[inb], vb[inb], zb_proj[inb]
                zb_pred = Db[vb, ub]
                okp = np.isfinite(zb_pred) & (zb_pred > 0.08) & (zb_pred < 3.5)
                if okp.sum() < 20:
                    continue
                diff = np.abs(zb_proj[okp] - zb_pred[okp])
                cov = diff < 0.60
                if cov.sum() >= 15:
                    d_cov = diff[cov]
                    r_cov = d_cov / np.maximum(0.1, zb_pred[okp][cov])
                    mv_errs_mm.append(float(np.median(d_cov) * 1000.0))
                    mv_absrel.append(float(np.median(r_cov)))
                    mv_in5cm.append(float(np.mean(d_cov < 0.05) * 100.0))
                    mv_in2cm.append(float(np.mean(d_cov < 0.02) * 100.0))
                    rgb_a = Ia[v[okp][cov], u[okp][cov]].astype(np.float32)
                    rgb_b = Ib[vb[okp][cov], ub[okp][cov]].astype(np.float32)
                    photo_l1.append(float(np.mean(np.abs(rgb_a - rgb_b))))

    # 3. Temporal Depth Stability (all consecutive transitions on static cameras)
    temp_jitters = []
    for cname in cam_names:
        if not cams[cname]["is_static"] or n_steps < 2:
            continue
        for ti in range(n_steps - 1):
            I0 = cams[cname]["frames"][ti].astype(np.float32)
            I1 = cams[cname]["frames"][ti + 1].astype(np.float32)
            D0 = depths[cname][ti].astype(np.float64)
            D1 = depths[cname][ti + 1].astype(np.float64)
            static_mask = (np.mean(np.abs(I1 - I0), axis=2) < 8.0) & np.isfinite(D0) & np.isfinite(D1) & (D0 > 0.1) & (D1 > 0.1)
            if static_mask.sum() > 200:
                rel = np.abs(D1[static_mask] - D0[static_mask]) / np.maximum(0.1, D0[static_mask])
                temp_jitters.append(float(np.median(rel) * 100.0))

    # 4. Boundary / Edge Sharpness (on held-out eval steps)
    edge_scores = []
    for cname in cam_names:
        for ti in steps:
            gray = cv2.cvtColor(cams[cname]["frames"][ti], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            inv_d = 1.0 / np.clip(depths[cname][ti].astype(np.float32), 0.08, 10.0)
            inv_d = (inv_d - np.percentile(inv_d, 5)) / max(1e-5, np.percentile(inv_d, 95) - np.percentile(inv_d, 5))
            gx_i = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_i = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag_i = np.hypot(gx_i, gy_i)
            gx_d = cv2.Sobel(inv_d, cv2.CV_32F, 1, 0, ksize=3)
            gy_d = cv2.Sobel(inv_d, cv2.CV_32F, 0, 1, ksize=3)
            mag_d = np.hypot(gx_d, gy_d)
            thr = np.percentile(mag_i, 90)
            edge_m = mag_i >= thr
            bg_m = mag_i < np.percentile(mag_i, 50)
            if edge_m.sum() > 50 and bg_m.sum() > 50:
                sharp = float(np.median(mag_d[edge_m]) / max(1e-4, np.median(mag_d[bg_m]) + 0.02))
                edge_scores.append(min(10.0, sharp))

    return {
        "fk_mae_mm": round(float(np.median(fk_errs_mm)), 1) if fk_errs_mm else None,
        "fk_absrel": round(float(np.median(fk_absrel)), 4) if fk_absrel else None,
        "fk_bias_mm": round(float(np.median(fk_signed_mm)), 1) if fk_signed_mm else None,
        "fk_samples": len(fk_errs_mm),
        "mv_mae_mm": round(float(np.mean(mv_errs_mm)), 1) if mv_errs_mm else None,
        "mv_absrel": round(float(np.mean(mv_absrel)), 4) if mv_absrel else None,
        "mv_inlier_5cm_pct": round(float(np.mean(mv_in5cm)), 1) if mv_in5cm else None,
        "mv_inlier_2cm_pct": round(float(np.mean(mv_in2cm)), 1) if mv_in2cm else None,
        "photo_warp_l1": round(float(np.mean(photo_l1)), 1) if photo_l1 else None,
        "temp_flicker_pct": round(float(np.mean(temp_jitters)), 2) if temp_jitters else None,
        "edge_sharpness": round(float(np.mean(edge_scores)), 2) if edge_scores else None,
    }
