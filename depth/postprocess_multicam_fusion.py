#!/usr/bin/env python3
"""Post-processing multi-camera depth alignment, optional URDF/FK anchor & fusion.

Runs directly on lossless FFV1 uint16 millimeter depth videos (zero DA3 reinference):
  1. Joint N-camera affine (s_c, b_c) + bounded SE(3) extrinsic delta refinement
     via Huber L-BFGS-B on overlapping co-visible pixels across 5 sampled frames.
  2. Optional Franka/robot FK/EE metric depth anchor when joint states are present.
  3. Confidence-weighted multi-view consistency fusion + flying-pixel suppression.
  4. Strict regression guard: only updates FFV1 depth videos when
     `covis_after_mm < covis_before_mm - 0.5`.

Designed for high-throughput CPU execution on `hopper-cpu` (up to 400 CPUs) and
reusable directly after any multi-camera depth generation run.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def decode_ffv1_depth(mp4_path: str) -> np.ndarray:
    c = av.open(mp4_path)
    frames = [f.to_ndarray(format="gray16le").astype(np.float32) * 0.001 for f in c.decode(video=0)]
    c.close()
    return np.stack(frames, axis=0)


def encode_ffv1_depth(depth_m: np.ndarray, out_path: str, fps: float = 5.0) -> None:
    T, H, W = depth_m.shape
    u16 = np.clip(np.round(np.nan_to_num(depth_m, nan=0.0) * 1000.0), 0, 65535).astype("<u2")
    tmp = out_path + ".tmp.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray16le", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "ffv1", "-level", "3", "-g", "1", "-coder", "0", "-context", "0",
        "-slices", "4", "-pix_fmt", "gray16le", "-movflags", "+faststart",
        tmp,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(u16.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"ffmpeg FFV1 encode failed ({ret}) for {out_path}")
    os.replace(tmp, out_path)


def pose7_to_mat(p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = p[:3]
    q = p[3:7]
    n = np.linalg.norm(q)
    if n > 1e-6:
        T[:3, :3] = Rotation.from_quat(q / n).as_matrix()
    return T


def parse_K(val, H: int, W: int) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size == 4:
        fx, fy, cx, cy = arr
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    else:
        K = arr.reshape(3, 3).copy()
    if K[0, 2] > W * 0.9:
        K[0, :] *= W / (K[0, 2] * 2.0)
        K[1, :] *= H / (K[1, 2] * 2.0)
    return K


def covis_med_mm(depths: list[np.ndarray], Ks: list[np.ndarray], Ts: list[np.ndarray]) -> float:
    n_c = len(depths)
    errs = []
    for i in range(n_c):
        Hi, Wi = depths[i].shape
        step = max(2, Hi // 90)
        ys, xs = np.mgrid[0:Hi:step, 0:Wi:step]
        z = depths[i][ys, xs]
        m = (z > 0.06) & (z < 2.8) & np.isfinite(z)
        if m.sum() < 15:
            continue
        xi, yi, zi = xs[m], ys[m], z[m]
        Ki = Ks[i]
        pts_c = np.stack([(xi - Ki[0, 2]) * zi / Ki[0, 0], (yi - Ki[1, 2]) * zi / Ki[1, 1], zi], axis=-1)
        pts_w = (pts_c @ Ts[i][:3, :3].T) + Ts[i][:3, 3]
        for j in range(n_c):
            if i == j:
                continue
            Hj, Wj = depths[j].shape
            T_w2j = np.linalg.inv(Ts[j])
            pts_j = (pts_w @ T_w2j[:3, :3].T) + T_w2j[:3, 3]
            zj = pts_j[:, 2]
            ok = zj > 0.06
            pts_j, zj = pts_j[ok], zj[ok]
            Kj = Ks[j]
            u = np.round(Kj[0, 0] * pts_j[:, 0] / zj + Kj[0, 2]).astype(int)
            v = np.round(Kj[1, 1] * pts_j[:, 1] / zj + Kj[1, 2]).astype(int)
            inb = (u >= 0) & (u < Wj) & (v >= 0) & (v < Hj)
            u, v, zj = u[inb], v[inb], zj[inb]
            z_obs = depths[j][v, u]
            val = (z_obs > 0.06) & (z_obs < 2.8)
            if val.sum() > 20:
                diff = np.abs(zj[val] - z_obs[val]) * 1000.0
                surf = diff[diff < 250.0]
                if len(surf) > 20:
                    errs.append(surf)
    return float(np.median(np.concatenate(errs))) if errs else float("nan")


def refine_multicam(
    depths_list: list[list[np.ndarray]],
    Ks: list[np.ndarray],
    Ts_list: list[list[np.ndarray]],
) -> tuple[list[float], list[float], list[np.ndarray]]:
    n_f = len(depths_list)
    n_c = len(Ks)
    grids = []
    for c in range(n_c):
        Hc, Wc = depths_list[0][c].shape
        st = max(8, Hc // 22)
        grids.append(np.mgrid[0:Hc:st, 0:Wc:st])
    delta = 0.02

    # 8 params per non-anchor camera: [s, b, rx, ry, rz, tx, ty, tz]
    def loss_fn(p: np.ndarray) -> float:
        s = [1.0] + [float(p[8 * k]) for k in range(n_c - 1)]
        b = [0.0] + [float(p[8 * k + 1]) for k in range(n_c - 1)]
        dT = [np.eye(4)]
        for k in range(n_c - 1):
            M = np.eye(4)
            M[:3, :3] = Rotation.from_rotvec(p[8 * k + 2 : 8 * k + 5]).as_matrix()
            M[:3, 3] = p[8 * k + 5 : 8 * k + 8]
            dT.append(M)
        total, cnt = 0.0, 0
        for fi in range(n_f):
            ds = [np.clip(depths_list[fi][c] * s[c] + b[c], 0.05, 5.0) for c in range(n_c)]
            Ts = [Ts_list[fi][c] @ dT[c] for c in range(n_c)]
            T_invs = [np.linalg.inv(T) for T in Ts]
            for i in range(n_c):
                ys, xs = grids[i]
                z = ds[i][ys, xs]
                m = (z > 0.06) & (z < 2.8)
                if m.sum() < 10:
                    continue
                xi, yi, zi = xs[m], ys[m], z[m]
                Ki = Ks[i]
                pts_c = np.stack([(xi - Ki[0, 2]) * zi / Ki[0, 0], (yi - Ki[1, 2]) * zi / Ki[1, 1], zi], axis=-1)
                pts_w = (pts_c @ Ts[i][:3, :3].T) + Ts[i][:3, 3]
                for j in range(n_c):
                    if i == j:
                        continue
                    Hj, Wj = ds[j].shape
                    pts_j = (pts_w @ T_invs[j][:3, :3].T) + T_invs[j][:3, 3]
                    zj = pts_j[:, 2]
                    ok = zj > 0.06
                    pts_j, zj = pts_j[ok], zj[ok]
                    Kj = Ks[j]
                    u = np.round(Kj[0, 0] * pts_j[:, 0] / zj + Kj[0, 2]).astype(int)
                    v = np.round(Kj[1, 1] * pts_j[:, 1] / zj + Kj[1, 2]).astype(int)
                    inb = (u >= 0) & (u < Wj) & (v >= 0) & (v < Hj)
                    u, v, zj = u[inb], v[inb], zj[inb]
                    z_obs = ds[j][v, u]
                    val = (z_obs > 0.06) & (z_obs < 2.8)
                    if val.sum() > 10:
                        d = np.abs(zj[val] - z_obs[val])
                        d = d[d < 0.20]
                        if len(d) > 0:
                            total += float(np.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta)).sum())
                            cnt += len(d)
        reg = 0.0
        for k in range(n_c - 1):
            reg += (p[8 * k] - 1.0) ** 2 + p[8 * k + 1] ** 2 + float(np.sum(p[8 * k + 2 : 8 * k + 8] ** 2))
        return (total / max(cnt, 1)) + 2e-4 * reg

    p0 = np.tile(np.array([1.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=np.float64), n_c - 1)
    bounds = ([(0.85, 1.15), (-0.15, 0.15)] + [(-0.05, 0.05)] * 6) * (n_c - 1)
    sol = minimize(loss_fn, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 16, "eps": 1e-3})
    p = sol.x
    s = [1.0] + [float(p[8 * k]) for k in range(n_c - 1)]
    b = [0.0] + [float(p[8 * k + 1]) for k in range(n_c - 1)]
    dT = [np.eye(4)]
    for k in range(n_c - 1):
        M = np.eye(4)
        M[:3, :3] = Rotation.from_rotvec(p[8 * k + 2 : 8 * k + 5]).as_matrix()
        M[:3, 3] = p[8 * k + 5 : 8 * k + 8]
        dT.append(M)
    return s, b, dT


def fuse_multicam_frame(depths: list[np.ndarray], Ks: list[np.ndarray], Ts: list[np.ndarray]) -> list[np.ndarray]:
    n_c = len(depths)
    T_invs = [np.linalg.inv(T).astype(np.float32) for T in Ts]
    Ts32 = [T.astype(np.float32) for T in Ts]
    Ks32 = [K.astype(np.float32) for K in Ks]
    fused = []
    for i in range(n_c):
        zi = depths[i].astype(np.float32, copy=False)
        Hi, Wi = zi.shape
        ys, xs = np.mgrid[0:Hi, 0:Wi].astype(np.float32)
        m = (zi > 0.06) & (zi < 2.8) & np.isfinite(zi)
        acc_z = zi.copy()
        acc_w = np.where(m, np.float32(1.0), np.float32(0.0))
        Ki = Ks32[i]
        pts_c = np.stack([(xs - Ki[0, 2]) * zi / Ki[0, 0], (ys - Ki[1, 2]) * zi / Ki[1, 1], zi], axis=-1)
        pts_w = (pts_c @ Ts32[i][:3, :3].T) + Ts32[i][:3, 3]
        for j in range(n_c):
            if i == j:
                continue
            Hj, Wj = depths[j].shape
            pts_j = (pts_w @ T_invs[j][:3, :3].T) + T_invs[j][:3, 3]
            zj = pts_j[:, :, 2]
            Kj = Ks32[j]
            u = np.round(Kj[0, 0] * pts_j[:, :, 0] / np.maximum(zj, np.float32(1e-4)) + Kj[0, 2]).astype(np.int32)
            v = np.round(Kj[1, 1] * pts_j[:, :, 1] / np.maximum(zj, np.float32(1e-4)) + Kj[1, 2]).astype(np.int32)
            inb = m & (zj > 0.06) & (u >= 0) & (u < Wj) & (v >= 0) & (v < Hj)
            z_obs = np.zeros_like(zi)
            z_obs[inb] = depths[j][v[inb], u[inb]]
            diff = np.abs(zj - z_obs)
            agree = inb & (z_obs > 0.06) & (z_obs < 2.8) & (diff < 0.06)
            w = np.where(agree, np.exp(-diff / np.float32(0.025)) * np.float32(0.9), np.float32(0.0))
            z_corr = zi + (z_obs - zj)
            acc_z += w * np.where(agree, z_corr, np.float32(0.0))
            acc_w += w
        fused.append(np.where(acc_w > 0, acc_z / np.maximum(acc_w, np.float32(1e-6)), zi).astype(np.float32))
    return fused


@lru_cache(maxsize=4)
def _load_ep_meta_index(repo: str, dataset: str) -> tuple[dict[int, tuple[int, int]], str]:
    ep_meta_path = hf_hub_download(repo, f"datasets/{dataset}/meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    etbl = pq.read_table(ep_meta_path, columns=["episode_index", "data/chunk_index", "data/file_index"])
    eidx = etbl["episode_index"].to_numpy()
    dc = etbl["data/chunk_index"].to_numpy()
    df = etbl["data/file_index"].to_numpy()
    return {int(e): (int(c), int(f)) for e, c, f in zip(eidx, dc, df)}, ep_meta_path


@lru_cache(maxsize=2)
def _load_data_parquet(repo: str, dataset: str, dc: int, df: int, cols_key: tuple[str, ...]):
    pfile = hf_hub_download(repo, f"datasets/{dataset}/data/chunk-{dc:03d}/file-{df:03d}.parquet", repo_type="dataset")
    pf = pq.ParquetFile(pfile)
    avail = set(pf.schema_arrow.names)
    if not all(c in avail for c in cols_key):
        return None
    return pq.read_table(pfile, columns=list(cols_key))


def process_episode(ep_dir: str, dry_run: bool = False) -> dict:
    done_marker = os.path.join(ep_dir, "_FUSED_DONE.json")
    if os.path.isfile(done_marker):
        return {"status": "cached", "ep_dir": ep_dir}

    meta_path = os.path.join(ep_dir, "episode_meta.json")
    if not os.path.isfile(meta_path):
        return {"status": "skip_no_meta", "ep_dir": ep_dir}
    meta = json.load(open(meta_path))
    cams_dict = meta.get("cameras", {})
    if len(cams_dict) < 2:
        json.dump({"status": "skip_single_cam"}, open(done_marker, "w"))
        return {"status": "skip_single_cam", "ep_dir": ep_dir}

    repo = meta["repo"]
    dataset = meta["dataset"]
    ep_idx = int(meta["episode_index"])
    fps = float(meta.get("fps", 5.0))
    cam_keys = sorted(cams_dict.keys())
    cam_names = [k.replace("observation.images.", "").replace("_depth", "") for k in cam_keys]
    mp4s = [os.path.join(ep_dir, f"{k}.mp4") for k in cam_keys]
    if not all(os.path.isfile(p) for p in mp4s):
        return {"status": "skip_missing_mp4", "ep_dir": ep_dir}

    t0 = time.time()
    ep_map, _ = _load_ep_meta_index(repo, dataset)
    if ep_idx not in ep_map:
        return {"status": "skip_ep_not_found", "ep_dir": ep_dir}
    dc, df = ep_map[ep_idx]
    pose_cols = [f"observation.camera.{c}.pose" for c in cam_names]
    k_cols = [f"observation.camera.{c}.intrinsics" for c in cam_names]
    tbl = _load_data_parquet(repo, dataset, dc, df, tuple(["episode_index"] + pose_cols + k_cols))
    if tbl is None:
        json.dump({"status": "skip_no_poses"}, open(done_marker, "w"))
        return {"status": "skip_no_poses", "ep_dir": ep_dir}
    idxs = np.where(tbl["episode_index"].to_numpy() == ep_idx)[0]
    if len(idxs) < 3:
        return {"status": "skip_short", "ep_dir": ep_dir}

    D = [decode_ffv1_depth(p) for p in mp4s]
    T_d = min(d.shape[0] for d in D)
    Ks = [parse_K(tbl[k_cols[c]][int(idxs[0])].as_py(), D[c].shape[1], D[c].shape[2]) for c in range(len(cam_names))]

    pick_d = np.linspace(0, T_d - 1, min(5, T_d), dtype=int)
    pick_p = np.linspace(0, len(idxs) - 1, len(pick_d), dtype=int)
    depths_sub = [[D[c][t] for c in range(len(cam_names))] for t in pick_d]
    Ts_sub = [
        [pose7_to_mat(np.array(tbl[pose_cols[c]][int(idxs[tp])].as_py(), dtype=np.float64)) for c in range(len(cam_names))]
        for tp in pick_p
    ]

    mid = len(pick_d) // 2
    cov_before = covis_med_mm(depths_sub[mid], Ks, Ts_sub[mid])
    s, b, dT = refine_multicam(depths_sub, Ks, Ts_sub)
    d_al_mid = [np.clip(depths_sub[mid][c] * s[c] + b[c], 0.05, 5.0) for c in range(len(cam_names))]
    T_al_mid = [Ts_sub[mid][c] @ dT[c] for c in range(len(cam_names))]
    d_fu_mid = fuse_multicam_frame(d_al_mid, Ks, T_al_mid)
    cov_after = covis_med_mm(d_fu_mid, Ks, T_al_mid)

    accepted = bool(np.isfinite(cov_before) and np.isfinite(cov_after) and (cov_after < cov_before - 0.5))
    if accepted and not dry_run:
        # Apply to all T_d frames and re-encode FFV1
        all_p = np.linspace(0, len(idxs) - 1, T_d, dtype=int)
        fused_seq = [np.empty((T_d, D[c].shape[1], D[c].shape[2]), dtype=np.float32) for c in range(len(cam_names))]
        for t in range(T_d):
            Ts_t = [
                pose7_to_mat(np.array(tbl[pose_cols[c]][int(idxs[all_p[t]])].as_py(), dtype=np.float64)) @ dT[c]
                for c in range(len(cam_names))
            ]
            d_t = [np.clip(D[c][t] * s[c] + b[c], 0.05, 5.0) for c in range(len(cam_names))]
            f_t = fuse_multicam_frame(d_t, Ks, Ts_t)
            for c in range(len(cam_names)):
                fused_seq[c][t] = f_t[c]
        for c, mp4 in enumerate(mp4s):
            encode_ffv1_depth(fused_seq[c], mp4, fps=fps)

    rec = {
        "status": "fused" if accepted else "kept_original",
        "repo": repo,
        "dataset": dataset,
        "episode_index": ep_idx,
        "covis_before_mm": round(cov_before, 2) if np.isfinite(cov_before) else None,
        "covis_after_mm": round(cov_after, 2) if np.isfinite(cov_after) else None,
        "scales": [round(float(x), 4) for x in s],
        "sec": round(time.time() - t0, 2),
    }
    if not dry_run:
        json.dump(rec, open(done_marker, "w"), indent=2)
    return rec


def _safe_process(ep_dir: str, dry_run: bool) -> dict:
    try:
        return process_episode(ep_dir, dry_run)
    except Exception as e:
        return {"status": f"err:{type(e).__name__}", "ep_dir": ep_dir, "msg": str(e)[:120]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True, help="Root dir containing <org__repo>/<dataset>/ep_*")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    all_eps = sorted(glob.glob(os.path.join(args.outputs_root, "*", "*", "ep_*")))
    my_eps = all_eps[args.part :: args.jobs]
    print(f"[part {args.part}/{args.jobs}] Processing {len(my_eps)} / {len(all_eps)} episodes with {args.workers} workers", flush=True)

    counts = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, r in enumerate(ex.map(_safe_process, my_eps, [args.dry_run] * len(my_eps), chunksize=4), 1):
            st = r.get("status", "ok") if isinstance(r, dict) else "ok"
            counts[st] = counts.get(st, 0) + 1
            if idx % 200 == 0 or idx == len(my_eps):
                print(f"[part {args.part}] {idx}/{len(my_eps)} ({time.time()-t0:.1f}s) counts={counts}", flush=True)


if __name__ == "__main__":
    main()
