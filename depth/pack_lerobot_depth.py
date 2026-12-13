"""Lossless LeRobot v3 FFV1 v3 Depth Packager & 2-Phase Atomic HF Hub Uploader.

Packs per-episode lossless FFV1 v3 (`-level 3 -g 1 -coder 0 -context 0 -slices 4 -pix_fmt gray16le
+faststart`) depth MP4s into LeRobot v3 chunked MP4s (`videos/<obs_key>_depth/chunk-XXX/file-YYY.mp4`,
~200 MB/file) using `ffmpeg -f concat -c copy -movflags +faststart` (zero re-encode, bit-exact),
updates `meta/info.json` + `meta/episodes/**/*.parquet`, and uploads cleanly in 2 phases to a
Hugging Face dataset repository:

  Phase 1: Upload all `videos/<obs_key>_depth/chunk-XXX/file-YYY.mp4` via `huggingface_hub` 2.x
           Xet `pipelined_upload` (streamed multi-commit, resumable — skips files already on HF
           with matching byte size). Live `meta/` stays untouched during video upload.
  Phase 2: Verify 100% of uploaded chunk MP4s and exact byte sizes on HF, then atomically commit
           updated `meta/info.json` and `meta/episodes/**/*.parquet` in ONE single commit.

Local raw per-episode outputs under `--outputs-dir` are never modified or deleted; only the
temporary concatenated staging directory under `--stage-dir` is cleaned up after a verified upload.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import av
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import CommitOperationAdd, HfApi

from depth.lerobot_hf_io import join_rel, list_meta_episode_files, load_hf_token

try:
    from huggingface_hub._upload_pipeline import pipelined_upload
except Exception:
    pipelined_upload = None


TARGET_CHUNK_MB = 200.0
DEPTH_FPS = 5.0
DEPTH_SOURCE_TAG = "V4-Turbo (DA3-LARGE-1.1 + DA3METRIC-LARGE + PropGate CUDA/Triton)"


def probe_mp4_header(mp4_path: Path) -> tuple[int, int, int, int] | None:
    """Fast header-only probe returning (nb_frames, width, height, size_bytes) or None if invalid."""
    try:
        sz = mp4_path.stat().st_size
        if sz < 256:
            return None
        with av.open(str(mp4_path)) as c:
            if not c.streams.video:
                return None
            st = c.streams.video[0]
            nf = int(st.frames or 0)
            w = int(st.width or 0)
            h = int(st.height or 0)
            if nf <= 0 or w <= 0 or h <= 0:
                return None
            return nf, w, h, sz
    except Exception:
        return None


def concat_ffv1_group(
    ep_items: list[tuple[int, Path, int]],
    out_mp4: Path,
    tmp_list_path: Path,
    fps: float = DEPTH_FPS,
) -> tuple[int, list[tuple[int, float, float]]]:
    """Losslessly concatenate intra-only FFV1 v3 MP4s via `-c copy -movflags +faststart` and verify."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_list_path.parent.mkdir(parents=True, exist_ok=True)
    expected_frames = 0
    spans: list[tuple[int, float, float]] = []
    with open(tmp_list_path, "w") as f:
        for ei, p, nf in ep_items:
            p_esc = str(p).replace("'", "'\\''")
            f.write(f"file '{p_esc}'\n")
            from_ts = round(expected_frames / fps, 6)
            to_ts = round((expected_frames + nf) / fps, 6)
            spans.append((ei, from_ts, to_ts))
            expected_frames += nf

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(tmp_list_path),
        "-c", "copy", "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.check_call(cmd, timeout=600)
    tmp_list_path.unlink(missing_ok=True)

    with av.open(str(out_mp4)) as c:
        st = c.streams.video[0]
        got_frames = int(st.frames or 0)
        if got_frames != expected_frames:
            raise RuntimeError(f"Concat frame mismatch on {out_mp4}: got {got_frames} != expected {expected_frames}")
    with open(out_mp4, "rb") as fb:
        if b"moov" not in fb.read(16384):
            raise RuntimeError(f"Concat MP4 missing early moov (+faststart): {out_mp4}")

    return expected_frames, spans


def build_depth_feature_entry(rgb_feat: dict[str, Any], h: int, w: int, fps: float = DEPTH_FPS) -> dict[str, Any]:
    """Build LeRobot v3 lossless FFV1 v3 gray16le depth feature schema."""
    rgb_info = dict(rgb_feat.get("info") or {})
    depth_info: dict[str, Any] = {
        "video.height": int(h),
        "video.width": int(w),
        "video.codec": "ffv1",
        "video.pix_fmt": "gray16le",
        "video.fps": float(fps),
        "video.channels": 1,
        "has_audio": False,
        "video.g": 1,
        "video.crf": None,
        "video.preset": None,
        "video.fast_decode": None,
        "video.video_backend": "pyav",
        "video.extra_options": {"level": 3, "coder": 0, "context": 0, "slices": 4},
        "video.faststart": True,
        "video.depth_min": 0.0,
        "video.depth_max": 65.535,
        "video.use_log": False,
        "is_depth_map": True,
        "video.is_depth_map": True,
        "depth_unit": "mm",
        "video.output_unit": "m",
        "depth_scale": 0.001,
        "invalid_code": 0,
        "invalid_code_note": "Raw uint16 millimetres (0 = invalid / out-of-range; divide by 1000.0 for metres).",
        "depth.source": DEPTH_SOURCE_TAG,
        "camera.depth_key": None,
    }
    for k in (
        "camera.role", "camera.view", "camera.mount", "camera.global", "camera.side",
        "camera.extrinsics_frame", "camera.lens", "camera.calibrated",
        "camera.pose_key", "camera.intrinsics_key", "camera.distortion_key",
    ):
        if k in rgb_info:
            depth_info[k] = rgb_info[k]
    depth_info["camera.main"] = False
    return {
        "dtype": "video",
        "shape": [int(h), int(w), 1],
        "names": ["height", "width", "channel"],
        "info": depth_info,
    }


def list_remote_mp4_sizes(api: HfApi, repo: str, remote_dir: str) -> dict[str, int]:
    """Return {path_in_repo: size_bytes} for all .mp4 files under remote_dir."""
    try:
        out: dict[str, int] = {}
        for entry in api.list_repo_tree(repo, path_in_repo=remote_dir, repo_type="dataset", recursive=True):
            p = getattr(entry, "path", "")
            if p.endswith(".mp4"):
                out[p] = int(getattr(entry, "size", -1) or -1)
        return out
    except Exception:
        return {}


def _download_bytes(url: str, dest: Path, hdrs: dict[str, str], retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=hdrs, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return dest


def upload_video_operations(
    api: HfApi,
    repo: str,
    add_ops: list[CommitOperationAdd],
    commit_message: str,
    batch_fallback_size: int = 80,
) -> None:
    """Upload chunked depth MP4s using HF Hub 2.x Xet `pipelined_upload` (or batched `create_commit`)."""
    if not add_ops:
        print("    All chunk MP4s already present on HF with exact byte sizes.", flush=True)
        return
    if pipelined_upload is not None:
        pipelined_upload(
            api,
            repo_id=repo,
            repo_type="dataset",
            add_operations=add_ops,
            delete_operations=[],
            commit_message=commit_message,
        )
        return
    n_batches = (len(add_ops) + batch_fallback_size - 1) // batch_fallback_size
    for bi in range(n_batches):
        batch = add_ops[bi * batch_fallback_size : (bi + 1) * batch_fallback_size]
        api.create_commit(
            repo_id=repo,
            repo_type="dataset",
            operations=batch,
            commit_message=f"{commit_message} (batch {bi + 1}/{n_batches})",
            num_threads=8,
        )


def pack_and_upload_dataset(
    outputs_dir: Path,
    stage_root: Path,
    repo: str,
    ds_prefix: str = "",
    fps: float = DEPTH_FPS,
    workers: int = 16,
    dry_run: bool = False,
    force_repack: bool = False,
    overwrite_existing_depth: bool = False,
    cleanup_stage: bool = True,
) -> dict[str, Any]:
    """Pack per-episode FFV1 MP4s under `outputs_dir/ep_*/*_depth.mp4` and upload atomically to HF."""
    t0 = time.perf_counter()
    ds_prefix = ds_prefix.strip("/")
    tok = load_hf_token()
    if not tok:
        raise RuntimeError("HF_TOKEN not found in env, HF_HOME/token, or ~/.cache/huggingface/token")
    api = HfApi(token=tok)
    hdrs = {"Authorization": f"Bearer {tok}"}

    by_vkey: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    if outputs_dir.exists():
        for ep_dir in sorted(outputs_dir.glob("ep_*")):
            try:
                ei = int(ep_dir.name.split("_")[1])
            except Exception:
                continue
            for mp4 in ep_dir.glob("*_depth.mp4"):
                by_vkey[mp4.stem].append((ei, mp4))

    if not by_vkey:
        return {"repo": repo, "ds_prefix": ds_prefix, "status": "skipped_no_depth"}

    raw_counts = {}
    for vkey in sorted(by_vkey):
        by_vkey[vkey].sort(key=lambda x: x[0])
        raw_counts[vkey] = len(by_vkey[vkey])

    base_url = f"https://huggingface.co/datasets/{repo}/resolve/main"
    info_rel = join_rel(ds_prefix, "meta/info.json")
    info_url = f"{base_url}/{info_rel}"
    r_info = requests.get(info_url, headers=hdrs, timeout=60)
    r_info.raise_for_status()
    info = r_info.json()

    if not overwrite_existing_depth:
        for vkey in sorted(by_vkey):
            existing_feat = info.get("features", {}).get(vkey)
            if existing_feat is not None:
                src = (existing_feat.get("info") or {}).get("depth.source", "")
                if "V4-Turbo" not in src:
                    return {
                        "repo": repo,
                        "ds_prefix": ds_prefix,
                        "status": "skipped_existing_native_depth",
                        "existing_depth_key": vkey,
                    }

    chunks_size = int(info.get("chunks_size", 1000))
    target_bytes = int(float(info.get("video_files_size_in_mb", TARGET_CHUNK_MB)) * 1024 * 1024)
    vtmpl = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"

    stage_vid_root = stage_root / "videos_repo"
    stage_meta_root = stage_root / "meta_repo"
    tmp_lists_dir = stage_root / "tmp_lists"
    pack_marker = stage_root / "_PACK_COMPLETE.json"

    reuse_pack = False
    if pack_marker.exists() and not force_repack:
        try:
            pm = json.loads(pack_marker.read_text())
            if pm.get("raw_counts") == raw_counts and pm.get("ds_prefix") == ds_prefix:
                reuse_pack = True
        except Exception:
            reuse_pack = False

    meta_out_dir = stage_meta_root / ds_prefix / "meta" if ds_prefix else stage_meta_root / "meta"

    if reuse_pack:
        pm = json.loads(pack_marker.read_text())
        vkeys_sorted = pm["depth_keys"]
        vkey_file_counts = pm["vkey_file_counts"]
        total_concat_files = int(pm["chunk_mp4_files"])
        total_concat_bytes = int(pm["total_concat_bytes"])
        total_frames_all = int(pm["total_frames"])
        annotated_meta_rows = int(pm["annotated_episodes"])
        total_meta_rows = int(pm["total_episodes"])
        bad_files = int(pm["bad_raw_files_skipped"])
        pack_s = float(pm["pack_s"])
    else:
        if stage_root.exists():
            shutil.rmtree(stage_root)
        stage_vid_root.mkdir(parents=True, exist_ok=True)
        stage_meta_root.mkdir(parents=True, exist_ok=True)
        tmp_lists_dir.mkdir(parents=True, exist_ok=True)

        ep_map: dict[str, dict[int, tuple[int, int, float, float]]] = {}
        vkey_hw: dict[str, tuple[int, int]] = {}
        vkey_file_counts = {}
        total_concat_bytes = 0
        total_concat_files = 0
        total_frames_all = 0
        bad_files = 0

        for vkey in sorted(by_vkey):
            items = by_vkey[vkey]
            probed: list[tuple[int, Path, int, int, int, int]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(probe_mp4_header, p): (ei, p) for ei, p in items}
                for fut in as_completed(futs):
                    ei, p = futs[fut]
                    res = fut.result()
                    if res is None:
                        bad_files += 1
                        continue
                    nf, w, h, sz = res
                    probed.append((ei, p, nf, w, h, sz))
            probed.sort(key=lambda x: x[0])
            if not probed:
                raise RuntimeError(f"0 valid MP4s for {vkey}")
            vkey_hw[vkey] = (probed[0][4], probed[0][3])

            groups: list[tuple[int, int, list[tuple[int, Path, int]]]] = []
            cur_grp: list[tuple[int, Path, int]] = []
            cur_sz = 0
            g_idx = 0
            for ei, p, nf, _w, _h, sz in probed:
                if cur_grp and (cur_sz + sz > target_bytes or len(cur_grp) >= 4000):
                    groups.append((g_idx // chunks_size, g_idx % chunks_size, cur_grp))
                    g_idx += 1
                    cur_grp = []
                    cur_sz = 0
                cur_grp.append((ei, p, nf))
                cur_sz += sz
            if cur_grp:
                groups.append((g_idx // chunks_size, g_idx % chunks_size, cur_grp))

            ep_map[vkey] = {}
            vkey_file_counts[vkey] = len(groups)

            def _run_one(g_spec: tuple[int, int, list[tuple[int, Path, int]]]):
                ci, fi, grp = g_spec
                rel_vpath = vtmpl.format(video_key=vkey, chunk_index=ci, file_index=fi)
                out_p = stage_vid_root / join_rel(ds_prefix, rel_vpath)
                lst_p = tmp_lists_dir / f"{vkey}_c{ci:03d}_f{fi:03d}.txt"
                nf_tot, spans = concat_ffv1_group(grp, out_p, lst_p, fps=fps)
                return ci, fi, nf_tot, out_p.stat().st_size, spans

            with ThreadPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(_run_one, g) for g in groups]):
                    ci, fi, nf_tot, out_sz, spans = fut.result()
                    total_frames_all += nf_tot
                    total_concat_bytes += out_sz
                    total_concat_files += 1
                    for ei, fts, tts in spans:
                        ep_map[vkey][ei] = (ci, fi, fts, tts)

        vkeys_sorted = sorted(ep_map.keys())
        for vkey in vkeys_sorted:
            obs_key = vkey[: -len("_depth")]
            h, w = vkey_hw[vkey]
            rgb_feat = info.get("features", {}).get(obs_key, {})
            if obs_key in info.get("features", {}):
                info["features"][obs_key].setdefault("info", {})["camera.depth_key"] = vkey
            info["features"][vkey] = build_depth_feature_entry(rgb_feat, h, w, fps=fps)

        meta_out_dir.mkdir(parents=True, exist_ok=True)
        (meta_out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")

        ep_parquets = list_meta_episode_files(repo, ds_prefix, hdrs)
        if not ep_parquets:
            raise RuntimeError(f"No meta/episodes/*.parquet found in {repo}/{ds_prefix}")

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(ep_parquets)))) as ex:
            for fut in as_completed(
                [ex.submit(_download_bytes, f"{base_url}/{rel}", stage_meta_root / rel, hdrs) for rel in ep_parquets]
            ):
                fut.result()

        total_meta_rows = 0
        annotated_meta_rows = 0
        for ep_pq_rel in ep_parquets:
            local_pq = stage_meta_root / ep_pq_rel
            tbl = pq.read_table(local_pq)
            e_idxs = [int(x) for x in tbl["episode_index"].to_pylist()]
            total_meta_rows += len(e_idxs)

            drop_cols = {
                f"videos/{vkey}/{suf}"
                for vkey in vkeys_sorted
                for suf in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            }
            tbl = tbl.select([c for c in tbl.column_names if c not in drop_cols])

            any_present = [False] * len(e_idxs)
            for vkey in vkeys_sorted:
                vmap = ep_map[vkey]
                c_col, f_col, ft_col, tt_col = [], [], [], []
                for row_i, ei in enumerate(e_idxs):
                    tup = vmap.get(ei)
                    if tup is None:
                        c_col.append(None); f_col.append(None); ft_col.append(None); tt_col.append(None)
                    else:
                        c_col.append(int(tup[0])); f_col.append(int(tup[1]))
                        ft_col.append(float(tup[2])); tt_col.append(float(tup[3]))
                        any_present[row_i] = True
                tbl = tbl.append_column(f"videos/{vkey}/chunk_index", pa.array(c_col, type=pa.int64()))
                tbl = tbl.append_column(f"videos/{vkey}/file_index", pa.array(f_col, type=pa.int64()))
                tbl = tbl.append_column(f"videos/{vkey}/from_timestamp", pa.array(ft_col, type=pa.float64()))
                tbl = tbl.append_column(f"videos/{vkey}/to_timestamp", pa.array(tt_col, type=pa.float64()))
            annotated_meta_rows += sum(any_present)
            pq.write_table(tbl, local_pq, compression="snappy")

        pack_s = time.perf_counter() - t0
        pack_marker.write_text(
            json.dumps(
                {
                    "repo": repo, "ds_prefix": ds_prefix, "raw_counts": raw_counts,
                    "depth_keys": vkeys_sorted, "vkey_file_counts": vkey_file_counts,
                    "chunk_mp4_files": total_concat_files, "total_concat_bytes": total_concat_bytes,
                    "total_gb": round(total_concat_bytes / (1024**3), 2), "total_frames": total_frames_all,
                    "annotated_episodes": annotated_meta_rows, "total_episodes": total_meta_rows,
                    "bad_raw_files_skipped": bad_files, "pack_s": round(pack_s, 1),
                },
                indent=2,
            ) + "\n"
        )

    if dry_run:
        return {
            "repo": repo, "ds_prefix": ds_prefix, "status": "dry_run",
            "depth_keys": vkeys_sorted, "chunk_mp4_files": total_concat_files,
            "total_gb": round(total_concat_bytes / (1024**3), 2),
            "annotated_episodes": annotated_meta_rows, "total_episodes": total_meta_rows,
            "pack_s": round(pack_s, 1),
        }

    t_up = time.perf_counter()
    local_mp4s = sorted(stage_vid_root.rglob("*.mp4"))
    if len(local_mp4s) != total_concat_files:
        raise RuntimeError(f"Local stage MP4 count mismatch: {len(local_mp4s)} != {total_concat_files}")

    remote_sizes: dict[str, int] = {}
    for vkey in vkeys_sorted:
        remote_sizes.update(list_remote_mp4_sizes(api, repo, join_rel(ds_prefix, f"videos/{vkey}")))

    add_ops = [
        CommitOperationAdd(
            path_in_repo=mp4_p.relative_to(stage_vid_root).as_posix(),
            path_or_fileobj=str(mp4_p),
        )
        for mp4_p in local_mp4s
        if remote_sizes.get(mp4_p.relative_to(stage_vid_root).as_posix()) != mp4_p.stat().st_size
    ]
    upload_video_operations(
        api,
        repo=repo,
        add_ops=add_ops,
        commit_message=f"Upload {fps:g} fps lossless FFV1 v3 metric depth videos ({len(vkeys_sorted)} cams)",
    )

    expected_sizes = {mp4_p.relative_to(stage_vid_root).as_posix(): mp4_p.stat().st_size for mp4_p in local_mp4s}
    for vkey, exp_n in vkey_file_counts.items():
        remote_vdir = join_rel(ds_prefix, f"videos/{vkey}")
        rem = list_remote_mp4_sizes(api, repo, remote_vdir)
        exp_for_vkey = {k: v for k, v in expected_sizes.items() if k.startswith(remote_vdir + "/")}
        missing = [k for k, sz in exp_for_vkey.items() if rem.get(k) != sz]
        if missing:
            raise RuntimeError(f"HF verify failed for {repo}/{remote_vdir}: {len(missing)}/{exp_n} missing/mismatched")

    meta_ops = [
        CommitOperationAdd(path_in_repo=p.relative_to(stage_meta_root).as_posix(), path_or_fileobj=str(p))
        for p in sorted(p for p in meta_out_dir.rglob("*") if p.is_file())
    ]
    commit_info = api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=meta_ops,
        commit_message=f"Add {fps:g} fps lossless FFV1 v3 metric depth metadata ({annotated_meta_rows:,} eps, {len(vkeys_sorted)} cams)",
        num_threads=8,
    )
    up_s = time.perf_counter() - t_up

    if cleanup_stage:
        shutil.rmtree(stage_root, ignore_errors=True)

    return {
        "repo": repo, "ds_prefix": ds_prefix, "status": "uploaded",
        "commit_url": str(getattr(commit_info, "commit_url", "")),
        "depth_keys": vkeys_sorted, "chunk_mp4_files": total_concat_files,
        "total_gb": round(total_concat_bytes / (1024**3), 2),
        "annotated_episodes": annotated_meta_rows, "total_episodes": total_meta_rows,
        "total_frames": total_frames_all, "bad_raw_files_skipped": bad_files,
        "pack_s": round(pack_s, 1), "upload_s": round(up_s, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack per-episode FFV1 v3 depth MP4s into LeRobot v3 chunks and upload atomically to HF Hub.")
    ap.add_argument("--outputs-dir", type=Path, required=True, help="Directory containing ep_*/*_depth.mp4 per-episode files.")
    ap.add_argument("--stage-dir", type=Path, required=True, help="Temporary staging directory for concatenated chunk MP4s.")
    ap.add_argument("--repo", type=str, required=True, help="Target HF dataset repo ID (e.g. org/dataset).")
    ap.add_argument("--ds-prefix", type=str, default="", help="Optional dataset subpath inside repo (e.g. datasets/my-ds).")
    ap.add_argument("--fps", type=float, default=DEPTH_FPS)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-repack", action="store_true")
    ap.add_argument("--overwrite-existing-depth", action="store_true")
    ap.add_argument("--keep-stage", action="store_true")
    args = ap.parse_args()

    res = pack_and_upload_dataset(
        outputs_dir=args.outputs_dir,
        stage_root=args.stage_dir,
        repo=args.repo,
        ds_prefix=args.ds_prefix,
        fps=args.fps,
        workers=args.workers,
        dry_run=args.dry_run,
        force_repack=args.force_repack,
        overwrite_existing_depth=args.overwrite_existing_depth,
        cleanup_stage=not args.keep_stage,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
