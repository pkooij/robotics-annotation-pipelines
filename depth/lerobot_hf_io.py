"""LeRobot v3 Hugging Face Hub metadata I/O helpers (pagination-safe & collision-free).

Fixes two subtle failure modes when reading large multi-chunk LeRobot v3 datasets:
1. HF `/api/datasets/.../tree/main/...` truncates at 1,000 entries unless paginated;
   `list_meta_episode_files()` uses `HfApi.list_repo_tree(..., recursive=True)` (with
   a `Link: rel="next"` HTTP fallback) so datasets with >1,000 `meta/episodes` parquets
   are enumerated completely.
2. Multi-chunk `meta/episodes` layouts (`chunk-000/file-000.parquet`, `chunk-001/file-000.parquet`)
   reuse filenames across chunks; `load_meta_episode_records()` preserves the full relative
   path under `cache_dir` so chunks never overwrite or mask each other, and binary-searches
   sorted parquet lists to resolve episode ranges in O(log N) requests.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests


def join_rel(*parts: str) -> str:
    """Join relative repository path segments cleanly without leading or double slashes."""
    return "/".join(p.strip("/") for p in parts if p and p.strip("/"))


def load_hf_token() -> str:
    """Resolve HF token from HF_TOKEN, HF_HOME/token, or ~/.cache/huggingface/token."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    for p in (
        Path(os.environ.get("HF_HOME", "")) / "token",
        Path.home() / ".cache" / "huggingface" / "token",
    ):
        if p.is_file():
            return p.read_text().strip()
    return ""


def download_file_cached(url: str, dest: Path, hdrs: dict[str, str], retries: int = 4) -> Path:
    """Download a remote file to `dest` with retries, skipping if already cached on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, headers=hdrs, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return dest


def list_meta_episode_files(repo: str, ds_prefix: str, hdrs: dict[str, str]) -> list[str]:
    """List ALL `meta/episodes/**/*.parquet` paths via HF Hub API (handles >1,000 files)."""
    meta_ep_dir = join_rel(ds_prefix, "meta/episodes")
    tok = None
    auth = hdrs.get("Authorization", "")
    if auth.startswith("Bearer "):
        tok = auth[len("Bearer "):].strip()
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        out = [
            e.path
            for e in api.list_repo_tree(repo, path_in_repo=meta_ep_dir, repo_type="dataset", recursive=True)
            if getattr(e, "path", "").endswith(".parquet")
        ]
        out.sort()
        return out
    except Exception:
        out: list[str] = []
        url: str | None = f"https://huggingface.co/api/datasets/{repo}/tree/main/{meta_ep_dir}?recursive=true"
        while url:
            r = requests.get(url, headers=hdrs, timeout=30)
            r.raise_for_status()
            for item in r.json():
                p = item.get("path", "")
                if p.endswith(".parquet"):
                    out.append(p)
            nxt = None
            link = r.headers.get("Link") or r.headers.get("link") or ""
            for part in link.split(","):
                if 'rel="next"' in part:
                    nxt = part.split(";")[0].strip().strip("<>")
                    break
            url = nxt
        out.sort()
        return out


def load_meta_episode_records(
    repo: str,
    ds_prefix: str,
    ep_start: int,
    ep_end: int,
    todo_eps: list[int] | set[int],
    cache_dir: Path,
    hdrs: dict[str, str],
) -> dict[int, dict[str, Any]]:
    """Fetch `meta/episodes` rows for `todo_eps` in `[ep_start, ep_end)` without chunk filename collisions."""
    meta_files = list_meta_episode_files(repo, ds_prefix, hdrs)
    if not meta_files:
        return {}

    todo_set = set(int(e) for e in todo_eps)
    ep_records: dict[int, dict[str, Any]] = {}

    def _load_pq(mf: str) -> pq.Table:
        murl = f"https://huggingface.co/datasets/{repo}/resolve/main/{mf}"
        dest = cache_dir / mf
        mp = download_file_cached(murl, dest, hdrs)
        return pq.read_table(mp)

    start_idx = 0
    if len(meta_files) > 20:
        lo, hi = 0, len(meta_files) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            col = _load_pq(meta_files[mid])["episode_index"].to_pylist()
            if col and max(col) < ep_start:
                lo = mid + 1
            else:
                hi = mid
        start_idx = max(0, lo - 2)

    for mf in meta_files[start_idx:]:
        mtbl = _load_pq(mf)
        ep_idx_col = mtbl["episode_index"].to_pylist()
        if not ep_idx_col:
            continue
        if max(ep_idx_col) < ep_start:
            continue
        if min(ep_idx_col) >= ep_end:
            if ep_records:
                break
            continue
        for r in mtbl.to_pylist():
            ei = int(r["episode_index"])
            if ei in todo_set:
                ep_records[ei] = r
        if len(ep_records) == len(todo_set):
            break

    # Fallback scan if episode indices were not monotonically ordered across parquet files
    if not ep_records and start_idx > 0:
        for mf in meta_files[:start_idx]:
            mtbl = _load_pq(mf)
            ep_idx_col = mtbl["episode_index"].to_pylist()
            if not ep_idx_col or max(ep_idx_col) < ep_start or min(ep_idx_col) >= ep_end:
                continue
            for r in mtbl.to_pylist():
                ei = int(r["episode_index"])
                if ei in todo_set:
                    ep_records[ei] = r
            if len(ep_records) == len(todo_set):
                break

    return ep_records


def discover_calibrated_pinhole_cameras(info: dict[str, Any]) -> list[dict[str, Any]]:
    """Return calibrated pinhole RGB video camera specs from a LeRobot v3 `meta/info.json`."""
    feats = info.get("features") or {}
    cams: list[dict[str, Any]] = []
    for k, f in feats.items():
        if not k.startswith("observation.images.") or k.endswith("_depth"):
            continue
        if f.get("dtype") != "video":
            continue
        cinfo = f.get("info") or {}
        if cinfo.get("is_depth_map") or cinfo.get("video.is_depth_map"):
            continue
        lens = str(cinfo.get("camera.lens") or "pinhole").lower()
        if "fisheye" in lens or "equidistant" in lens or "kannala" in lens:
            continue
        pose_k = cinfo.get("camera.pose_key")
        intr_k = cinfo.get("camera.intrinsics_key")
        if not pose_k or not intr_k or pose_k not in feats or intr_k not in feats:
            continue
        cams.append(
            {
                "video_key": k,
                "short": k[len("observation.images.") :],
                "pose_key": pose_k,
                "intrinsics_key": intr_k,
                "role": str(cinfo.get("camera.role") or ""),
                "main": bool(cinfo.get("camera.main", False)),
            }
        )
    # Put primary/head cameras first so asymmetric head->wrist trust anchors cleanly
    cams.sort(key=lambda c: (not c["main"], c["role"] == "wrist", c["video_key"]))
    return cams
