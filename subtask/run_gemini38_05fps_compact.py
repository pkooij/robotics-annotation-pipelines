"""Production Steerable Multi-Abstraction Annotation Runner:
Gemini 3.8 Flash (0.5fps Compact + Explicit Context Cache + Native responseJsonSchema + VQA) +
Deterministic r4r Kinematics (Motions, 2D/3D Traces, Contact-Anchored 2D Points).

Produces ALL 7 LeRobot v3 Steerable Supervision Layers per Episode:
  1. `episode_task`        : Concise imperative task summary
  2. `subtasks`            : Contiguous kinematic-snapped [start, end] spans + arm attribution
  3. `plans`               : Remaining step plan at every subtask transition (deterministic)
  4. `memory`              : First-person compressed MEM episodic history (deterministic)
  5. `atomic_motions`      : REP-103 directional atomic motions from FK kinematics (CPU)
  6. `vqa_items`           : 2 verified LeRobot StagingValidator VQA items (spatial/attribute/count)
  7. `grounded_points` & `traces`: Pixel-accurate FK contact-anchored 2D VLM points + 2D/3D EE traces (CPU)

Supports both Live API (`:generateContent`) and Async Batch API (`--batch-mode`, with automatic
`<= 1.4 GB` JSONL chunking below Gemini's 2 GB Files API upload limit). Set `GEMINI_API_KEY` in env.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from subtask.contact_anchor_points import anchor_v6_vlm_points
from subtask.lerobot_export import build_lerobot_language_rows
from subtask.postprocess_steerable import (
    ARM_EXPAND,
    COMPACT_RESPONSE_JSON_SCHEMA,
    COMPACT_SCHEMA_ADDENDUM,
    OUTCOME_EXPAND,
    STATIC_SYSTEM_PREFIX,
    _attach_steerable_layer,
    _clean_and_partition_subtasks,
    _deterministic_mem_from_subtasks,
    _normalize_arms_post,
    build_ultra_lean_dynamic_prompt,
    expand_compact_vqa,
    extract_json_object,
    try_create_cache,
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com"

_LEAD_VERB_RE = re.compile(
    r"^(?:use\s+(?:the\s+)?(?:left|right|both)\s+(?:arm|hand|arms|hands|gripper|grippers)\s+to\s+)?"
    r"(?:pick\s+up|put\s+down|set\s+down|lay\s+down|reach\s+for|reach\s+toward|move\s+toward|pull\s+out|push\s+in|take\s+out|lift\s+up|"
    r"grasp|grab|pick|lift|hold|carry|move|place|put|drop|release|set|open|close|push|pull|slide|fold|unfold|flatten|smooth|wipe|pour|"
    r"insert|remove|turn|rotate|flip|press|tap|hang|scoop|stir|align|adjust|position|transfer|hand\s+over|reposition|stabilize|pinch|tuck|spread)\s+"
    r"(?:the\s+|a\s+|an\s+|up\s+|down\s+|out\s+|in\s+|onto\s+|into\s+|from\s+)*",
    re.IGNORECASE,
)
_SPLIT_PREP_RE = re.compile(
    r"\b(?:with\s+(?:the\s+)?(?:left|right|both)|using\s+(?:the\s+)?|from\s+|into\s+|onto\s+|to\s+the\s+|on\s+the\s+|in\s+the\s+|and\s+|toward\s+|towards\s+|over\s+|under\s+|inside\s+|against\s+|off\s+)\b",
    re.IGNORECASE,
)


def extract_target_object_free(subtask_text: str) -> str:
    """Zero-token deterministic noun-phrase extractor for FK contact point labels."""
    s = str(subtask_text or "").strip().rstrip(".")
    if not s:
        return ""
    s2 = _LEAD_VERB_RE.sub("", s, count=1).strip()
    s2 = _SPLIT_PREP_RE.split(s2, maxsplit=1)[0].strip(" ,;:-")
    words = s2.split()
    return " ".join(words[:5]) if words else ""


def build_gemini_request_body(
    ep: dict[str, Any],
    kin: dict[str, Any],
    mp4_bytes: bytes,
    sys_text: str,
    cache_name: str | None = None,
    fps: float = 0.5,
) -> dict[str, Any]:
    """Build a GenerateContentRequest body with native responseJsonSchema and optional explicit cache."""
    dyn_prompt = build_ultra_lean_dynamic_prompt(ep, kin)
    vb64 = base64.b64encode(mp4_bytes).decode("ascii")
    parts = [
        {
            "inline_data": {"mime_type": "video/mp4", "data": vb64},
            "videoMetadata": {"fps": fps},
            "media_resolution": {"level": "MEDIA_RESOLUTION_LOW"},
        },
        {"text": dyn_prompt},
    ]
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": COMPACT_RESPONSE_JSON_SCHEMA,
            "temperature": 0.0,
            "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingLevel": "low"},
        },
    }
    if cache_name:
        body["cachedContent"] = cache_name
    else:
        body["systemInstruction"] = {"parts": [{"text": sys_text}]}
    return body


def upload_jsonl_resumable(api_key: str, jsonl_path: Path, display_name: str) -> str:
    """Upload a JSONL batch file via the Gemini Resumable Files API (must stay below the 2 GB file cap)."""
    size = jsonl_path.stat().st_size
    init_req = urllib.request.Request(
        f"{GEMINI_API_BASE}/upload/v1beta/files?key={api_key}",
        data=json.dumps({"file": {"display_name": display_name}}).encode("utf-8"),
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=60) as r:
        upload_url = r.headers.get("X-Goog-Upload-URL") or r.headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Resumable upload init did not return X-Goog-Upload-URL")

    chunk_size = 64 * 1024 * 1024
    offset = 0
    with open(jsonl_path, "rb") as fh:
        while offset < size:
            chunk = fh.read(chunk_size)
            is_last = (offset + len(chunk)) >= size
            cmd = "upload, finalize" if is_last else "upload"
            req = urllib.request.Request(
                upload_url,
                data=chunk,
                headers={
                    "Content-Length": str(len(chunk)),
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": cmd,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
                if is_last:
                    resp = json.loads(body.decode("utf-8"))
                    return str(resp["file"]["name"])
            offset += len(chunk)
    raise RuntimeError(f"Empty JSONL file: {jsonl_path}")


def submit_batch_file_job(api_key: str, file_name: str, display_name: str, model: str) -> dict[str, Any]:
    """Submit an asynchronous Gemini Batch API job referencing an uploaded JSONL file."""
    payload = {"batch": {"display_name": display_name, "input_config": {"file_name": file_name}}}
    req = urllib.request.Request(
        f"{GEMINI_API_BASE}/v1beta/models/{model}:batchGenerateContent?key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def write_and_submit_batch_chunks(
    episodes: list[dict[str, Any]],
    episodes_dir: Path,
    kinematics_dir: Path,
    out_dir: Path,
    api_key: str,
    sys_text: str,
    cache_name: str | None,
    model: str = "gemini-3.8-flash",
    fps: float = 0.5,
    max_jsonl_mb: float = 1400.0,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Write Batch JSONL files auto-split at `<= max_jsonl_mb` (safely under the 2 GB Files API cap) and submit."""
    max_bytes = int(max_jsonl_mb * 1_000_000)
    jsonl_dir = out_dir / "batch_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)

    parts: list[tuple[Path, int]] = []
    part_idx, cur_bytes, cur_n = 0, 0, 0
    cur_path = jsonl_dir / f"batch_part_{part_idx:03d}.jsonl"
    fout = open(cur_path, "w", encoding="utf-8")

    try:
        for ep in episodes:
            uid = ep["ep_uid"]
            kin = json.loads((kinematics_dir / f"{uid}.json").read_text())
            mp4_bytes = (episodes_dir / uid / "main.mp4").read_bytes()
            req_body = build_gemini_request_body(ep, kin, mp4_bytes, sys_text, cache_name=cache_name, fps=fps)
            line = json.dumps({"key": uid, "request": req_body}, separators=(",", ":")) + "\n"
            lb = len(line.encode("utf-8"))
            if cur_n > 0 and (cur_bytes + lb) > max_bytes:
                fout.close()
                parts.append((cur_path, cur_n))
                part_idx += 1
                cur_path = jsonl_dir / f"batch_part_{part_idx:03d}.jsonl"
                fout = open(cur_path, "w", encoding="utf-8")
                cur_bytes, cur_n = 0, 0
            fout.write(line)
            cur_bytes += lb
            cur_n += 1
    finally:
        fout.close()
    if cur_n > 0:
        parts.append((cur_path, cur_n))

    submitted: list[dict[str, Any]] = []
    for p_path, p_n in parts:
        rec: dict[str, Any] = {
            "part": p_path.stem,
            "n_episodes": p_n,
            "jsonl_mb": round(p_path.stat().st_size / 1e6, 2),
            "cache_name": cache_name,
        }
        if not dry_run:
            fname = upload_jsonl_resumable(api_key, p_path, p_path.stem)
            bresp = submit_batch_file_job(api_key, fname, p_path.stem, model)
            rec["file_name"] = fname
            rec["batch_name"] = bresp.get("name")
            rec["batch"] = bresp
        submitted.append(rec)
        print(f"[BATCH] {rec['part']}: {p_n} eps ({rec['jsonl_mb']} MB) -> {rec.get('batch_name', 'dry-run')}", flush=True)

    (out_dir / "batch_submissions.json").write_text(json.dumps(submitted, indent=2))
    return submitted


def annotate_episode_gemini38(
    ep: dict[str, Any],
    kin: dict[str, Any],
    mp4_path: Path,
    api_key: str,
    sys_text: str,
    cache_name: str | None = None,
    model: str = "gemini-3.8-flash",
    fps: float = 0.5,
) -> dict[str, Any]:
    """Annotate one episode via Gemini 3.8 Flash 0.5fps Compact + deterministic FK steerable layers."""
    uid = ep["ep_uid"]
    body = build_gemini_request_body(ep, kin, mp4_path.read_bytes(), sys_text, cache_name=cache_name, fps=fps)

    url = f"{GEMINI_API_BASE}/v1beta/models/{model}:generateContent?key={api_key}"
    payload_bytes = json.dumps(body).encode("utf-8")
    last_err = None

    for attempt in range(7):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, data=payload_bytes, headers={"Content-Type": "application/json"})
            resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
            lat = round(time.monotonic() - t0, 3)

            txt_parts = [
                p.get("text", "")
                for p in (resp["candidates"][0]["content"].get("parts") or [])
                if not p.get("thought")
            ]
            parsed = extract_json_object("\n".join(txt_parts))
            raw_s = parsed.get("s") or parsed.get("subtasks") or []
            if not raw_s:
                raise RuntimeError("Empty subtasks in model response")

            um = resp.get("usageMetadata") or {}
            prompt_tok = int(um.get("promptTokenCount") or 0)
            cached_tok = int(um.get("cachedContentTokenCount") or 0)
            uncached_tok = max(0, prompt_tok - cached_tok)
            cand_tok = int(um.get("candidatesTokenCount") or 0)
            thought_tok = int(um.get("thoughtsTokenCount") or 0)
            billed_out = cand_tok + thought_tok
            dur = float(ep["duration_s"])

            norm_subs: list[dict[str, Any]] = []
            for item in raw_s:
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    arm = ARM_EXPAND.get(str(item[2]).strip().lower(), str(item[2]).strip())
                    if len(item) >= 5:
                        tgt, stxt = str(item[3]).strip(), str(item[4]).strip()
                    else:
                        stxt = str(item[3]).strip()
                        tgt = extract_target_object_free(stxt)
                    norm_subs.append({
                        "start": item[0], "end": item[1], "arm": arm,
                        "target_object": tgt, "destination": "", "status": "complete", "text": stxt,
                    })
                elif isinstance(item, dict):
                    if not item.get("target_object"):
                        item["target_object"] = extract_target_object_free(str(item.get("text") or ""))
                    norm_subs.append(item)

            subtasks = _clean_and_partition_subtasks(norm_subs, dur, candidate_cuts=kin.get("candidate_cuts"), snap_s=0.8)
            subtasks = _normalize_arms_post(subtasks, kin)
            memory_rows = _deterministic_mem_from_subtasks(subtasks)
            steerable = _attach_steerable_layer(subtasks, kin, vlm_points=[])
            cam = ep.get("main_camera") or "observation.images.top"
            vqa_items = expand_compact_vqa(parsed.get("v") or parsed.get("vqa") or [], dur, cam)
            outcome = OUTCOME_EXPAND.get(str(parsed.get("o") or "s").strip().lower(), "success")

            ann = {
                "pipeline_id": "gemini-38-flash-05fps-compact",
                "model": model,
                "ep_uid": uid,
                "episode_task": str(parsed.get("t") or "").strip() or "manipulate objects on the workspace",
                "task_rephrasings": [],
                "subtasks": subtasks,
                "memory": memory_rows,
                "vqa_items": vqa_items,
                "outcome": outcome,
                "quality_score": int(parsed.get("q") or 5),
                **steerable,
                "usage": {
                    "input_tokens": prompt_tok,
                    "uncached_input_tokens": uncached_tok,
                    "cached_tokens": cached_tok,
                    "output_tokens": billed_out,
                    "latency_s": lat,
                },
            }
            anchored = anchor_v6_vlm_points(ann, kin)
            anchored["lerobot_rows"] = build_lerobot_language_rows(anchored, ep)
            return anchored

        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:160]}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 2.0 * (1.6 ** attempt)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = str(e)[:160]
            time.sleep(min(12.0, 1.5 * (attempt + 1)))

    raise RuntimeError(last_err or "Annotation failed after retries")


def main() -> None:
    ap = argparse.ArgumentParser(description="Annotate robot episodes with Gemini 3.8 Flash 0.5fps Compact + FK Steerable Layers.")
    ap.add_argument("--manifest", type=Path, required=True, help="JSON manifest with `episodes` list.")
    ap.add_argument("--episodes-dir", type=Path, required=True, help="Directory containing `<ep_uid>/main.mp4`.")
    ap.add_argument("--kinematics-dir", type=Path, required=True, help="Directory containing `<ep_uid>.json` from r4r_kinematics.py.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/subtask_gemini38"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", type=str, default="gemini-3.8-flash")
    ap.add_argument("--fps", type=float, default=0.5)
    ap.add_argument("--batch-mode", action="store_true", help="Write <=1.4 GB auto-split Batch JSONLs and submit via Gemini Batch API.")
    ap.add_argument("--max-jsonl-mb", type=float, default=1400.0, help="Max JSONL chunk size in MB (kept safely under Gemini's 2 GB Files API cap).")
    ap.add_argument("--dry-run", action="store_true", help="With --batch-mode, write chunked JSONLs without uploading/submitting.")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and not (args.batch_mode and args.dry_run):
        raise SystemExit("ERROR: Set GEMINI_API_KEY in your environment before running.")

    episodes = json.loads(args.manifest.read_text())["episodes"]
    sys_text = STATIC_SYSTEM_PREFIX + COMPACT_SCHEMA_ADDENDUM
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_name = try_create_cache(api_key, args.model, sys_text) if api_key else None
    print(f"Explicit Context Cache: {'ENABLED' if cache_name else 'fallback inline'} | episodes={len(episodes)}", flush=True)

    if args.batch_mode:
        write_and_submit_batch_chunks(
            episodes=episodes,
            episodes_dir=args.episodes_dir,
            kinematics_dir=args.kinematics_dir,
            out_dir=args.out_dir,
            api_key=api_key or "",
            sys_text=sys_text,
            cache_name=cache_name,
            model=args.model,
            fps=args.fps,
            max_jsonl_mb=args.max_jsonl_mb,
            dry_run=args.dry_run,
        )
        return

    def _worker(ep: dict[str, Any]) -> tuple[str, bool, str]:
        uid = ep["ep_uid"]
        op = args.out_dir / f"{uid}.json"
        if op.exists():
            return uid, True, "cached"
        try:
            kin = json.loads((args.kinematics_dir / f"{uid}.json").read_text())
            mp4_p = args.episodes_dir / uid / "main.mp4"
            res = annotate_episode_gemini38(ep, kin, mp4_p, api_key, sys_text, cache_name, model=args.model, fps=args.fps)
            op.write_text(json.dumps(res, indent=2))
            u = res["usage"]
            return uid, True, f"in={u['input_tokens']}(ca={u['cached_tokens']}) out={u['output_tokens']} lat={u['latency_s']}s"
        except Exception as exc:
            return uid, False, str(exc)[:140]

    ok_n = err_n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (uid, ok, msg) in enumerate(pool.map(_worker, episodes), 1):
            ok_n += int(ok)
            err_n += int(not ok)
            if i % 20 == 0 or i == len(episodes) or not ok:
                print(f"[{i}/{len(episodes)} ok={ok_n} err={err_n}] {uid}: {msg}", flush=True)


if __name__ == "__main__":
    main()
