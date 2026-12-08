"""Production Steerable Multi-Abstraction Annotation Runner:
Gemini 3.8 Flash (Live API · 0.5fps Compact + Explicit Context Cache + VQA) +
Zero-Cost Deterministic r4r Kinematics (Motions, 2D/3D Traces, Contact-Anchored 2D Points).

Produces ALL 7 LeRobot v3 Steerable Supervision Layers per Episode:
  1. `episode_task`        : Concise imperative task summary
  2. `subtasks`            : Contiguous kinematic-snapped [start, end] spans + arm attribution
  3. `plans`               : Remaining step plan at every subtask transition ($0 deterministic)
  4. `memory`              : First-person compressed MEM episodic history ($0 deterministic)
  5. `atomic_motions`      : REP-103 directional atomic motions from FK kinematics ($0 CPU)
  6. `vqa_items`           : 2 verified LeRobot StagingValidator VQA items (spatial/attribute/count)
  7. `grounded_points` & `traces`: Pixel-accurate FK contact-anchored 2D VLM points + 2D/3D EE traces ($0 CPU)

Designed for `hopper-cpu` (video decode + r4r FK kinematics + Parquet export) + Direct Google Gemini API
(Flex/Batch 50% off + Explicit Context Caching 90% off). Set `GEMINI_API_KEY` in environment.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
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

# Direct Google Gemini API Flex/Batch Promo rates (<= Dec 31, 2026; 2x Post-Jan 1, 2027 Flex)
FLEX_IN_M = 0.375      # $/1M uncached input tokens
FLEX_OUT_M = 1.875     # $/1M output tokens
FLEX_CACHE_M = 0.0375  # $/1M cached input tokens (90% off)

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
    dyn_prompt = build_ultra_lean_dynamic_prompt(ep, kin)
    vb64 = base64.b64encode(mp4_path.read_bytes()).decode("ascii")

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
            "temperature": 0.0,
            "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingLevel": "low"},
        },
    }
    if cache_name:
        body["cachedContent"] = cache_name
    else:
        body["systemInstruction"] = {"parts": [{"text": sys_text}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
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

            cost_flex = (uncached_tok * FLEX_IN_M + cached_tok * FLEX_CACHE_M + billed_out * FLEX_OUT_M) / 1e6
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
                    "cost_usd_flex_promo": round(cost_flex, 6),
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
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: Set GEMINI_API_KEY in your environment before running.")

    episodes = json.loads(args.manifest.read_text())["episodes"]
    sys_text = STATIC_SYSTEM_PREFIX + COMPACT_SCHEMA_ADDENDUM
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_name = try_create_cache(api_key, args.model, sys_text)
    print(f"Explicit Context Cache: {'ENABLED' if cache_name else 'fallback inline'} | episodes={len(episodes)}", flush=True)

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
            return uid, True, f"in={u['input_tokens']}(ca={u['cached_tokens']}) out={u['output_tokens']} ${u['cost_usd_flex_promo']:.5f}"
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
