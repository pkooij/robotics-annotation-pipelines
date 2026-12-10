"""Standalone post-processing, compact VQA expansion, explicit Gemini context cache,
and deterministic steerable layer attachment (atomic motions, plans, MEM memory, traces).
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

VALID_TYPES = {"spatial", "attribute", "count"}
VALID_SPATIAL_RELS = {
    "inside", "left_of", "right_of", "on_top_of", "next_to",
    "above", "in_front_of", "behind", "held_by", "under", "beside",
}
VALID_ATTRIBUTES = {"open_closed", "state", "folded", "orientation", "fill_level", "color"}

ARM_EXPAND = {
    "l": "left_arm", "left": "left_arm", "left_arm": "left_arm",
    "r": "right_arm", "right": "right_arm", "right_arm": "right_arm",
    "b": "both_arms", "both": "both_arms", "both_arms": "both_arms",
    "a": "arm", "arm": "arm",
}
OUTCOME_EXPAND = {"s": "success", "p": "partial", "f": "failure", "success": "success", "partial": "partial", "failure": "failure"}

STATIC_SYSTEM_PREFIX = """You are an expert physical-AI robotics data engine annotating a robot manipulation episode into steerable, process-level supervision (Steerable Policies, FineVLA, MEM, pi0.7 conventions).

VISUAL INPUTS:
- Main-camera contact sheets (4 frames/row, chronological left-to-right, top-to-bottom) with exact timestamps ("012.50s") burned top-left.
- Calibrated r4r FK kinematic overlay drawn on each main frame:
  * CYAN marker & 0.5s trail = left arm (or single arm). MAGENTA marker & trail = right arm.
  * FILLED circle = gripper CLOSED. HOLLOW circle = gripper OPEN.
- Optional wrist-camera contact strip when available.

STRICT ANNOTATION RULES:
1. `t` (episode_task): ONE concise imperative goal sentence grounded strictly in what visibly happens (6-15 words). Do NOT guess unseen goals.
2. `s` (subtasks): Contiguous, non-overlapping phases covering 0.0 through exact episode duration (typically 4-9 phases; more only for 60s+ multi-object episodes). Each entry is a compact 5-element array `[start_s, end_s, arm, target_object, text]`:
   - `arm`: MUST be strictly from the episode's active arms (`"arm"` for single-arm robots; `"left"`, `"right"`, or `"both"` for bimanual). NEVER use `"left"`/`"right"` on single-arm robots, and NEVER credit an idle arm.
   - ALIGN boundaries tightly (±0.8s) to measured `grasp_close`, `grasp_release`, and `kinematic_pause` changepoints whenever visually confirmed.
   - Cross-check the 1Hz `speed(m/s)/grip(O=open,M=mid,C=closed)` timeline: NEVER claim an arm grasps/lifts/rotates an object BEFORE measured `grasp_close` or during an empty-hand closure.
   - Follow FineVLA specificity: verb-first (`reach for and grasp ...`, `lift and place ...`, `fold ...`, `retract ...`), exact colored object, left/right side disambiguation if duplicates exist, destination, explicit `"and release it"` when ending at `grasp_release`, and active arm at the end (`... with the arm` / `... with the left/right arm` / `... with both arms`).
   - Follow pi0.7 failure awareness: if the robot misses, drops, retries, or leaves an action incomplete (e.g. water still flowing, arm staying near object without retracting), describe what ACTUALLY happens honestly — never invent a fake retraction or fake completion.
   - Do NOT split continuous actions (wiping, pouring, folding, pushing) purely by duration.
3. `o` (outcome): `"success"`, `"partial"`, or `"failure"`.
4. `q` (quality_score): Integer 1-5 (5=clean smooth execution, 3=minor hesitation/retry, 1=failed).

COMPACT STYLE EXAMPLES (phrasing & granularity only — never copy objects not present in THIS episode):
Ex1: {"t":"Open the beige storage box and put both white sneakers inside it.","o":"success","q":5,"s":[[0.0,4.1,"arm","beige storage box lid","reach for and grasp the lid of the beige storage box with the arm"],[4.1,5.8,"arm","beige storage box lid","flip open the lid of the beige storage box to the left and release it with the arm"],[5.8,8.3,"arm","left white sneaker","move to and grasp the left white sneaker by its heel collar with the arm"],[8.3,13.3,"arm","left white sneaker","lift and place the left white sneaker inside the open beige storage box and release it with the arm"],[13.3,15.0,"arm","right white sneaker","move to and grasp the right white sneaker by its heel collar with the arm"],[15.0,17.6,"arm","right white sneaker","lift and place the right white sneaker inside the open beige storage box beside the first sneaker and release it with the arm"],[17.6,18.5,"arm","none","retract the arm to the resting position above the table"]]}
Ex2: {"t":"Stack the green cup inside the pink cup and place both into the blue cup.","o":"success","q":5,"s":[[0.0,4.3,"left","pink cup","reach for and grasp the pink cup on the left side of the table with the left arm"],[4.3,10.9,"right","green cup","lift the pink cup toward the center with the left arm while reaching for and grasping the green cup with the right arm"],[10.9,16.1,"both","green cup","insert the green cup into the pink cup and release it with the right arm while the left arm holds the pink cup"],[16.1,22.7,"left","nested cups","lower the nested green and pink cups into the blue cup and release them with the left arm while the right arm retracts"],[22.7,27.1,"left","none","retract the left arm back to its resting position above the workspace"]]}"""

COMPACT_SCHEMA_ADDENDUM = """

5. ULTRA-COMPACT OUTPUT FORMAT (strict raw JSON only, no markdown fences, minimal tokens):
   - "t": concise 6-14 word imperative episode_task (ground every object in the video)
   - "o": single char outcome: "s"=success, "p"=partial, "f"=failure
   - "q": integer 1-5 quality score
   - "s": contiguous subtask partition [0.0..duration_s], each item a 4-tuple:
          [start_s, end_s, arm_code, "verb-first rich subtask description with object color/material and arm"]
          where arm_code is "L"=left_arm, "R"=right_arm, "B"=both_arms, "a"=arm (single-arm robot).
          Snap boundaries to the provided CUTS timestamps whenever visually aligned.
   - "v": EXACTLY 2 visually grounded LeRobot VQA tuples from 2 DISTINCT types {"sp","at","ct"}, verified at timestamp t:
          * Spatial:   [t, "sp", relation, reference_object, target_object]
            (relation in: inside|left_of|right_of|on_top_of|next_to|above|in_front_of|behind|held_by)
          * Attribute: [t, "at", attribute, object, value]
            (attribute in: open_closed|state|folded|orientation|fill_level|color)
          * Count:     [t, "ct", integer_count, plural_objects]

Example exact JSON shape:
{"t":"pick up both white sneakers and place them inside the beige storage box","o":"s","q":5,"s":[[0.0,5.8,"a","pick up the first white sneaker from the table and place it inside the beige storage box"],[5.8,13.3,"a","pick up the second white sneaker and place it inside the beige storage box"],[13.3,18.5,"a","close the lid of the beige storage box"]],"v":[[13.3,"sp","inside","beige storage box","white sneakers"],[18.0,"at","open_closed","beige storage box","closed"]]}"""

# Native Gemini v1beta responseJsonSchema for constrained JSON decoding (works alongside cachedContent).
COMPACT_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "t": {"type": "string"},
        "o": {"type": "string", "enum": ["s", "p", "f"]},
        "q": {"type": "integer", "minimum": 1, "maximum": 5},
        "s": {
            "type": "array",
            "items": {
                "type": "array",
                "prefixItems": [
                    {"type": "number"},
                    {"type": "number"},
                    {"type": "string"},
                    {"type": "string"},
                ],
                "minItems": 4,
                "maxItems": 5,
            },
        },
        "v": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"anyOf": [{"type": "number"}, {"type": "string"}, {"type": "integer"}]},
                "minItems": 4,
                "maxItems": 5,
            },
        },
    },
    "required": ["t", "o", "q", "s", "v"],
}


def _try_parse_json_dict(s: str) -> dict[str, Any] | None:
    """Parse JSON dict with safe fallback for occasional omitted trailing array bracket(s) before '}'."""
    for candidate in (s, s[:-1] + "]}" if s.endswith("}") else "", s[:-1] + "]]}" if s.endswith("}") else "", s + "]}"):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from model output (stripping markdown fences + trailing-bracket repair)."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    parsed = _try_parse_json_dict(s)
    if parsed is not None:
        return parsed
    # Find outermost balanced JSON object
    start = s.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in output: {s[:200]}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    parsed = _try_parse_json_dict(s[start : i + 1])
                    if parsed is not None:
                        return parsed
                    return json.loads(s[start : i + 1])
    raise ValueError(f"Unterminated JSON object in output: {s[:200]}")


def _validate_vqa_items(raw_items: Any, dur: float, main_cam: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_items, list):
        return out
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        tp = str(it.get("lerobot_type") or it.get("type") or "").strip().lower()
        if tp not in VALID_TYPES:
            lj = it.get("lerobot_json") or {}
            if isinstance(lj, dict):
                if "relation" in lj:
                    tp = "spatial"
                elif "count" in lj:
                    tp = "count"
                elif "attribute" in lj:
                    tp = "attribute"
        if tp not in VALID_TYPES:
            tp = "attribute"
        q = str(it.get("question") or it.get("q") or "").strip()
        a = str(it.get("answer") or it.get("a") or "").strip()
        if not q or not a:
            continue
        try:
            t_val = round(min(max(0.0, float(it.get("t", 0.0))), dur), 2)
        except (TypeError, ValueError):
            t_val = 0.0
        lj = it.get("lerobot_json")
        if not isinstance(lj, dict) or not lj:
            if tp == "count":
                lj = {"count": 1, "objects": a}
            elif tp == "spatial":
                lj = {"relation": "next_to", "reference_object": "workspace", "target_object": a}
            else:
                lj = {"attribute": "state", "object": "target object", "value": a}
        # Strict LeRobot StagingValidator shape check
        if tp == "count":
            try:
                lj["count"] = int(lj.get("count", 1))
            except Exception:
                lj["count"] = 1
            lj["objects"] = str(lj.get("objects") or a)
        elif tp == "spatial":
            lj["relation"] = str(lj.get("relation") or "next_to")
            lj["reference_object"] = str(lj.get("reference_object") or "workspace")
            lj["target_object"] = str(lj.get("target_object") or "object")
        elif tp == "attribute":
            lj["attribute"] = str(lj.get("attribute") or "state")
            lj["value"] = str(lj.get("value") or a)
            if "object" in lj:
                lj["object"] = str(lj["object"])
        out.append({
            "t": t_val,
            "camera": main_cam,
            "lerobot_type": tp,
            "question": q,
            "answer": a,
            "lerobot_json": lj,
        })
        if len(out) >= 2:
            break
    return out


def build_ultra_lean_dynamic_prompt(ep: dict[str, Any], kin: dict[str, Any]) -> str:
    """~60-130 tokens instead of 920 tokens: keeps robot, active arms, duration, and kinematic cuts."""
    uid = ep["ep_uid"]
    dur = float(ep["duration_s"])
    robot = ep.get("robot_type", "unknown")
    arms = ",".join(kin.get("arms") or ["arm"])
    cuts = kin.get("candidate_cuts") or []
    kind_short = {
        "pause": "p",
        "arm_close": "ac",
        "arm_release": "ar",
        "left_arm_close": "Lc",
        "left_arm_release": "Lr",
        "right_arm_close": "Rc",
        "right_arm_release": "Rr",
        "speed_valley": "v",
    }
    cut_tokens = []
    for c in cuts[:24]:
        t = round(float(c.get("t", 0.0)), 1)
        k = kind_short.get(str(c.get("kind") or ""), str(c.get("kind") or "c")[:3])
        cut_tokens.append(f"{t}:{k}")
    cuts_str = " ".join(cut_tokens) if cut_tokens else "none"
    return f"EP:{uid}|robot:{robot}|arms:{arms}|dur:{dur:.1f}s\nCUTS(s:p=pause,c=close,r=rel): {cuts_str}"


def expand_compact_vqa(raw_v: Any, dur: float, camera: str) -> list[dict[str, Any]]:
    """Deterministically expand compact VQA tuples into 100% LeRobot StagingValidator VQA objects ($0)."""
    if not isinstance(raw_v, list):
        return []
    expanded: list[dict[str, Any]] = []
    for item in raw_v:
        if isinstance(item, dict):
            expanded.append(item)
            continue
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            continue
        try:
            t = round(max(0.0, min(dur, float(item[0]))), 2)
        except Exception:
            t = round(dur * 0.5, 2)
        kind = str(item[1]).strip().lower()
        if kind in ("sp", "spatial") and len(item) >= 5:
            rel = str(item[2]).strip().replace(" ", "_")
            ref_obj = str(item[3]).strip()
            tgt_obj = str(item[4]).strip()
            rel_phrase = rel.replace("_", " ")
            expanded.append({
                "t": t,
                "camera": camera,
                "lerobot_type": "spatial",
                "question": f"Where is the {tgt_obj} relative to the {ref_obj} at {t:.1f}s?",
                "answer": f"{rel_phrase.capitalize()} the {ref_obj}.",
                "lerobot_json": {
                    "relation": rel,
                    "reference_object": ref_obj,
                    "target_object": tgt_obj,
                },
            })
        elif kind in ("at", "attribute") and len(item) >= 5:
            attr = str(item[2]).strip().replace(" ", "_")
            obj = str(item[3]).strip()
            val = str(item[4]).strip()
            attr_q = "state" if attr == "open_closed" else attr.replace("_", " ")
            expanded.append({
                "t": t,
                "camera": camera,
                "lerobot_type": "attribute",
                "question": f"What is the {attr_q} of the {obj} at {t:.1f}s?",
                "answer": f"{val.capitalize()}.",
                "lerobot_json": {
                    "attribute": attr,
                    "object": obj,
                    "value": val,
                },
            })
        elif kind in ("ct", "count") and len(item) >= 4:
            try:
                cnt = max(0, int(round(float(item[2]))))
            except Exception:
                cnt = 1
            objs = str(item[3]).strip()
            expanded.append({
                "t": t,
                "camera": camera,
                "lerobot_type": "count",
                "question": f"How many {objs} are visible in the workspace at {t:.1f}s?",
                "answer": f"{cnt} {objs}.",
                "lerobot_json": {
                    "count": cnt,
                    "objects": objs,
                },
            })
    return _validate_vqa_items(expanded, dur, camera)


def try_create_cache(api_key: str, model: str, sys_text: str) -> str | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/cachedContents?key={api_key}"
    body = {
        "model": f"models/{model}",
        "systemInstruction": {"parts": [{"text": sys_text}]},
        "ttl": "1800s",
    }
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
        cname = resp.get("name")
        um = resp.get("usageMetadata", {})
        print(f"  [CACHE OK] {model}: {cname} (tokens={um.get('totalTokenCount')})", flush=True)
        return cname
    except urllib.error.HTTPError as e:
        print(f"  [CACHE SKIP] {model}: HTTP {e.code} {e.read().decode()[:140]}", flush=True)
        return None
    except Exception as e:
        print(f"  [CACHE SKIP] {model}: {e}", flush=True)
        return None


def _clean_and_partition_subtasks(
    raw_subtasks: list[dict[str, Any]],
    duration_s: float,
    candidate_cuts: list[dict[str, Any]] | None = None,
    snap_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Normalize subtask timestamps to valid, ordered, non-overlapping spans inside [0, duration_s]."""
    cleaned: list[dict[str, Any]] = []
    for item in raw_subtasks or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("caption") or item.get("subtask") or "").strip()
        if not text:
            continue
        try:
            st = float(item.get("start", item.get("start_s", 0.0)))
            en = float(item.get("end", item.get("end_s", item.get("stop_s", duration_s))))
        except (TypeError, ValueError):
            continue
        st = max(0.0, min(duration_s, st))
        en = max(0.0, min(duration_s, en))
        if en <= st + 0.15:
            continue
        cleaned.append(
            {
                "start": round(st, 3),
                "end": round(en, 3),
                "text": text,
                "arm": item.get("arm"),
                "status": item.get("status", "complete"),
                "target_object": item.get("target_object"),
                "destination": item.get("destination"),
            }
        )
    if not cleaned:
        return [{"start": 0.0, "end": round(duration_s, 3), "text": "perform the manipulation task", "arm": None, "status": "complete"}]

    cleaned.sort(key=lambda x: (x["start"], x["end"]))

    # Optional kinematic boundary snapping (Optimized Harness)
    cut_times = sorted(float(c["t"]) for c in (candidate_cuts or []))
    if snap_s > 0 and cut_times:
        for i in range(1, len(cleaned)):
            boundary = cleaned[i]["start"]
            nearest = min(cut_times, key=lambda ct: abs(ct - boundary))
            if abs(nearest - boundary) <= snap_s:
                # Ensure snapping does not collapse adjacent spans
                prev_st = cleaned[i - 1]["start"]
                next_en = cleaned[i]["end"]
                if nearest > prev_st + 0.4 and nearest < next_en - 0.4:
                    cleaned[i]["start"] = round(nearest, 3)
                    cleaned[i - 1]["end"] = round(nearest, 3)
                    cleaned[i]["snapped"] = True

    # Ensure contiguous partition from 0.0 to duration_s
    cleaned[0]["start"] = 0.0
    for i in range(1, len(cleaned)):
        if cleaned[i]["start"] < cleaned[i - 1]["start"] + 0.25:
            cleaned[i]["start"] = round(min(duration_s, cleaned[i - 1]["start"] + 0.5), 3)
        cleaned[i - 1]["end"] = cleaned[i]["start"]
    cleaned[-1]["end"] = round(duration_s, 3)
    # Drop any degenerate zero-length spans
    cleaned = [s for s in cleaned if s["end"] > s["start"] + 0.1]
    if cleaned:
        cleaned[0]["start"] = 0.0
        cleaned[-1]["end"] = round(duration_s, 3)
    return cleaned


def _deterministic_mem_from_subtasks(subtasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize clean first-person MEM updates deterministically from final subtasks (0 extra VLM output tokens!)."""
    rows: list[dict[str, Any]] = []
    done_clauses: list[str] = []
    for i in range(1, len(subtasks)):
        prev = subtasks[i - 1]["text"].strip().rstrip(".")
        if prev:
            clause = prev[0].lower() + prev[1:]
            done_clauses.append(clause)
        summary = "; ".join(done_clauses[-2:])
        rows.append({"t": subtasks[i]["start"], "text": f"I completed: {summary}."})
    return rows


def _attach_steerable_layer(
    subtasks: list[dict[str, Any]],
    kin: dict[str, Any],
    vlm_points: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Combine semantic subtasks with deterministic r4r FK atomic motions, 2D contact points, and 2D traces."""
    def active_subtask_at(t_s: float) -> dict[str, Any] | None:
        for st in subtasks:
            if st["start"] - 0.15 <= t_s <= st["end"] + 0.15:
                return st
        return subtasks[-1] if subtasks else None

    # 1. Grounded points: exact r4r 2D grasp/release contact points enriched with active subtask target semantics
    grounded_points: list[dict[str, Any]] = []
    for cp in kin.get("contact_points", []):
        if not cp.get("visible") or not cp.get("point_1000"):
            continue
        st = active_subtask_at(cp["t"])
        obj = (st or {}).get("target_object") or ""
        verb = "grasp" if cp["event"] == "grasp_close" else ("release" if cp["event"] == "grasp_release" else "interact")
        if obj:
            label = f"{verb} {obj} at {cp['point_1000']}"
        else:
            label = f"{verb} with {cp['arm']} at {cp['point_1000']}"
        grounded_points.append(
            {
                "t": cp["t"],
                "arm": cp["arm"],
                "event": cp["event"],
                "source": "r4r_fk_projection",
                "camera": cp["camera"],
                "point_1000": cp["point_1000"],
                "label": label,
                "subtask_text": (st or {}).get("text", ""),
            }
        )

    # Also include any VLM-grounded semantic points (Optimized Harness / Gemini)
    for vp in vlm_points or []:
        if not isinstance(vp, dict):
            continue
        pt = vp.get("point_1000") or vp.get("point")
        if isinstance(pt, list) and len(pt) == 2:
            try:
                x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
                if 0 <= x <= 1000 and 0 <= y <= 1000:
                    grounded_points.append(
                        {
                            "t": round(float(vp.get("t", 0.0)), 3),
                            "arm": vp.get("arm"),
                            "event": vp.get("event", "target_object"),
                            "source": "vlm_grounded",
                            "camera": kin["main_camera"],
                            "point_1000": [x, y],
                            "label": str(vp.get("label") or f"point at [{x}, {y}]"),
                            "subtask_text": str(vp.get("subtask_text") or ""),
                        }
                    )
            except (TypeError, ValueError):
                pass
    grounded_points.sort(key=lambda x: x["t"])

    # 2. Traces: deterministic r4r 2D projected trajectories tagged with active subtask
    traces: list[dict[str, Any]] = []
    for tr in kin.get("traces", []):
        st = active_subtask_at(tr["t"])
        traces.append({**tr, "subtask_text": (st or {}).get("text", "")})

    # 3. Atomic motions: deterministic r4r REP-103 Cartesian + gripper primitives tagged with active subtask
    atomic_motions: list[dict[str, Any]] = []
    for m in kin.get("atomic_motions", []):
        st = active_subtask_at(0.5 * (m["start"] + m["end"]))
        atomic_motions.append({**m, "subtask_text": (st or {}).get("text", "")})

    # 4. Deterministic remaining-step plan rows (exact LeRobot plan style, zero extra VLM tokens!)
    plans: list[dict[str, Any]] = []
    for i, st in enumerate(subtasks):
        rem = [f"{j + 1}. {s['text']}" for j, s in enumerate(subtasks[i:])]
        plans.append({"t": st["start"], "text": "\n".join(rem)})

    return {
        "atomic_motions": atomic_motions,
        "grounded_points": grounded_points,
        "traces": traces,
        "plans": plans,
    }


def _normalize_arms_post(subtasks: list[dict[str, Any]], kin: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic safety net: if single-arm robot, enforce arm='arm' and clean stray 'left/right arm' phrasing."""
    arms = kin.get("arms") or ["arm"]
    if arms != ["arm"]:
        return subtasks
    out = []
    for s in subtasks:
        s2 = dict(s)
        s2["arm"] = "arm"
        txt = str(s2.get("text") or "")
        for bad, good in (
            ("with the right arm", "with the arm"),
            ("with the left arm", "with the arm"),
            ("the right arm", "the arm"),
            ("the left arm", "the arm"),
            ("right gripper", "gripper"),
            ("left gripper", "gripper"),
        ):
            txt = txt.replace(bad, good)
        s2["text"] = txt
        out.append(s2)
    return out


