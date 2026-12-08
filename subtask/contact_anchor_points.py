"""Zero-token FK Contact-Anchored 2D VLM Grounded Points.

Replaces drifted free-form VLM [x, y] guesses with pixel-accurate calibrated
r4r 2D contact / EE anchors paired with the VLM semantic object & destination labels.
"""

from __future__ import annotations

import copy
import math
from typing import Any


def _dist(a: list[int] | list[float], b: list[int] | list[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _subtask_at(subtasks: list[dict[str, Any]], t_s: float) -> dict[str, Any] | None:
    if not subtasks:
        return None
    for s in subtasks:
        if float(s.get("start", 0.0)) - 0.15 <= t_s <= float(s.get("end", 0.0)) + 0.15:
            return s
    return min(subtasks, key=lambda s: abs(0.5 * (float(s.get("start", 0.0)) + float(s.get("end", 0.0))) - t_s))


def _ee_pos_at(kin: dict[str, Any], arm: str, t_s: float) -> list[int] | None:
    viz_fps = float(kin.get("viz_fps") or 5.0)
    tracks = kin.get("viz_tracks_1000") or {}
    cand_arms = [arm] if arm in tracks else list(tracks.keys())
    for a in cand_arms:
        track = tracks.get(a) or []
        if not track:
            continue
        idx = min(len(track) - 1, max(0, int(round(t_s * viz_fps))))
        for off in (0, -1, 1, -2, 2, -3, 3):
            j = idx + off
            if 0 <= j < len(track) and track[j] is not None:
                px, py = int(track[j][0]), int(track[j][1])
                if 15 <= px <= 985 and 15 <= py <= 985:
                    return [px, py]
    return None


def _clean_label(s: str) -> str:
    s = " ".join(str(s or "").strip().split())
    return s[:64]


def _pick_semantic_label(
    t_s: float,
    event: str,
    pt_1000: list[int],
    subtasks: list[dict[str, Any]],
    orig_vlm: list[dict[str, Any]],
) -> str:
    """Choose the clearest semantic object/destination label for a calibrated contact anchor."""
    sub = _subtask_at(subtasks, t_s)
    # 1. If an original VLM label is close in time (<=4s) and reasonably specific, keep its phrasing when matched
    near_vlm = [
        p for p in orig_vlm
        if abs(float(p.get("t", 0.0)) - t_s) <= 3.0 and _clean_label(p.get("label", ""))
    ]
    if near_vlm:
        best_v = min(near_vlm, key=lambda p: (_dist(p.get("point_1000") or [500, 500], pt_1000), abs(float(p.get("t", 0.0)) - t_s)))
        lbl_v = _clean_label(best_v.get("label", ""))
        if lbl_v and "point" not in lbl_v.lower() and _dist(best_v.get("point_1000") or [0, 0], pt_1000) <= 180:
            return lbl_v

    # 2. Otherwise pull directly from V6's own matching subtask target_object / destination
    if sub:
        obj = _clean_label(sub.get("target_object", ""))
        dst = _clean_label(sub.get("destination", ""))
        generic_dsts = {"", "table", "table surface", "workspace", "open position", "resting position", "none"}
        if event == "grasp_release" and dst and dst.lower() not in generic_dsts:
            return dst
        if obj and obj.lower() not in {"", "none", "object", "arm", "gripper"}:
            if event == "grasp_release" and dst and dst.lower() not in {"", "none"}:
                return f"{obj} ({dst})"[:64]
            return obj

    # 3. Fallback to temporally nearest original VLM label
    if orig_vlm:
        nearest = min(orig_vlm, key=lambda p: abs(float(p.get("t", 0.0)) - t_s))
        lbl = _clean_label(nearest.get("label", ""))
        if lbl:
            return lbl
    return "target object"


def anchor_v6_vlm_points(ann: dict[str, Any], kin: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of V6 annotation with contact-anchored `vlm_grounded` points (zero extra LLM calls)."""
    out = copy.deepcopy(ann)
    subtasks = out.get("subtasks") or []
    gpts = out.get("grounded_points") or []
    orig_vlm = [p for p in gpts if p.get("source") == "vlm_grounded"]
    non_vlm = [p for p in gpts if p.get("source") != "vlm_grounded"]
    main_cam = kin.get("main_camera") or (gpts[0].get("camera") if gpts else "observation.images.top")
    dur = float(kin.get("duration_s") or (subtasks[-1]["end"] if subtasks else 20.0))

    # 1. Gather valid calibrated r4r contact points (skip initial t<0.45s gripper-reset artifacts unless no other contacts exist)
    raw_contacts = [
        p for p in (kin.get("contact_points") or [])
        if p.get("visible") and p.get("point_1000")
        and 15 <= int(p["point_1000"][0]) <= 985
        and 15 <= int(p["point_1000"][1]) <= 985
    ]
    clean_contacts = [
        p for p in raw_contacts
        if not (float(p["t"]) < 0.45 and str(p.get("event")) == "grasp_release")
    ]
    if not clean_contacts:
        clean_contacts = raw_contacts

    # 2. Deduplicate near-identical contacts (within 0.6s AND 35px)
    deduped: list[dict[str, Any]] = []
    for p in sorted(clean_contacts, key=lambda x: float(x["t"])):
        if deduped:
            prev = deduped[-1]
            if abs(float(p["t"]) - float(prev["t"])) < 0.6 and _dist(p["point_1000"], prev["point_1000"]) < 35:
                continue
        deduped.append(p)

    # 3. Select up to 5 well-distributed milestone contacts across the episode
    max_pts = 5
    if len(deduped) > max_pts:
        # Always include first and last, plus evenly spaced interior milestones prioritizing grasp_close/release variety
        idxs = [int(round(i * (len(deduped) - 1) / (max_pts - 1))) for i in range(max_pts)]
        selected_contacts = [deduped[i] for i in sorted(set(idxs))]
    else:
        selected_contacts = deduped

    new_vlm: list[dict[str, Any]] = []
    for p in selected_contacts:
        t_s = round(float(p["t"]), 2)
        pt = [int(p["point_1000"][0]), int(p["point_1000"][1])]
        ev = str(p.get("event") or "target_object")
        lbl = _pick_semantic_label(t_s, ev, pt, subtasks, orig_vlm)
        new_vlm.append({
            "t": t_s,
            "arm": None,
            "event": "target_object",
            "source": "vlm_grounded",
            "camera": p.get("camera") or main_cam,
            "point_1000": pt,
            "label": lbl,
            "subtask_text": "",
        })

    # 4. If episode has < 4 contacts (e.g. pushing/wiping/single-grasp), supplement using active-arm EE track at key subtasks
    if len(new_vlm) < 4:
        existing_ts = [x["t"] for x in new_vlm]
        # Candidate moments: subtask starts/ends for non-retract subtasks
        cand_subs = [
            s for s in subtasks
            if "retract" not in str(s.get("text", "")).lower()
            and str(s.get("target_object", "")).strip().lower() not in {"", "none"}
        ]
        for s in cand_subs:
            if len(new_vlm) >= 4:
                break
            t_mid = round(min(dur - 0.1, max(0.2, 0.5 * (float(s["start"]) + float(s["end"])))), 2)
            if any(abs(t_mid - et) < 1.2 for et in existing_ts):
                continue
            arm = str(s.get("arm") or "arm")
            if arm == "both":
                arm = (kin.get("arms") or ["arm"])[0]
            ee_pt = _ee_pos_at(kin, arm, t_mid)
            if ee_pt is None:
                continue
            # If V6 already had a close VLM point within 140px of the EE, keep V6's point; else anchor to EE
            lbl = _clean_label(s.get("target_object") or "target object")
            pt_use = ee_pt
            for ov in orig_vlm:
                if abs(float(ov.get("t", 0.0)) - t_mid) <= 3.5 and ov.get("point_1000"):
                    if _dist(ov["point_1000"], ee_pt) <= 130:
                        pt_use = [int(ov["point_1000"][0]), int(ov["point_1000"][1])]
                        lbl = _clean_label(ov.get("label") or lbl)
                        break
            new_vlm.append({
                "t": t_mid,
                "arm": None,
                "event": "target_object",
                "source": "vlm_grounded",
                "camera": main_cam,
                "point_1000": pt_use,
                "label": lbl,
                "subtask_text": "",
            })
            existing_ts.append(t_mid)

    # 5. Final fallback: if still empty (no contacts AND no EE track), preserve original V6 VLM points
    if not new_vlm:
        new_vlm = orig_vlm

    merged = sorted(non_vlm + new_vlm, key=lambda x: (float(x.get("t", 0.0)), 0 if x.get("source") == "vlm_grounded" else 1))
    out["grounded_points"] = merged
    out["vlm_points_anchored"] = True
    return out

