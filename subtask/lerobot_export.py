"""Export all pipeline annotations into strict LeRobot v3 language columns.

Strictly adheres to `lerobot/src/lerobot/datasets/language.py` and
https://huggingface.co/docs/lerobot/en/language_and_recipes:
  - `language_persistent`: list<struct<role, content, style, timestamp: float32, camera, tool_calls>>
    Styles: `subtask`, `plan`, `memory`, `motion`, `task_aug` -> `camera` MUST be None
  - `language_events`: list<struct<role, content, style, camera, tool_calls>>
    Styles: `vqa` (grounded 2D points), `trace` (2D gripper traces) -> `camera` MUST be `observation.images.<cam>`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(".")
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest_200.json"
RUNS_DIR = DATA_DIR / "runs"
EXPORT_DIR = DATA_DIR / "lerobot_language"

PERSISTENT_STYLES = {"subtask", "plan", "memory", "motion", "task_aug"}
EVENT_ONLY_STYLES = {"interjection", "vqa", "trace"}
VIEW_DEPENDENT_STYLES = {"vqa", "trace"}


def validate_camera_field(style: str, camera: str | None) -> None:
    if style in VIEW_DEPENDENT_STYLES:
        if not camera or not camera.startswith("observation.images."):
            raise ValueError(f"View-dependent style {style!r} requires camera='observation.images.*', got {camera!r}")
    else:
        if camera is not None:
            raise ValueError(f"Camera-agnostic style {style!r} MUST have camera=None, got {camera!r}")


def build_lerobot_language_rows(annotation: dict[str, Any], ep_meta: dict[str, Any]) -> dict[str, Any]:
    """Convert one episode's pipeline output into exact LeRobot language_persistent & language_events rows."""
    persistent: list[dict[str, Any]] = []
    events_by_t: dict[float, list[dict[str, Any]]] = {}

    def add_persistent(role: str, content: str, style: str, ts: float) -> None:
        validate_camera_field(style, None)
        persistent.append(
            {
                "role": role,
                "content": content,
                "style": style,
                "timestamp": float(round(ts, 4)),
                "camera": None,
                "tool_calls": None,
            }
        )

    def add_event(ts: float, role: str, content: str, style: str, camera: str) -> None:
        validate_camera_field(style, camera)
        key = round(float(ts), 3)
        events_by_t.setdefault(key, []).append(
            {
                "role": role,
                "content": content,
                "style": style,
                "camera": camera,
                "tool_calls": None,
            }
        )

    # 1. task_aug rows (t=0, role=user, camera=None)
    seen_aug: set[str] = set()
    for p in annotation.get("task_rephrasings") or []:
        s = str(p).strip()
        if s and s not in seen_aug:
            seen_aug.add(s)
            add_persistent("user", s, "task_aug", 0.0)

    # 2. subtask rows (timestamp = span start, role=assistant, camera=None)
    for st in annotation.get("subtasks") or []:
        txt = str(st.get("text") or "").strip()
        if txt:
            add_persistent("assistant", txt, "subtask", float(st.get("start", 0.0)))

    # 3. plan rows (remaining steps at each subtask start, role=assistant, camera=None)
    for pl in annotation.get("plans") or []:
        txt = str(pl.get("text") or "").strip()
        if txt:
            add_persistent("assistant", txt, "plan", float(pl.get("t", 0.0)))

    # 4. memory rows (MEM first-person compressed memory, role=assistant, camera=None)
    for mem in annotation.get("memory") or []:
        txt = str(mem.get("text") or "").strip()
        if txt:
            add_persistent("assistant", txt, "memory", float(mem.get("t", 0.0)))

    # 5. motion rows (deterministic r4r REP-103 atomic motions, role=assistant, camera=None)
    for mot in annotation.get("atomic_motions") or []:
        txt = str(mot.get("text") or "").strip()
        if txt:
            add_persistent("assistant", txt, "motion", float(mot.get("start", 0.0)))

    # 6. vqa rows (2D grounded points in camera frame, role=user + role=assistant, camera=observation.images.*)
    main_cam = ep_meta["main_camera"]
    for pt in annotation.get("grounded_points") or []:
        coord = pt.get("point_1000")
        if not coord or len(coord) != 2:
            continue
        cam = pt.get("camera") or main_cam
        if not cam.startswith("observation.images."):
            cam = main_cam
        ts = float(pt.get("t", 0.0))
        label = str(pt.get("label") or f"point at {coord}")
        event_kind = pt.get("event", "contact")
        add_event(ts, "user", f"Locate the 2D {event_kind} point for: {pt.get('subtask_text') or label}", "vqa", cam)
        add_event(ts, "assistant", f"{label} ({coord[0]}, {coord[1]})", "vqa", cam)

    # 6b. structured LeRobot annotation_pipeline VQA rows (spatial / attribute / count JSON payloads)
    for vq in annotation.get("vqa_items") or []:
        q = str(vq.get("question") or "").strip()
        ans_json = vq.get("lerobot_json")
        ans_txt = json.dumps(ans_json, ensure_ascii=False, separators=(",", ":")) if isinstance(ans_json, dict) else str(vq.get("answer") or "").strip()
        if not q or not ans_txt:
            continue
        cam = vq.get("camera") or main_cam
        if not cam.startswith("observation.images."):
            cam = main_cam
        ts = float(vq.get("t", 0.0))
        add_event(ts, "user", q, "vqa", cam)
        add_event(ts, "assistant", ans_txt, "vqa", cam)

    # 7. trace rows (2D projected gripper trajectories, role=assistant, camera=observation.images.*)
    for tr in annotation.get("traces") or []:
        pts = tr.get("points_1000")
        if not pts:
            continue
        cam = tr.get("camera") or main_cam
        if not cam.startswith("observation.images."):
            cam = main_cam
        ts = float(tr.get("t", 0.0))
        arm = tr.get("arm", "arm")
        coord_str = ", ".join(f"[{p[0]}, {p[1]}]" for p in pts)
        add_event(ts, "assistant", f"2D {arm} gripper trace: {coord_str}", "trace", cam)

    persistent.sort(key=lambda r: (r["timestamp"], r["style"]))
    event_timeline = [
        {"timestamp": ts, "events": evs}
        for ts, evs in sorted(events_by_t.items(), key=lambda x: x[0])
    ]
    return {
        "ep_uid": ep_meta["ep_uid"],
        "pipeline_id": annotation["pipeline_id"],
        "task": annotation["episode_task"],
        "language_persistent": persistent,
        "language_events_timeline": event_timeline,
        "counts": {
            "subtask": sum(1 for r in persistent if r["style"] == "subtask"),
            "plan": sum(1 for r in persistent if r["style"] == "plan"),
            "memory": sum(1 for r in persistent if r["style"] == "memory"),
            "motion": sum(1 for r in persistent if r["style"] == "motion"),
            "task_aug": sum(1 for r in persistent if r["style"] == "task_aug"),
            "vqa": sum(1 for item in event_timeline for e in item["events"] if e["style"] == "vqa"),
            "trace": sum(1 for item in event_timeline for e in item["events"] if e["style"] == "trace"),
        },
    }


def export_pipeline_parquet(pipeline_id: str, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Write validated LeRobot-schema Parquet files (`meta/tasks.parquet` + `language_annotations.parquet`)."""
    run_dir = RUNS_DIR / pipeline_id
    out_dir = EXPORT_DIR / pipeline_id
    out_dir.mkdir(parents=True, exist_ok=True)

    persistent_struct = pa.struct(
        [
            pa.field("role", pa.string(), nullable=False),
            pa.field("content", pa.string(), nullable=True),
            pa.field("style", pa.string(), nullable=True),
            pa.field("timestamp", pa.float32(), nullable=False),
            pa.field("camera", pa.string(), nullable=True),
            pa.field("tool_calls", pa.list_(pa.string()), nullable=True),
        ]
    )
    event_struct = pa.struct(
        [
            pa.field("role", pa.string(), nullable=False),
            pa.field("content", pa.string(), nullable=True),
            pa.field("style", pa.string(), nullable=True),
            pa.field("camera", pa.string(), nullable=True),
            pa.field("tool_calls", pa.list_(pa.string()), nullable=True),
        ]
    )

    ep_uids: list[str] = []
    ep_tasks: list[str] = []
    pers_col: list[list[dict[str, Any]]] = []
    ev_ts_col: list[list[float]] = []
    ev_rows_col: list[list[list[dict[str, Any]]]] = []
    totals = {"subtask": 0, "plan": 0, "memory": 0, "motion": 0, "task_aug": 0, "vqa": 0, "trace": 0}

    for ep in episodes:
        f = run_dir / f"{ep['ep_uid']}.json"
        if not f.exists():
            continue
        ann = json.loads(f.read_text())
        built = build_lerobot_language_rows(ann, ep)
        ep_uids.append(ep["ep_uid"])
        ep_tasks.append(built["task"])
        pers_col.append(built["language_persistent"])
        ev_ts_col.append([item["timestamp"] for item in built["language_events_timeline"]])
        ev_rows_col.append([item["events"] for item in built["language_events_timeline"]])
        for k, v in built["counts"].items():
            totals[k] += v

    schema = pa.schema(
        [
            pa.field("ep_uid", pa.string()),
            pa.field("task", pa.string()),
            pa.field("language_persistent", pa.list_(persistent_struct)),
            pa.field("language_event_timestamps", pa.list_(pa.float32())),
            pa.field("language_events_by_timestamp", pa.list_(pa.list_(event_struct))),
        ]
    )
    table = pa.table(
        {
            "ep_uid": ep_uids,
            "task": ep_tasks,
            "language_persistent": pa.array(pers_col, type=pa.list_(persistent_struct)),
            "language_event_timestamps": pa.array(ev_ts_col, type=pa.list_(pa.float32())),
            "language_events_by_timestamp": pa.array(ev_rows_col, type=pa.list_(pa.list_(event_struct))),
        },
        schema=schema,
    )
    pq.write_table(table, out_dir / "language_annotations.parquet", compression="zstd")

    # Also write LeRobot-compatible meta/tasks.parquet
    uniq_tasks = list(dict.fromkeys(ep_tasks))
    tasks_tbl = pa.table({"task_index": list(range(len(uniq_tasks))), "task": uniq_tasks})
    pq.write_table(tasks_tbl, out_dir / "tasks.parquet")

    stats = {"pipeline_id": pipeline_id, "episodes": len(ep_uids), "unique_tasks": len(uniq_tasks), "row_counts": totals}
    (out_dir / "export_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    episodes = manifest["episodes"]
    all_stats = []
    for pdir in sorted(RUNS_DIR.iterdir()):
        if pdir.is_dir() and not pdir.name.startswith("_"):
            st = export_pipeline_parquet(pdir.name, episodes)
            all_stats.append(st)
            print(f"Exported {st['pipeline_id']:30s} eps={st['episodes']:3d} rows={st['row_counts']}")
    (EXPORT_DIR / "all_export_stats.json").write_text(json.dumps(all_stats, indent=2))


if __name__ == "__main__":
    main()
