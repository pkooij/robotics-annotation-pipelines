# 🧠 `subtask/` — Steerable Multi-Abstraction Annotation (`Gemini 3.8 Flash 0.5fps Compact + r4r FK`)

Production pipeline producing **all 8 steerable supervision streams** in strict **LeRobot v3** format (`language_persistent` + `language_events`), running on **CPU workers + Direct Google Gemini API** (zero GPUs required).

**Why `Gemini 3.8 Flash`?**
Compared against open-weight alternatives (`GLM-5.3 Flash`), `Gemini 3.8 Flash` avoids critical errors on **left vs. right arm attribution and object identity**, while keeping token usage minimal via `0.5 fps` native video (`MEDIA_RESOLUTION_LOW`), Explicit Context Caching (shared system prefix), and compact positional JSON expanded deterministically on CPU.

---

## Architecture: Exact Inputs → Annotation Engine → 8 Exact Outputs

<p align="center">
  <img src="../assets/subtask_pipeline.svg" alt="Subtask Pipeline Architecture — Steerable Multi-Abstraction Supervision" width="100%" />
</p>

---

## 📦 Exact Output Schema (LeRobot v3)

| Layer | Parquet Column & `style` | Camera Field | Generator |
| :--- | :--- | :---: | :--- |
| **Episode Task** | `meta/tasks.parquet` (`task`) | — | Gemini 3.8 Flash |
| **Subtasks** | `language_persistent` (`subtask`) | `None` | Gemini 3.8 Flash + kinematic cut snapping |
| **Plans** | `language_persistent` (`plan`) | `None` | Deterministic remaining steps at each cut |
| **Episodic Memory (MEM)** | `language_persistent` (`memory`) | `None` | Deterministic first-person history |
| **Atomic Motions** | `language_persistent` (`motion`) | `None` | Deterministic REP-103 FK kinematics |
| **Structured VQA (2/ep)** | `language_events` (`vqa`) | `observation.images.*` | Gemini compact tuple → StagingValidator JSON |
| **2D Grounded VLM Points** | `language_events` (`vqa`) | `observation.images.*` | Calibrated FK contact pixels + VLM labels |
| **2D / 3D Gripper Traces** | `language_events` (`trace`) | `observation.images.*` | Calibrated `r4r` FK projection (`[0..1000]`) |

---

## 🚀 How to Run (CPU Workers + Direct Gemini API)

### 1. Install Dependencies & Set API Key

```bash
pip install -r subtask/requirements.txt
export GEMINI_API_KEY="your-google-ai-studio-or-vertex-key"
```

### 2. Compute Deterministic FK Kinematics (CPU)

Run [`subtask/r4r_kinematics.py`](./r4r_kinematics.py) on your episode Parquet files to produce `<ep_uid>.json` containing kinematic cuts, REP-103 atomic motions, 2D/3D EE tracks, and contact anchors.

### 3. Run Gemini 3.8 Flash `0.5 fps Compact` Annotation

**Live / Concurrent API mode:**
```bash
python -m subtask.run_gemini38_05fps_compact \
  --manifest data/manifest.json \
  --episodes-dir data/episodes \
  --kinematics-dir data/r4r_derived \
  --out-dir outputs/subtask_gemini38 \
  --workers 16 \
  --model gemini-3.8-flash \
  --fps 0.5
```

**Async Batch API mode (recommended for fleet-scale runs):**
```bash
python -m subtask.run_gemini38_05fps_compact \
  --manifest data/manifest.json \
  --episodes-dir data/episodes \
  --kinematics-dir data/r4r_derived \
  --out-dir outputs/subtask_gemini38 \
  --batch-mode \
  --max-jsonl-mb 1400 \
  --model gemini-3.8-flash \
  --fps 0.5
```

- Automatically creates an **Explicit Context Cache** for the shared system prompt (`STATIC_SYSTEM_PREFIX + COMPACT_SCHEMA_ADDENDUM`) with exponential backoff on HTTP 429/5xx.
- Enforces native Gemini **`responseJsonSchema`** structured JSON decoding (plus a trailing-bracket repair fallback in `extract_json_object`) to prevent malformed nested VQA arrays.
- In `--batch-mode`, automatically splits JSONL payloads at `<= 1,400 MB` (safely below Gemini's `2 GB` Files API single-file upload cap) and submits via the Resumable Files API.
- Resumes cleanly on restart (skips episodes already written to `--out-dir`).

### 4. Export LeRobot v3 Parquet

Run [`subtask/lerobot_export.py`](./subtask/lerobot_export.py) to write zstd-compressed `language_annotations.parquet` and `tasks.parquet` matching `lerobot/src/lerobot/datasets/language.py`.
