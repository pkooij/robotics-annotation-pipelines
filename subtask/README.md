# 🧠 `subtask/` — Steerable Multi-Abstraction Annotation (`Gemini 3.8 Flash 0.5fps Compact + r4r FK`)

Production pipeline producing **all 7 steerable supervision layers** in strict **LeRobot v3** format (`language_persistent` + `language_events`), running on **CPU workers + Direct Google Gemini API** (zero GPUs required).

**Why `Gemini 3.8 Flash`?**
Compared against open-weight alternatives (`GLM-5.3 Flash`), `Gemini 3.8 Flash` avoids critical errors on **left vs. right arm attribution and object identity**, while keeping token usage minimal via `0.5 fps` native video (`MEDIA_RESOLUTION_LOW`), Explicit Context Caching (shared system prefix), and compact positional JSON expanded deterministically on CPU.

---

## 🎨 Architecture: Exact Inputs → Annotation Engine → 7 Exact Outputs

```mermaid
flowchart LR
    classDef inp fill:#0284c7,stroke:#0369a1,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef cpu fill:#db2777,stroke:#9d174d,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef vlm fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#111827,font-weight:bold
    classDef outP fill:#059669,stroke:#065f46,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef outE fill:#0d9488,stroke:#115e59,stroke-width:2px,color:#ffffff,font-weight:bold

    subgraph IN["📥 INPUTS (Per Episode)"]
        I1["🎥 Main-Cam RGB Video\n(main.mp4)"]:::inp
        I2["📐 r4r Camera Poses\n(Extrinsics c2w + K)"]:::inp
        I3["🦾 Robot FK Kinematics\n(3D EE Poses + Gripper)"]:::inp
    end

    subgraph PIPE["🧠 STEERABLE ENGINE (CPU Workers + Direct Gemini API)"]
        K1["1. r4r_kinematics.py (CPU)\n• Gripper & Speed-Valley CUTS\n• REP-103 Atomic Motions\n• 2D/3D EE Projections & Contacts"]:::cpu
        V1["2. Gemini 3.8 Flash (Direct API)\n• 0.5 fps Native Video (LOW)\n• Explicit Cached System Prefix\n• Ultra-Lean CUTS Prompt (~120 tok)\n• Compact Positional JSON (~210 tok)"]:::vlm
        P1["3. Deterministic Grounding (CPU)\n• Kinematic Cut Snapping + Arm Fix\n• Plans & First-Person MEM\n• StagingValidator VQA Expansion\n• FK Contact-Anchored 2D Points"]:::cpu
        E1["4. lerobot_export.py (CPU)\nStrict LeRobot v3 Parquet (zstd)"]:::cpu

        K1 --> V1 --> P1 --> E1
        K1 --> P1
    end

    subgraph OUT["📦 EXACT OUTPUTS (7 Layers)"]
        OP["📝 language_persistent (camera=None)\n1. episode_task & task_aug\n2. subtasks ([start, end], arm)\n3. plans (remaining steps)\n4. memory (MEM episodic history)\n5. motion (REP-103 atomic motions)"]:::outP
        OE["🎯 language_events (camera=images.*)\n6. vqa (2/ep: spatial / attr / count)\n7. vqa 2D Points (contact-anchored)\n8. trace (2D/3D gripper trajectories)"]:::outE
    end

    I1 --> V1
    I2 --> K1
    I3 --> K1
    E1 --> OP
    E1 --> OE
```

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

- Automatically creates an **Explicit Context Cache** for the shared system prompt (`STATIC_SYSTEM_PREFIX + COMPACT_SCHEMA_ADDENDUM`) with exponential backoff on HTTP 429/5xx.
- Resumes cleanly on restart (skips episodes already written to `--out-dir`).

### 4. Export LeRobot v3 Parquet

Run [`subtask/lerobot_export.py`](./subtask/lerobot_export.py) to write zstd-compressed `language_annotations.parquet` and `tasks.parquet` matching `lerobot/src/lerobot/datasets/language.py`.
