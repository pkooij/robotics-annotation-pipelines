# 🧠 `subtask/` — Steerable Multi-Abstraction Annotation (`Gemini 3.8 Flash 0.5fps Compact + r4r FK`)

Production pipeline producing **all 7 steerable supervision layers** in strict **LeRobot v3** format (`language_persistent` + `language_events`) for **`$96.59 / 1,000 video hours`** (`~$21.3k–$22.7k` for 220k–235k hours on Direct Gemini API Flex/Batch Promo `<= Dec 2026`).

**Why `Gemini 3.8 Flash` over `GLM-5.3 Flash`?**
While both are similarly priced (`$96.59` vs `$101.60 / 1k hrs`), `GLM-5.3 Flash` occasionally makes critical errors on **left vs. right arm attribution and object identity**. `Gemini 3.8 Flash` delivers stronger ground-truth semantic alignment (`GT 3.13/5`, VQA `#1`) with **zero GPUs required** (runs via Direct Gemini API + `hopper-cpu`).

---

## 🎨 Multi-Abstraction Architecture (Inputs → Annotation → 7 LeRobot v3 Outputs)

```mermaid
flowchart TD
    classDef inp fill:#0ea5e9,stroke:#0369a1,stroke-width:2px,color:#fff,font-weight:bold
    classDef cpu fill:#ec4899,stroke:#be185d,stroke-width:2px,color:#fff,font-weight:bold
    classDef vlm fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#111827,font-weight:bold
    classDef outP fill:#10b981,stroke:#047857,stroke-width:2px,color:#fff,font-weight:bold
    classDef outE fill:#14b8a6,stroke:#0f766e,stroke-width:2px,color:#fff,font-weight:bold

    IN["📥 Episode Inputs (hopper-cpu)\n• Main-cam MP4 video\n• Calibrated r4r camera extrinsics/intrinsics\n• 3D Robot FK EE poses & gripper state"]:::inp

    K1["Step 1 · r4r_kinematics.py ($0 CPU)\n• Detects gripper close/release & speed-valley CUTS\n• Computes REP-103 directional atomic motions\n• Projects 2D/3D EE trajectories & contact pixels"]:::cpu

    V1["Step 2 · Gemini 3.8 Flash Direct API (0.5 fps Native Video)\n• Explicit Context Cache (90% off static system prefix)\n• Ultra-lean kinematic CUTS prompt (~120 tokens)\n• Compact positional JSON (~210 output tokens, think=low)"]:::vlm

    P1["Step 3 · Deterministic Expansion & Grounding ($0 CPU)\n• Snap subtasks to kinematic CUTS + arm safety net\n• Synthesize Plans + First-Person MEM Memory\n• Expand 2 StagingValidator VQA tuples (spatial/attr/count)\n• Anchor 2D VLM Points to calibrated FK contact pixels"]:::cpu

    E1["Step 4 · lerobot_export.py ($0 CPU)\nWrites strict LeRobot v3 Parquet (zstd)"]:::cpu

    OP["📝 language_persistent (camera=None)\n1. episode_task & task_aug\n2. subtasks ([start, end], arm, object)\n3. plans (remaining steps at each cut)\n4. memory (MEM episodic history)\n5. motion (REP-103 atomic motions)"]:::outP

    OE["🎯 language_events (camera=observation.images.*)\n6. vqa (Spatial / Attribute / Count JSON)\n7. vqa 2D Points (Contact-Anchored [x, y] 0..1000)\n8. trace (2D/3D projected gripper trajectories)"]:::outE

    IN --> K1
    IN --> V1
    K1 --> V1
    V1 --> P1
    K1 --> P1
    P1 --> E1
    E1 --> OP
    E1 --> OE
```

---

## 📦 What Every Annotated Episode Produces

| Layer | LeRobot Column & Style | Source | Cost |
| :--- | :--- | :--- | :---: |
| **Episode Task** | `meta/tasks.parquet` (`task`) | Gemini 3.8 Flash | Included |
| **Subtasks** | `language_persistent` (`style="subtask"`) | Gemini 3.8 Flash + kinematic cut snapping | Included |
| **Plans** | `language_persistent` (`style="plan"`) | Deterministic from subtasks | `$0` |
| **Episodic Memory (MEM)** | `language_persistent` (`style="memory"`) | Deterministic first-person compression | `$0` |
| **Atomic Motions** | `language_persistent` (`style="motion"`) | Deterministic REP-103 FK kinematics | `$0` |
| **Structured VQA (2/ep)** | `language_events` (`style="vqa"`) | Gemini compact tuple → StagingValidator JSON | Included |
| **2D Grounded VLM Points** | `language_events` (`style="vqa"`) | FK contact pixels + VLM semantic labels | `$0` |
| **2D / 3D Gripper Traces** | `language_events` (`style="trace"`) | Calibrated `r4r` FK projection (`[0..1000]`) | `$0` |

---

## 🚀 Quickstart (`hopper-cpu` + Direct Gemini API)

```bash
pip install -r subtask/requirements.txt
export GEMINI_API_KEY="your-google-ai-studio-or-vertex-key"

# 1. Extract r4r FK kinematics, atomic motions, cuts & 2D/3D traces on hopper-cpu
#    (via subtask/r4r_kinematics.py)

# 2. Run Gemini 3.8 Flash 0.5fps Compact + Explicit Context Cache + Contact-Anchored Points
python -m subtask.run_gemini38_05fps_compact \
  --manifest data/manifest.json \
  --episodes-dir data/episodes \
  --kinematics-dir data/r4r_derived \
  --out-dir outputs/subtask_gemini38 \
  --workers 16
```
