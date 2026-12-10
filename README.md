# Robotics Annotation Pipelines — Multi-View Metric Depth & Steerable Subtasks

Production-ready, modular annotation pipelines turning raw multi-camera robot manipulation episodes into **LeRobot v3** supervision:

- **`depth/`** — **5 fps Multi-View Metric Depth (`V4-Turbo · 392+392 + 1-Pass CUDA Fusion`, Apache 2.0)** for **multi-GPU nodes (H200 / H100 / B300) or cloud GPU jobs**.
- **`subtask/`** — **Steerable Multi-Abstraction Language & Kinematics (`Gemini 3.8 Flash · 0.5fps Compact + r4r FK`)** for **CPU workers + Direct Google Gemini API**.

---

## End-to-End Architecture: Exact Inputs → Pipelines → Exact Outputs

<p align="center">
  <img src="./assets/architecture.svg" alt="Robotics Annotation Pipelines Architecture — Inputs, Processing & LeRobot v3 Outputs" width="100%" />
</p>

### Inputs & Outputs at a Glance

| Pipeline | Inputs Required | Outputs Produced |
| :--- | :--- | :--- |
| **`depth/`** | Multi-cam RGB videos (all available calibrated cams), calibrated `r4r` camera extrinsics (`c2w`) & intrinsics (`K`), optional 3D FK end-effector poses | Full-resolution **5 fps metric depth streams** stored natively for LeRobot ([PR #5664](https://github.com/huggingface/lerobot/pull/5664)) as **Lossless FFV1 16-bit MP4 (`gray16le`, `g=1`, `slices=16`, `uint16` mm)** for every camera, aligned in shared metric 3D space |
| **`subtask/`** | Main-camera RGB video (`main.mp4`), calibrated `r4r` camera poses + 3D robot FK end-effector poses & gripper state | Strict LeRobot v3 Parquet (`meta/tasks.parquet`, `language_persistent`, `language_events`): **Episode Task**, **Subtasks**, **Plans**, **MEM Memory**, **REP-103 Atomic Motions**, **2 Structured VQA items/ep**, **Contact-Anchored 2D VLM Points**, and **2D/3D Gripper Traces** |

---

## 🚀 How to Run

### 1. Clone & Environment Setup

```bash
git clone https://github.com/pkooij/robotics-annotation-pipelines.git
cd robotics-annotation-pipelines
```

Pass credentials **only via environment variables** (never commit keys):

```bash
export GEMINI_API_KEY="your-google-gemini-api-key"   # required for subtask/
export HF_TOKEN="your-huggingface-token"             # only if reading private HF datasets
```

---

### 2. Running the Depth Pipeline (`depth/` — GPU Node or Hugging Face Jobs)

Install GPU dependencies + Apache 2.0 Depth Anything 3:

```bash
pip install -r depth/requirements.txt
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
```

#### Quick GPU Smoke Test (Verify CUDA Engine)

```bash
python -m depth.run_depth_5fps \
  --smoke-test \
  --fuse-passes 1 \
  --out-dir outputs/smoke_depth
```

#### Running on a Multi-GPU Cluster / Slurm Shard Worker

Import `load_v4_turbo_models`, `annotate_clip_5fps_v4_turbo`, and `save_depth_ffv1_lerobot` from [`depth/run_depth_5fps.py`](./depth/run_depth_5fps.py) inside your dataset shard worker (each worker processes episodes in 10-second streaming chunks of `50` timesteps × `3` cameras = `150` views):

```python
import torch
from pathlib import Path
from depth.run_depth_5fps import (
    load_v4_turbo_models,
    annotate_clip_5fps_v4_turbo,
    save_depth_ffv1_lerobot,
)

device = torch.device("cuda")
da3_pose, da3_metric = load_v4_turbo_models(device)

# `clip` holds 5fps RGB frames, r4r c2w/K matrices, and optional FK ee_pts
depths, profile = annotate_clip_5fps_v4_turbo(
    clip, da3_pose, da3_metric, device,
    chunk_steps=50,   # 10s streaming chunks @ 5fps
    pose_win=6,       # 6-step x 3-cam = 18-view DA3 pose windows (batched B=4)
    fuse_passes=2,    # 4-DoF tilt + exposure-compensated bidirectional fusion
    res=392,
)
# Lossless FFV1 gray16le MP4 (g=1, slices=16, uint16 mm — huggingface/lerobot#5664 default)
save_depth_ffv1_lerobot(depths, Path("outputs/ep_000001_depth"), fps=5.0, slices=16, gop=1)
```

#### Running on Hugging Face Jobs (`h200` / `h200x8`)

```bash
hf jobs run --flavor h200 \
  --secrets HF_TOKEN \
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  -- bash -lc "
    apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libglib2.0-0 &&
    git clone https://github.com/pkooij/robotics-annotation-pipelines.git /tmp/pipes &&
    cd /tmp/pipes &&
    pip install -q -r depth/requirements.txt &&
    pip install -q git+https://github.com/ByteDance-Seed/Depth-Anything-3.git &&
    python -m depth.run_depth_5fps --smoke-test --fuse-passes 1
  "
```

See [`depth/README.md`](./depth/README.md) for the full 5-stage CUDA architecture breakdown and module reference.

---

### 3. Running the Subtask & Steerable Pipeline (`subtask/` — CPU Workers + Direct Gemini API)

No GPUs are needed — run extraction, post-processing, and Parquet export on **CPU workers** while calling **Direct Google Gemini API** (`gemini-3.8-flash`, Explicit Context Cache + Flex/Batch):

```bash
pip install -r subtask/requirements.txt
export GEMINI_API_KEY="your-google-gemini-api-key"
```

#### Step 1 — Extract `r4r` FK Kinematics, Cuts, Atomic Motions & 2D/3D Traces (CPU)

Run [`subtask/r4r_kinematics.py`](./subtask/r4r_kinematics.py) on your LeRobot episode parquets to generate per-episode `<ep_uid>.json` kinematics files (candidate temporal cuts, REP-103 atomic motions, 2D/3D projected EE tracks, and calibrated contact points).

#### Step 2 — Annotate Episodes with Gemini 3.8 Flash (`0.5 fps Compact + Context Cache`)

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

#### Step 3 — Export Strict LeRobot v3 Parquet (`language_persistent` & `language_events`)

Each JSON output already includes validated `lerobot_rows`; run [`subtask/lerobot_export.py`](./subtask/lerobot_export.py) to bundle all annotated episodes into zstd-compressed `language_annotations.parquet` + `meta/tasks.parquet`.

See [`subtask/README.md`](./subtask/README.md) for the detailed 7-abstraction diagram and LeRobot v3 schema specification.

---

## 📁 Repository Layout

```text
├── README.md                              # End-to-end architecture diagram & how-to-run guide
├── depth/                                 # V4-Turbo 392+392 1-Pass CUDA 5fps Metric Depth (Apache 2.0)
│   ├── README.md                          # 5-stage CUDA diagram & detailed CLI usage
│   ├── run_depth_5fps.py                  # Streaming 5fps production entrypoint
│   ├── v4_turbo_cuda.py                   # Zero-Sync RoPE, Batched BF16, Batched CUDA V4 Align & Fusion
│   ├── v4_pipeline.py                     # V4A Self-Wrist <14cm exclusion & Law-3 Auto-QA FK gate
│   ├── v3_pipeline.py                     # Depth-edge-gated RGB guided filter reference
│   ├── multiview_bundle.py                # SE(3) pose utilities, intrinsics scaling & multi-view metrics
│   └── requirements.txt
└── subtask/                               # Gemini 3.8 Flash 0.5fps Compact + Deterministic FK Layers
    ├── README.md                          # 7-abstraction diagram & LeRobot v3 schema
    ├── run_gemini38_05fps_compact.py      # Direct Gemini API + Context Cache + Contact-Anchored runner
    ├── r4r_kinematics.py                  # Deterministic REP-103 atomic motions, cuts & 2D/3D EE traces
    ├── contact_anchor_points.py           # FK Contact-Anchored 2D VLM Grounded Points
    ├── postprocess_steerable.py           # Compact JSON/VQA expansion, MEM memory, plans & arm cleanup
    ├── lerobot_export.py                  # Strict LeRobot v3 language_persistent & language_events exporter
    └── requirements.txt
```
