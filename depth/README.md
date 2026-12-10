# ⚡ `depth/` — V4-Turbo Multi-View Metric Depth @ 5 fps (`392+392 · 1-Pass CUDA`)

100% **Apache 2.0** production metric depth pipeline fusing **`depth-anything/DA3-LARGE-1.1`** (multi-view pose-conditioned geometry) and **`depth-anything/DA3METRIC-LARGE`** (sharp single-view metric prior) with a **full-CUDA zero-sync alignment & fusion engine**.

- **Verified Accuracy:** `221.9 mm` MAE on real hardware ZED 512 + RealSense 480 RGB-D ground truth (improving over the unoptimized baseline's `232.5 mm`), `0.093` AbsRel on NYU Depth v2 Kinect ground truth, Master True-GT Score `67.0 / 100` (`-0.89%` vs unoptimized `67.6`), plus **PropGate** (`-73%` far-wall wrist↔head offset) and episode-level temporal scale-locking.
- **Verified Throughput:** `96.1 views/sec` on 1× NVIDIA H200 (`6.62×` real-time across 10 random 1-minute 5 fps videos with PropGate + temporal scale-locking; `19.5×` faster than CPU post-processing).
- **Storage Format (LeRobot Native):** Lossy **12-bit log-quantized HEVC** (`gray12le`, `crf=16`, short GOP `-g 10` = keyframe every 2s at 5 fps) — bit-compatible with LeRobot's `DepthEncoderConfig` / `dequantize_depth()`, ~20–100× smaller than lossless FFV1 with `~2 mm` MAE reconstruction error.

---

## Architecture: Exact Inputs → 5-Stage CUDA Engine → Exact Outputs

<p align="center">
  <img src="../assets/depth_pipeline.svg" alt="Depth Pipeline Architecture — 5 fps Multi-View Metric Depth (V4-Turbo)" width="100%" />
</p>

---

## 🚀 How to Run

### 1. Install Dependencies

```bash
pip install -r depth/requirements.txt
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
```

### 2. Run CUDA Smoke Test

```bash
python -m depth.run_depth_5fps \
  --smoke-test \
  --fuse-passes 1 \
  --out-dir outputs/smoke_depth
```

### 3. Run in Production (GPU Node or Hugging Face Jobs)

- **`fuse_passes=1` (Default · Production Champion):** Best real hardware RGB-D MAE (`221.9 mm`) with **PropGate** depth-proportional fusion (`-73%` far-wall offset) and episode-level temporal scale-locking (`96.1 v/s` H200).
- **Storage:** `--format hevc12` (default) exports LeRobot-native lossy 12-bit log-quantized HEVC (`crf=16`, `-g 10`); pass `--format png16` only for local debugging.
- **`fuse_passes=2` (Optional Exact Mode):** Adds a 2nd cross-view CUDA fusion pass (`-0.15%` delta vs unoptimized baseline, tighter multi-view `r4r` consistency).
- **Streaming Chunking:** `annotate_clip_5fps_v4_turbo()` streams arbitrary-length episodes in `50`-step (`10s`) chunks so VRAM stays under `18 GB` on any H200 / H100 / B300 GPU.
