# ⚡ `depth/` — V4-Turbo Multi-View Metric Depth @ 5 fps (`392+392 · 1-Pass CUDA`)

100% **Apache 2.0** production metric depth pipeline fusing **`depth-anything/DA3-LARGE-1.1`** (multi-view pose-conditioned geometry) and **`depth-anything/DA3METRIC-LARGE`** (sharp single-view metric prior) with a **full-CUDA zero-sync alignment & fusion engine**.

- **Verified Accuracy:** `221.9 mm` MAE on real hardware ZED 512 + RealSense 480 RGB-D ground truth (improving over the unoptimized baseline's `232.5 mm`), `0.093` AbsRel on NYU Depth v2 Kinect ground truth, Master True-GT Score `67.0 / 100` (`-0.89%` vs unoptimized `67.6`), plus **PropGate** (`-73%` far-wall wrist↔head offset) and episode-level temporal scale-locking.
- **Verified Throughput:** `96.1 views/sec` on 1× NVIDIA H200 (`6.62×` real-time across 10 random 1-minute 5 fps videos with PropGate + temporal scale-locking; `19.5×` faster than CPU post-processing).
- **Storage Format (LeRobot v3 + Viewer Standard):** Lossless **FFV1 v3 16-bit grayscale MP4** (`-c:v ffv1 -level 3 -g 1 -coder 0 -context 0 -slices 4 -pix_fmt gray16le -movflags +faststart`, `uint16` millimetres, `0` = invalid) — fast random-access decode (every frame is a keyframe via `g=1` + `+faststart`), lossless uint16 mm preservation (`±0.50 mm` rounding from float32 metres), zero clipping beyond 10 m, and emits exact LeRobot v3 `meta/info.json` feature metadata (`video.extra_options: {level: 3, coder: 0, context: 0, slices: 4}`, `video.faststart: true`, `is_depth_map: true`).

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
- **Storage:** `--format ffv1` (default) exports lossless **FFV1 v3 `gray16le` MP4** (`-level 3 -g 1 -coder 0 -context 0 -slices 4 +faststart`, `uint16` mm); `--format png16` exports 16-bit PNGs; `--format hevc12` is kept as the legacy 12-bit HEVC fallback.
- **`fuse_passes=2` (Optional Exact Mode):** Adds a 2nd cross-view CUDA fusion pass (`-0.15%` delta vs unoptimized baseline, tighter multi-view `r4r` consistency).
- **Streaming Chunking:** `annotate_clip_5fps_v4_turbo()` streams arbitrary-length episodes in `50`-step (`10s`) chunks so VRAM stays under `18 GB` on any H200 / H100 / B300 GPU.
