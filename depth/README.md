# ⚡ `depth/` — V4-Turbo Multi-View Metric Depth @ 5 fps (`392+392 · 1-Pass CUDA`)

100% **Apache 2.0** production metric depth pipeline fusing **`depth-anything/DA3-LARGE-1.1`** (multi-view pose-conditioned geometry) and **`depth-anything/DA3METRIC-LARGE`** (sharp single-view metric prior) with a **full-CUDA zero-sync alignment & fusion engine**.

- **Verified Accuracy:** `221.9 mm` MAE on real hardware ZED 512 + RealSense 480 RGB-D ground truth (improving over the unoptimized baseline's `232.5 mm`), `0.093` AbsRel on NYU Depth v2 Kinect ground truth, Master True-GT Score `67.0 / 100` (`-0.89%` vs unoptimized `67.6`), plus **PropGate** (`-73%` far-wall wrist↔head offset) and episode-level temporal scale-locking.
- **Verified Throughput:** **`131.2 v/s`** on 1× NVIDIA H100 and **`204.9 v/s`** on 1× NVIDIA B300 SXM6 AC (`+36.8%` via fused Triton 24-block QK-Norm + 2D-RoPE, Triton LayerScale+Residual+FP32-LayerNorm, cuDNN 9 FMHA, single-pass Triton PropGate, and zero-autograd Triton Align MV Fwd+Grad).
- **Zero-Copy & Downstream-Ready API:** Pip-installable via root `pyproject.toml` (`pip install -e .`), `@torch.inference_mode()`-safe alignment, optional `return_gpu=True` returning `[T, H, W]` GPU float32 depth tensors with zero D2H→H2D round-trip, and optional `da3_metric=None` LITE mode (`~35%` faster multi-view depth).
- **Storage Format (LeRobot v3 + Viewer Standard):** Lossless **FFV1 v3 16-bit grayscale MP4** (`-c:v ffv1 -level 3 -g 1 -coder 0 -context 0 -slices 4 -pix_fmt gray16le -movflags +faststart`, `uint16` millimetres, `0` = invalid) — fast random-access decode (every frame is a keyframe via `g=1` + `+faststart`), lossless uint16 mm preservation (`±0.50 mm` rounding from float32 metres), zero clipping beyond 10 m, and emits exact LeRobot v3 `meta/info.json` feature metadata (`video.extra_options: {level: 3, coder: 0, context: 0, slices: 4}`, `video.faststart: true`, `is_depth_map: true`).

---

## Architecture: Exact Inputs → 5-Stage CUDA Engine → Exact Outputs

<p align="center">
  <img src="../assets/depth_pipeline.svg" alt="Depth Pipeline Architecture — 5 fps Multi-View Metric Depth (V4-Turbo)" width="100%" />
</p>

---

## 🚀 How to Run

### 1. Install Package & Dependencies

```bash
pip install -e .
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

### 4. Pack & Atomically Upload Lossless LeRobot v3 Depth Chunks to Hugging Face Hub

Use `depth.pack_lerobot_depth` to losslessly concatenate per-episode FFV1 v3 MP4s into `~200 MB` LeRobot v3 chunk MP4s (`-c copy -movflags +faststart`), verify frame counts and early `moov`, upload all video chunks via HF Hub 2.x Xet `pipelined_upload`, verify remote byte sizes, and atomically commit `meta/info.json` + `meta/episodes/**/*.parquet`:

```bash
python -m depth.pack_lerobot_depth \
  --outputs-dir outputs/my_dataset \
  --stage-dir stage/my_dataset \
  --repo <org>/<dataset> \
  --ds-prefix datasets/<name> \
  --workers 16
```

- **Pagination & Multi-Chunk Safe (`depth/lerobot_hf_io.py`):** Enumerates `meta/episodes/**/*.parquet` via paginated `HfApi.list_repo_tree` (handling >1,000 parquet files) and preserves `chunk-XXX/file-YYY.parquet` relative paths so multi-chunk files never collide in local cache.
- **Native Depth Guard:** Automatically skips datasets that already contain native sensor depth features unless `--overwrite-existing-depth` is explicitly passed.
