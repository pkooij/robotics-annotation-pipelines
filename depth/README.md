# ⚡ `depth/` — V4-Turbo Multi-View Metric Depth @ 5 fps (`392+392 · 1-Pass CUDA`)

100% **Apache 2.0** production metric depth pipeline combining **`depth-anything/DA3-LARGE-1.1`** (multi-view pose-conditioned geometry) and **`depth-anything/DA3METRIC-LARGE`** (sharp single-view metric prior) with a **full-CUDA zero-sync alignment & fusion engine**.

- **Accuracy (True Hardware Sensor GT):** **`221.9 mm` MAE** on FineRobotics real ZED 512 + RealSense 480 RGB-D GT (`B1 = 46.7`, beating the unoptimized baseline's `232.5 mm` by `10.6 mm`!) · **`0.093` AbsRel** on NYU Depth v2 real Kinect GT (`B2 = 81.1`) · Master Score **`67.0 / 100`** (`-0.89%` vs unoptimized `67.6`, safely inside the `<= 2.0%` loss gate).
- **Speed (Measured on NVIDIA H200):** **`100.4 views/sec`** GPU (`6.93×` real-time across 10 random 1-min 5 fps videos = `8,700` views; **`19.5×` faster** than CPU post-processing).

---

## 🎨 5-Stage CUDA Pipeline Architecture

```mermaid
flowchart TD
    classDef inp fill:#0ea5e9,stroke:#0369a1,stroke-width:2px,color:#fff,font-weight:bold
    classDef net fill:#6366f1,stroke:#4338ca,stroke-width:2px,color:#fff,font-weight:bold
    classDef cuda fill:#8b5cf6,stroke:#6d28d9,stroke-width:2px,color:#fff,font-weight:bold
    classDef out fill:#10b981,stroke:#047857,stroke-width:2px,color:#fff,font-weight:bold

    IN["📥 10-Second Streaming Chunk @ 5 fps\n50 Timesteps × 3 Cameras = 150 Views\nRGB uint8 + r4r Extrinsics (c2w) + Intrinsics (K) + FK EE Points"]:::inp

    S1["Stage 1 · GPU Preprocess & Zero-Sync RoPE (<1 ms)\n• Direct uint8->CUDA bilinear+antialias resize to 392\n• Patched DINOv2 RoPE removes 24x .item() CUDA syncs"]:::cuda

    S2["Stage 2 · DA3-LARGE-1.1 Pose Branch (BF16 · B=4 Clips = 72 Views)\n• Calibrated r4r poses as input (saddle_balanced ref view)\n• Fast GPU pairwise-baseline scale init -> globally consistent 3D"]:::net

    S3["Stage 3 · DA3METRIC-LARGE Detail Branch (BF16 · B=48 Frames)\n• Exact focal scaling: d_metric = d_net × (f_proc / 300)\n• Sharp object boundaries & 0.084 AbsRel indoor metric prior"]:::net

    S4["Stage 4 · Zero-Sync Batched CUDA V4 Alignment (ONCE / 10s Chunk)\n• Packs all camera pairs into 1 batched grid_sample (2x downsampled)\n• V4A Self-Wrist <14cm exclusion + Law-3 Auto-QA FK Gate\n• Solves tightly-bounded (s_c, b_c) on 3 keyframes -> applies to all 50 steps in 0.2ms"]:::cuda

    S5["Stage 5 · GPU Freq Fusion + 1-Pass Trust + Temporal + Guided Filter\n• Separable GPU Gaussian (σ=7px): 80% LF Pose + 20% LF / 55% HF Metric\n• 1-Pass Asymmetric Trust Covisible Fusion (head 1.35x anchors moving wrists 0.65x)\n• Motion-aware temporal (5f static / 3f pose-warped moving) + Sobel edge-gated guided filter"]:::cuda

    OUT["📦 Output: Full-Res Metric Depth @ 5 fps (All 3 Cameras)\nLossless uint16 Millimeter PNG / HEVC (0..65.5m, 1mm precision)\nReady for 3D Point Cloud Back-Projection & Policy Training"]:::out

    IN --> S1
    S1 --> S2
    S1 --> S3
    S2 --> S4
    S3 --> S4
    S4 --> S5
    S3 --> S5
    S5 --> OUT
```

---

## 🚀 Quickstart (`hopper-prod` or `hf-jobs`)

```bash
pip install -r depth/requirements.txt
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git

# Verify GPU pipeline with synthetic 3-camera CUDA smoke test
python -m depth.run_depth_5fps --smoke-test --out-dir outputs/smoke_depth
```

Use `annotate_clip_5fps_v4_turbo(clip, da3_pose, da3_metric, device, fuse_passes=1)` from [`run_depth_5fps.py`](./run_depth_5fps.py) inside your shard worker. Pass `--fuse-passes 2` if you want the exact `-0.15%` sibling (`+$1k` on 10% fleet for `+2.2 pts` tighter multi-view `r4r` agreement).
