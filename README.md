# 🤖 Robotics Production Annotation Pipelines — Metric Depth (5 fps) & Steerable Subtasks

Production-ready, benchmark-verified pipelines for large-scale physical-AI dataset annotation into **LeRobot v3** format:

1. **`depth/` — Multi-View Metric Depth @ 5 fps (`V4-Turbo · 392+392 + 1-Pass CUDA Fusion`, 100% Apache 2.0)**
   - Fuses **`depth-anything/DA3-LARGE-1.1`** (multi-view pose-conditioned geometry) + **`depth-anything/DA3METRIC-LARGE`** (sharp single-view metric prior) with full-CUDA alignment, separable-Gaussian frequency fusion, 1-pass asymmetric trust fusion, motion-aware temporal filtering, and edge-gated guided sharpening.
   - **Measured speed:** **`100.4 views/sec`** on 1× NVIDIA H200 (`6.93×` real-time across 10 random 1-min videos = `8,700` real 5 fps views; **`19.5×` faster** than unoptimized CPU post-processing).
   - **Compute target:** Internal **`hopper-prod`** (B300/H200/H100) or **`hf-jobs`** (`h200x8`).
2. **`subtask/` — Multi-Abstraction Steerable Language & Kinematics (`Gemini 3.8 Flash · 0.5fps Compact + VQA + r4r FK`)**
   - Produces **all 7 steerable supervision layers** per episode: **Episode Task**, **Subtasks**, **Plans**, **Episodic Memory (MEM)**, **REP-103 Atomic Motions**, **Spatial/Attribute/Count VQA**, **Contact-Anchored 2D VLM Points**, and **2D/3D Gripper Traces**.
   - Chosen over `GLM-5.3 Flash` because `Gemini 3.8 Flash` avoids critical left/right & object hallucination errors at virtually identical cost.
   - **Compute target:** **`hopper-cpu`** (video decode + deterministic FK kinematics + Parquet export) + **Direct Google Gemini API** (Flex/Batch + Explicit Context Caching).

---

## 🎨 End-to-End Architecture (Inputs → Pipelines → LeRobot v3 Outputs)

```mermaid
flowchart LR
    %% Styling
    classDef inputNode fill:#0ea5e9,stroke:#0369a1,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef depthNode fill:#6366f1,stroke:#4338ca,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef subNode fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#111827,font-weight:bold
    classDef cpuNode fill:#ec4899,stroke:#be185d,stroke-width:2px,color:#ffffff,font-weight:bold
    classDef outNode fill:#10b981,stroke:#047857,stroke-width:2px,color:#ffffff,font-weight:bold

    subgraph IN["📥 Inputs (LeRobot v3 Dataset)"]
        I1["🎥 Multi-Cam RGB Videos\n(Head / Top + Left/Right Wrists)"]:::inputNode
        I2["📐 Calibrated r4r Poses\n(Extrinsics c2w + Intrinsics K)"]:::inputNode
        I3["🦾 Robot FK Kinematics\n(3D EE Poses + Gripper State)"]:::inputNode
    end

    subgraph DEPTH["⚡ depth/ — V4-Turbo 392+392 + 1-Pass CUDA (hopper-prod / hf-jobs)"]
        D1["1. GPU Preprocess +\nZero-Sync RoPE (<1ms)"]:::depthNode
        D2["2. DA3-LARGE-1.1 (392 BF16)\nMulti-View Pose Geometry"]:::depthNode
        D3["3. DA3METRIC-LARGE (392 BF16)\nSharp Metric Prior"]:::depthNode
        D4["4. Batched CUDA V4 Align\n(Auto-QA FK + <14cm Wrist Gate)"]:::depthNode
        D5["5. GPU Freq Blend + 1-Pass Trust\n+ Temporal + Edge Guided Filter"]:::depthNode
        D1 --> D2
        D1 --> D3
        D2 --> D4
        D3 --> D4
        D4 --> D5
        D3 --> D5
    end

    subgraph SUB["🧠 subtask/ — Steerable Multi-Abstraction (hopper-cpu + Gemini API)"]
        S1["1. r4r_kinematics.py ($0 CPU)\nREP-103 Motions · Cuts · 2D/3D Traces"]:::cpuNode
        S2["2. Gemini 3.8 Flash Direct API\n0.5fps Native Video + 90% Cached Prefix\nUltra-Compact Positional JSON"]:::subNode
        S3["3. Deterministic Expansion ($0 CPU)\nPlans · MEM · StagingValidator VQA\nContact-Anchored 2D VLM Points"]:::cpuNode
        S1 --> S2
        S2 --> S3
        S1 --> S3
    end

    subgraph OUT["📦 Unified LeRobot v3 Outputs"]
        O1["🗺️ 5 fps Metric Depth\nAll 3 Cams (uint16 mm PNG/HEVC)\n221.9 mm Real RGB-D MAE"]:::outNode
        O2["📝 language_persistent\n• episode_task  • subtasks\n• plans  • memory (MEM)\n• REP-103 atomic motions"]:::outNode
        O3["🎯 language_events\n• Spatial / Attribute / Count VQA\n• Contact-Anchored 2D VLM Points\n• 2D/3D Gripper Traces"]:::outNode
    end

    I1 --> D1
    I2 --> D2
    I2 --> D4
    I3 --> D4
    D5 --> O1

    I1 --> S2
    I2 --> S1
    I3 --> S1
    S3 --> O2
    S3 --> O3
```

---

## 💰 Measured Production Cost & Compute Summary (Current Cleaned Fleet)

Audited live across all active dataset repos (`235.0k` unique video hours / `~220k` rounded target; `10%` slice = **`22.0k–23.5k` hours**):

### 1. Metric Depth @ 5 fps for 10% of the Fleet (`depth/`)
*Empirically measured across 10 random 1-minute 5 fps videos (`8,700` views) on NVIDIA H200: **`100.4 views/sec`** GPU (`75.7 v/s` worst-case serial decode+GPU).*

| Compute Option | Speed / GPU | **10% = 23.5k hrs** (`3 cams` · `1.27B` views) | **10% = 22.0k hrs** (`3 cams` · `1.19B` views) | Wall-Clock (`8×` Node) |
| :--- | :---: | :---: | :---: | :---: |
| **`hopper-prod` · 1× B300 Node Res (`$36/node-hr`)** | `~160.7 v/s` *(1.6×)* | **`$9,872`** *($8,556 @ 2.6c)* | **`$9,243`** *($8,010 @ 2.6c)* | `257–274 hrs` (`10.7–11.4 d`) |
| **`hopper-prod` · Cloud H100 SXM (`$2.50/GPU-hr`)** | `~92.4 v/s` *(0.92×)* | **`$9,538`** *($8,266 @ 2.6c)* | **`$8,930`** *($7,739 @ 2.6c)* | `447–477 hrs` (`18.6–19.9 d`) |
| **`hopper-prod` · Cloud H200 SXM (`$3.20/GPU-hr`)** | **`100.4 v/s`** *(exact)* | **`$11,232`** *($9,734 @ 2.6c)* | **`$10,516`** *($9,114 @ 2.6c)* | `411–439 hrs` (`17.1–18.3 d`) |
| **`hf-jobs` · `h200x8` (`$40/node-hr`, Overlapped)** | **`100.4 v/s`** *(exact)* | **`$17,550`** *($15,210 @ 2.6c)* | **`$16,431`** *($14,240 @ 2.6c)* | `411–439 hrs` (`17.1–18.3 d`) |

### 2. Steerable Subtasks + VQA + Points + Traces + Motions for 100% of the Fleet (`subtask/`)
*Measured live on 200 episodes (`2.0 hrs`, `36.0 s/ep` vs `37.8 s/ep` live fleet avg) with real Google AI Studio `usageMetadata` (**`$96.59 / 1,000 hrs`** Flex Promo `<= Dec 31, 2026`):*

| Pricing Tier (`Gemini 3.8 Flash · 0.5fps Compact`) | Unit Cost (`/1k hrs`) | **220k hrs** | **235k hrs (Exact Live)** | Compute |
| :--- | :---: | :---: | :---: | :--- |
| **Direct Gemini API · Flex / Batch Promo (`<= Dec 2026`)** | **`$96.59`** | **`$21,250`** | **`$22,697`** | Direct API + `hopper-cpu` |
| **Direct Gemini API · Post-Jan 2027 Flex / Std Promo** | `$193.18` | `$42,500` | `$45,393` | Direct API + `hopper-cpu` |

#### Direct Gemini API vs. OpenRouter — Which Gives More Discount?
**Use Direct Google Gemini API (AI Studio / Vertex AI) — NOT OpenRouter:**
- **50% Batch / Flex Discount** natively supported on Direct Gemini API.
- **90% Context Caching Discount** on the shared system prompt (`$0.0375/1M` cached vs `$0.375/1M` uncached — **`57.5%` of our input tokens** are cached!). Aggregator proxies like OpenRouter do not reliably expose full Gemini explicit context caching.
- **Zero 5.5% OpenRouter platform/top-up fee** (saves `~$1,250+` outright on a `~$23k` run).
- **Additional GCP / Vertex AI Leverage:** Running via Vertex AI can stack **GCP Startup/Cloud credits or committed-spend volume discounts (10–25%)** on top of Batch pricing.

---

## 📁 Repository Layout

```text
├── README.md                              # Overview, architecture diagram & cost summary
├── depth/                                 # V4-Turbo 392+392 1-Pass CUDA 5fps Metric Depth (Apache 2.0)
│   ├── README.md                          # Detailed 5-stage CUDA pipeline diagram & CLI guide
│   ├── run_depth_5fps.py                  # Production 5fps streaming CLI (hopper-prod / hf-jobs)
│   ├── v4_turbo_cuda.py                   # Zero-Sync RoPE + Batched BF16 + Batched CUDA V4 Align & Fusion
│   ├── v4_pipeline.py                     # Reference V4A/V4B/V4C physics & Auto-QA FK gate
│   ├── v3_pipeline.py                     # Edge-gated RGB guided filter reference
│   ├── multiview_bundle.py                # SE(3) pose7->c2w, intrinsics scaling & multi-view metrics
│   └── requirements.txt
└── subtask/                               # Gemini 3.8 Flash 0.5fps Compact + Deterministic FK Steerable Layers
    ├── README.md                          # Detailed 7-abstraction diagram, LeRobot schema & CLI guide
    ├── run_gemini38_05fps_compact.py      # Production Gemini API + Context Cache + Flex/Batch runner
    ├── r4r_kinematics.py                  # $0 CPU REP-103 atomic motions, cuts & 2D/3D EE traces
    ├── contact_anchor_points.py           # $0 CPU FK Contact-Anchored 2D VLM Grounded Points
    ├── postprocess_steerable.py           # Compact JSON/VQA expansion, MEM memory, plans & arm cleanup
    ├── lerobot_export.py                  # Strict LeRobot v3 language_persistent & language_events Parquet writer
    └── requirements.txt
```

> **Security Note:** No API keys, tokens, or `.env` files are committed anywhere in this repository. Pass `GEMINI_API_KEY` (and `HF_TOKEN` for private datasets) via environment variables at runtime.
