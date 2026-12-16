<h1 align="center">Fused 2:4 Sparse GEMM + GELU for TensorRT</h1>

<p align="center">
  <b>A TensorRT plugin that runs the transformer MLP with Sparse Tensor Cores and a GELU epilogue in one kernel,<br>
  with the benchmarks, baselines and gain model used in our paper (under review).</b>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-BSD--3--Clause-blue">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.x-76b900">
  <img alt="TensorRT" src="https://img.shields.io/badge/TensorRT-10.3%20%7C%2011.2-76b900">
  <img alt="GPUs" src="https://img.shields.io/badge/GPUs-RTX%205090%20%7C%20A6000%20%7C%202000%20Ada%20%7C%20Jetson%20Orin-555">
</p>

<p align="center"><img src="docs/grid_heatmap.png" alt="Latency change of the fused sparse kernel against TensorRT 2:4 on four GPUs, 13 models and batch sizes 1 to 128" width="100%"></p>

## Why this exists

TensorRT accelerates 2:4-sparse weights with Sparse Tensor Cores, but in FP16 vision transformers it never
selects a sparse kernel for FC1 (GEMM + GELU). The reason is not that sparse is slower. TensorRT fuses GELU
into the FC1 GEMM, and its kernel library has no FP16 sparse GEMM with a GELU epilogue, so the fusion
decision silently discards the sparsity.

```mermaid
flowchart LR
  subgraph A["TensorRT 2:4 (default)"]
    direction LR
    a1["FC1 dense GEMM<br/>+ GELU (fused)"]:::dense --> a2["FC2 sparse GEMM"]:::sparse
  end
  subgraph B["TensorRT 2:4, GELU fusion broken"]
    direction LR
    b1["FC1 sparse GEMM"]:::sparse --> b2["GELU kernel"]:::extra --> b3["FC2 sparse GEMM"]:::sparse
  end
  subgraph C["This repository"]
    direction LR
    c1["FC1 sparse GEMM<br/>+ GELU epilogue"]:::sparse --> c2["FC2 sparse GEMM<br/>+ residual"]:::sparse
  end
  classDef dense fill:#f47230,stroke:#f47230,color:#fff
  classDef sparse fill:#257de0,stroke:#257de0,color:#fff
  classDef extra fill:#888,stroke:#888,color:#fff
```

Blue boxes run on Sparse Tensor Cores. `A` loses sparsity in FC1, `B` pays for an extra pass over the FC1
output, `C` keeps both.

## Results

Latency change is `(ours / baseline - 1) x 100`, negative is faster. End-to-end, CUDA Graph, best of three
engine builds. The baseline is the faster of two TensorRT 2:4 engines (original graph and sequence-first graph).

| GPU | Arch | TensorRT | Median change, 13 models | Batch sizes |
|---|---|---|---:|---|
| RTX 5090 | sm_120 | 11.2 | **-11.7%** | 1 to 128 |
| RTX 2000 Ada | sm_89 | 10.3 | **-9.1%** | 1 to 128 |
| RTX A6000 | sm_86 | 10.3 | **-5.4%** | 1 to 128 |
| Jetson AGX Orin | sm_87 | 10.3 | **-4.1%** | 1 to 8 |

The fused kernel is faster in 357 of 364 cells (range -26.7% to +2.3%).

```mermaid
xychart-beta
    title "Median end-to-end latency reduction against TensorRT 2:4 (%)"
    x-axis ["RTX 5090", "RTX 2000 Ada", "RTX A6000", "Jetson AGX Orin"]
    y-axis "Reduction (%)" 0 --> 14
    bar [11.7, 9.1, 5.4, 4.1]
```

### Every cell, per GPU

Click a GPU to open its table. Rows are models, columns are batch sizes, values are latency change in percent.
🟦 10% or more faster, 🔹 faster, 🔸 slower.

<!-- grid-tables:begin -->
<details>
<summary><b>RTX 5090</b>: median -11.7%, best -26.7%, faster in 104 of 104 cells</summary>

| Model | b1 | b2 | b4 | b8 | b16 | b32 | b64 | b128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeiT-S | 🔹 -2.9 | 🔹 -7.1 | 🔹 -7.2 | 🔹 -8.9 | 🔹 -4.1 | 🔹 -5.6 | 🔹 -6.8 | 🔹 -3.8 |
| DeiT3-S | 🔹 -3.9 | 🔹 -7.6 | 🔹 -9.4 | 🟦 -11.0 | 🔹 -4.6 | 🔹 -5.6 | 🔹 -6.6 | 🔹 -3.5 |
| CaiT-S24 | 🔹 -3.1 | 🔹 -3.5 | 🔹 -4.3 | 🔹 -3.3 | 🔹 -0.4 | 🔹 -0.7 | 🔹 -1.2 | 🔹 -0.4 |
| DeiT-B | 🟦 -10.5 | 🔹 -8.0 | 🔹 -8.4 | 🔹 -4.9 | 🟦 -11.1 | 🟦 -16.0 | 🟦 -15.3 | 🟦 -15.0 |
| DeiT3-B | 🟦 -11.6 | 🔹 -8.9 | 🔹 -9.7 | 🔹 -6.3 | 🟦 -11.2 | 🟦 -16.0 | 🟦 -15.3 | 🟦 -15.0 |
| BEiT-B | 🔹 -9.5 | 🔹 -7.4 | 🔹 -6.5 | 🔹 -4.3 | 🔹 -8.2 | 🟦 -13.2 | 🟦 -12.6 | 🟦 -12.5 |
| ViT-B@384 | 🔹 -9.6 | 🔹 -7.9 | 🟦 -14.9 | 🟦 -13.1 | 🟦 -14.1 | 🟦 -15.0 | 🟦 -15.7 | 🟦 -11.4 |
| Mixer-B | 🟦 -19.7 | 🟦 -15.1 | 🟦 -12.0 | 🔹 -8.2 | 🟦 -13.8 | 🟦 -22.6 | 🟦 -21.0 | 🟦 -21.9 |
| ViT-L | 🔹 -5.3 | 🟦 -11.2 | 🟦 -14.6 | 🟦 -18.7 | 🟦 -15.7 | 🟦 -10.3 | 🟦 -16.2 | 🟦 -19.3 |
| DeiT3-L | 🔹 -7.4 | 🟦 -11.8 | 🟦 -15.2 | 🟦 -19.5 | 🟦 -15.8 | 🟦 -10.7 | 🟦 -16.2 | 🟦 -19.3 |
| Mixer-L | 🔹 -8.5 | 🟦 -13.2 | 🟦 -18.9 | 🟦 -23.2 | 🟦 -20.2 | 🟦 -14.6 | 🟦 -22.5 | 🟦 -26.7 |
| ViT-L@384 | 🔹 -7.3 | 🔹 -5.8 | 🟦 -11.8 | 🟦 -17.6 | 🟦 -15.4 | 🟦 -16.3 | 🟦 -14.4 | 🟦 -14.1 |
| ViT-H | 🟦 -16.6 | 🟦 -18.2 | 🟦 -12.0 | 🔹 -9.1 | 🟦 -15.9 | 🟦 -17.3 | 🟦 -19.0 | 🟦 -15.7 |

</details>

<details>
<summary><b>RTX 2000 Ada</b>: median -9.1%, best -22.0%, faster in 102 of 104 cells</summary>

| Model | b1 | b2 | b4 | b8 | b16 | b32 | b64 | b128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeiT-S | 🟦 -11.3 | 🔹 -5.6 | 🔹 -2.5 | 🔹 -3.4 | 🔹 -1.6 | 🔹 -3.3 | 🔹 -5.1 | 🔹 -5.4 |
| DeiT3-S | 🟦 -11.6 | 🔹 -3.5 | 🔸 +0.3 | 🔹 -1.9 | 🔹 -0.2 | 🔹 -0.7 | 🔹 -2.9 | 🔹 -1.6 |
| CaiT-S24 | 🔹 -4.5 | 🔹 -0.5 | 🔸 +0.4 | 🔹 -2.2 | 🔹 -0.1 | 🔹 -0.3 | 🔹 -0.4 | 🔹 -0.3 |
| DeiT-B | 🔹 -6.9 | 🟦 -12.1 | 🔹 -8.0 | 🔹 -9.7 | 🔹 -8.9 | 🔹 -9.6 | 🔹 -9.7 | 🔹 -9.8 |
| DeiT3-B | 🔹 -5.6 | 🟦 -11.1 | 🔹 -7.0 | 🔹 -9.2 | 🔹 -6.9 | 🔹 -8.7 | 🔹 -7.0 | 🔹 -6.9 |
| BEiT-B | 🔹 -4.1 | 🔹 -9.3 | 🔹 -5.0 | 🔹 -8.3 | 🔹 -5.9 | 🔹 -7.5 | 🔹 -5.6 | 🔹 -5.8 |
| ViT-B@384 | 🔹 -6.4 | 🔹 -8.5 | 🔹 -7.9 | 🔹 -8.4 | 🔹 -9.0 | 🔹 -9.1 | 🔹 -8.7 | 🔹 -8.7 |
| Mixer-B | 🔹 -9.3 | 🟦 -22.0 | 🟦 -18.2 | 🟦 -20.9 | 🟦 -18.5 | 🟦 -18.7 | 🟦 -19.1 | 🟦 -19.9 |
| ViT-L | 🔹 -9.4 | 🔹 -9.5 | 🟦 -11.8 | 🟦 -10.6 | 🔹 -9.8 | 🟦 -11.3 | 🟦 -11.1 | 🟦 -10.9 |
| DeiT3-L | 🔹 -7.8 | 🔹 -8.8 | 🟦 -11.1 | 🔹 -9.8 | 🔹 -8.8 | 🔹 -9.4 | 🔹 -8.7 | 🔹 -8.6 |
| Mixer-L | 🟦 -12.6 | 🟦 -19.9 | 🟦 -20.8 | 🟦 -20.3 | 🟦 -21.1 | 🟦 -19.8 | 🟦 -20.2 | 🟦 -20.3 |
| ViT-L@384 | 🔹 -8.8 | 🟦 -10.5 | 🔹 -8.9 | 🟦 -10.7 | 🟦 -10.1 | 🟦 -10.2 | 🟦 -10.0 | 🔹 -9.9 |
| ViT-H | 🔹 -9.1 | 🟦 -11.3 | 🟦 -14.4 | 🟦 -10.4 | 🟦 -10.8 | 🟦 -11.5 | 🟦 -11.3 | 🟦 -10.7 |

</details>

<details>
<summary><b>RTX A6000</b>: median -5.4%, best -17.9%, faster in 101 of 104 cells</summary>

| Model | b1 | b2 | b4 | b8 | b16 | b32 | b64 | b128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeiT-S | 🔹 -5.4 | 🔹 -5.4 | 🔹 -3.4 | 🔸 +0.0 | 🔹 -7.1 | 🔹 -4.6 | 🔹 -5.2 | 🔹 -7.6 |
| DeiT3-S | 🔹 -7.6 | 🔹 -2.7 | 🔹 -1.1 | 🔸 +1.8 | 🔹 -2.3 | 🔹 -1.4 | 🔹 -1.9 | 🔹 -7.0 |
| CaiT-S24 | 🔹 -3.3 | 🔹 -0.7 | 🔹 -0.5 | 🔸 +0.1 | 🔹 -0.1 | 🔹 -1.6 | 🔹 -0.0 | 🔹 -1.1 |
| DeiT-B | 🟦 -12.2 | 🔹 -4.7 | 🔹 -4.1 | 🔹 -6.3 | 🔹 -5.3 | 🔹 -5.5 | 🔹 -4.8 | 🔹 -4.1 |
| DeiT3-B | 🟦 -12.9 | 🔹 -2.8 | 🔹 -2.2 | 🔹 -5.4 | 🔹 -3.4 | 🔹 -4.0 | 🔹 -2.1 | 🔹 -4.7 |
| BEiT-B | 🔹 -9.7 | 🔹 -1.8 | 🔹 -3.2 | 🔹 -4.8 | 🔹 -3.9 | 🔹 -2.4 | 🔹 -1.8 | 🔹 -0.2 |
| ViT-B@384 | 🔹 -5.0 | 🔹 -6.5 | 🔹 -4.6 | 🔹 -4.9 | 🔹 -4.3 | 🔹 -3.4 | 🔹 -3.5 | 🔹 -6.0 |
| Mixer-B | 🟦 -16.3 | 🟦 -12.7 | 🟦 -13.2 | 🟦 -16.4 | 🟦 -17.4 | 🟦 -16.0 | 🟦 -16.4 | 🟦 -17.1 |
| ViT-L | 🔹 -9.1 | 🔹 -6.8 | 🔹 -7.5 | 🔹 -8.3 | 🔹 -5.0 | 🔹 -5.8 | 🔹 -5.9 | 🔹 -7.2 |
| DeiT3-L | 🔹 -9.7 | 🔹 -4.6 | 🔹 -7.9 | 🔹 -7.1 | 🔹 -3.3 | 🔹 -3.7 | 🔹 -4.5 | 🔹 -3.3 |
| Mixer-L | 🟦 -12.9 | 🟦 -15.9 | 🟦 -16.2 | 🟦 -17.5 | 🟦 -14.5 | 🟦 -17.0 | 🟦 -16.8 | 🟦 -17.9 |
| ViT-L@384 | 🔹 -5.1 | 🔹 -5.8 | 🔹 -6.2 | 🔹 -7.1 | 🔹 -4.8 | 🔹 -5.9 | 🔹 -8.3 | 🔹 -6.6 |
| ViT-H | 🔹 -7.4 | 🔹 -8.3 | 🔹 -6.8 | 🟦 -10.2 | 🔹 -4.7 | 🔹 -6.0 | 🔹 -7.5 | 🔹 -6.2 |

</details>

<details>
<summary><b>Jetson Orin</b>: median -4.1%, best -19.8%, faster in 50 of 52 cells</summary>

| Model | b1 | b2 | b4 | b8 |
|---|---:|---:|---:|---:|
| DeiT-S | 🔹 -2.7 | 🔹 -1.8 | 🔹 -3.7 | 🔹 -2.0 |
| DeiT3-S | 🔹 -4.9 | 🔹 -0.9 | 🔹 -2.1 | 🔸 +2.3 |
| CaiT-S24 | 🔹 -4.8 | 🔹 -1.0 | 🔹 -0.8 | 🔸 +0.2 |
| DeiT-B | 🔹 -2.3 | 🔹 -3.4 | 🔹 -4.9 | 🔹 -5.0 |
| DeiT3-B | 🔹 -6.4 | 🔹 -1.4 | 🔹 -2.8 | 🔹 -3.0 |
| BEiT-B | 🔹 -1.5 | 🔹 -1.3 | 🔹 -1.3 | 🔹 -1.9 |
| ViT-B@384 | 🔹 -3.3 | 🔹 -3.7 | 🔹 -4.3 | 🔹 -5.5 |
| Mixer-B | 🔹 -4.1 | 🟦 -17.8 | 🟦 -14.6 | 🟦 -18.8 |
| ViT-L | 🔹 -8.0 | 🔹 -5.5 | 🔹 -6.6 | 🔹 -6.3 |
| DeiT3-L | 🔹 -9.0 | 🔹 -4.4 | 🔹 -4.8 | 🔹 -3.8 |
| Mixer-L | 🟦 -13.1 | 🟦 -16.2 | 🟦 -19.8 | 🟦 -16.2 |
| ViT-L@384 | 🔹 -1.4 | 🔹 -4.7 | 🔹 -7.3 | 🟦 -11.7 |
| ViT-H | 🔹 -7.0 | 🔹 -2.6 | 🔹 -4.1 | 🔹 -2.7 |

</details>
<!-- grid-tables:end -->

### Findings

<details>
<summary><b>Is breaking GELU fusion enough?</b> No: the extra GELU pass can cost more than sparsity gains.</summary>

Replacing GELU with a standalone plugin lets TensorRT pick a sparse FC1 without changing the graph outputs.
Median latency change against TensorRT 2:4 default, 41 cells:

| GPU | TensorRT, GELU fusion broken | Fused sparse kernel |
|---|---:|---:|
| RTX 5090 | +1.1% | **-8.4%** |
| RTX 2000 Ada | -6.9% | **-9.2%** |
| RTX A6000 | -1.3% | **-5.4%** |
| Jetson AGX Orin | +5.8% | **-2.9%** |

The fused sparse kernel is faster than the fusion-broken engine in 40 of 41 cells.

</details>

<details>
<summary><b>Where does the gain come from?</b> Mostly sparsity, with a smaller fusion term.</summary>

2x2 ablation with the same kernel (sparse or dense FC1, fused or separate GELU), median of five models at
batch 1, end-to-end:

| GPU | 2:4 sparsity (sparse vs fastest dense) | GELU fusion (fused vs separate kernel) |
|---|---:|---:|
| Jetson AGX Orin | -9.9% | -2.0% |
| RTX A6000 | -8.1% | -1.8% |
| RTX 2000 Ada | -6.4% | -0.8% |
| RTX 5090 | -5.7% | -3.2% |

</details>

<details>
<summary><b>Can the gain be predicted?</b> Yes, within about 1 pp on unseen models.</summary>

A per-GPU model calibrated on synthetic MLP shapes predicts the sparse and fusion savings of unseen models
and batch sizes: mean absolute error 1.56 pp on 136 cells (four GPUs), 0.67 pp on 71 cells with the L2-overflow
term (three GPUs). See [Gain prediction model](#gain-prediction-model).

</details>

<details>
<summary><b>What is in the box</b></summary>

- a TensorRT plugin that runs the whole MLP block (LayerNorm, sparse FC1 + GELU, sparse FC2, residual) with
  2:4 sparse GEMMs and a GELU epilogue;
- the baselines needed to separate the effect of sparsity from the effect of GELU fusion;
- the measurement scripts and the aggregated results for four GPUs;
- an analytical model that predicts the size of the sparse and fusion gains, with its calibration data and
  pre-registered predictions.

</details>

## Repository layout

| Path | Content |
|---|---|
| `kernel/src/k5/` | Kernel source (`fused_mlp.cu`), TensorRT plugins (FP16 and INT8), GELU approximations |
| `kernel/src/kroot/` | Kernel classes: sparse GEMM with split-K, dense GEMM with the same epilogue |
| `kernel/build.sh` | Builds one plugin `.so` per (model size, tile configuration) |
| `bench/` | Model export, graph surgery, engine build, timing, grid search, 2x2 ablation, accuracy, profiling |
| `baseline/` | TensorRT 2:4 with GELU fusion broken (standalone GELU plugin) |
| `model/` | Gain prediction model, calibration data, pre-registered predictions, end-to-end measurements |
| `results/` | Aggregated results used in the paper |
| `figures/` | Script that draws the README figure and fills the per-GPU result tables from `results/` |
| `docs/` | README figure |
| `third_party/` | CUTLASS version and patch |

## Requirements

- NVIDIA GPU with Sparse Tensor Cores (Ampere or newer). Tested on sm_86, sm_87, sm_89, sm_120.
- CUDA 12.6 or newer with `nvcc`, TensorRT 10.3 or 11.2 with Python bindings.
- CUTLASS at commit `cf064d2e` with the patch in `third_party/` (see `third_party/README.md`).
- Python packages in `requirements.txt`.
- For the profiling scripts only: Nsight Systems (`nsys`) and Nsight Compute (`ncu`).

## Setup

```bash
git clone https://github.com/NVIDIA/cutlass.git ~/cutlass
(cd ~/cutlass && git checkout cf064d2e && git apply /path/to/repo/third_party/cutlass_cf064d2e.patch)
pip install -r requirements.txt
cp env.example.sh env.sh      # then edit: nvcc, GPU arch, TensorRT and CUTLASS paths
```

Every script reads `env.sh` at the repository root. RTX 5090 (sm_120) needs `B_XF="-DACC16"`.

## Quick start: one model, one batch size

A cell is identified by a key (`<model>_b<batch>`), a timm model name and a batch size. Model keys and
timm names are listed in `bench/models13.txt`.

```bash
cd bench
# 2x2 ablation with a fixed tile configuration: sparse/dense FC1 x fused/unfused GELU, plus TensorRT 2:4
TILE=128x64_128x64_s3 bash ablation_2x2.sh deitS_b1 deit_small_patch16_224 1
cat res/deitS_b1.fcn3.jsonl
```

Each output line is one engine build: `c` is the variant, `g.med` the median latency in ms.

| Variant | FC1 main loop | GELU | Build flags added to the final kernel |
|---|---|---|---|
| `trt` | TensorRT 2:4 engine (dense FC1 + fused GELU chosen by TensorRT) | | |
| `SF` | sparse | fused (epilogue) | none (final kernel) |
| `SU` | sparse | separate kernel | `-DFC1_UNFUSED` |
| `DF` | dense, same tile and epilogue | fused | `-DFC1_DENSE2` |
| `DU` | dense | separate kernel | `-DFC1_DENSE2 -DFC1_UNFUSED` |
| `DK1`-`DK4` | dense with K tile 32 (TensorRT-style), four FC1 tiles | fused | `-DFC1_DENSE2 -DTB1_K=32 -DWP1_K=32` |

The sparse effect is `SF` against the fastest dense variant `min(DF, DK1..DK4)`. The fusion effect is `SF`
against `SU`. `FCN3_CS="SF DF DU"` restricts the run to the listed variants.

The first run downloads the pretrained timm weights. Kernels are built on demand into `kernel/so/`.

## Reproducing the paper

| Result | Command (in `bench/` unless noted) | Output |
|---|---|---|
| Grid: ours vs TensorRT 2:4, with tile search | `bash grid.sh <key> <timm name> <batch>` | `res/<key>.sf.cfc.jsonl`, best tile in `res/<key>.sf.tile` |
| 2x2 ablation (sparsity x fusion) | `bash ablation_2x2.sh <key> <timm name> <batch>` | `res/<key>.fcn3.jsonl` |
| TensorRT 2:4 with GELU fusion broken (A/B/C) | `bash ../baseline/build_gelu.sh`, then `CLEANB_SF=1 bash ../baseline/unfused_trt.sh <key> <timm name> <batch>` | `baseline/res/<key>.cleanb_sf.jsonl` |
| ImageNet accuracy | `python acc5.py <plan> <plugin.so or -> <timm name> <val dir> <out prefix>` | top-1 / top-5 |
| Per-kernel time of a TensorRT engine | `bash kernel_time.sh <key> <timm name> <batch>` | `res/<key>.cfd.<A or B>.json` |
| Same-tile sparse vs dense hardware counters | `bash ncu_same_tile.sh <key> <timm name> <batch>`, then `python ncu_same_tile_ana.py res <key>` | `res/<key>.ncst.<SF or DF>.csv` |
| Gain prediction model | see below | tables on stdout |

`grid.sh` builds all tile candidates in `tiles19.txt` (19 kernels per model size, several minutes each),
measures each once, re-measures the best three twice and writes the fastest tile. `ablation_2x2.sh`,
`unfused_trt.sh` and `ncu_same_tile.sh` use that tile unless `TILE=` is set. `TILES="a b"` restricts the
candidates. `TX="..."` in `env.sh` adds GPU-specific candidates. The paper uses four extra tiles on
RTX 5090 (FC1 with 4 stages) and four on Orin (FC2 256x128 with 3 and 4 stages); both lists and the per-GPU
toolchain settings are in `env.example.sh`.

The TensorRT baseline of the paper is the faster of the sequence-first engine (`trt` in `grid.sh`) and the
original-graph engine (`trt` in `ablation_2x2.sh`).

In the baseline script, `A` is TensorRT 2:4 (GELU fused, FC1 dense), `B` is the same graph with GELU
replaced by a standalone plugin so that TensorRT can pick a sparse FC1, and `C` is our kernel.

### Tile names

`128x64s4_64x32_s3` means FC1 threadblock tile 128x64 with 4 pipeline stages (3 if omitted), FC2 tile 64x32
with 3 stages. Tiles are M x N, where M indexes output features and N indexes tokens.

### Measurement protocol

- `rg4.py` warms up for at least 5 s and 50 iterations, captures one inference in a CUDA Graph, runs it for
  about 10 s (60 to 800 replays), drops the first 3/8 and reports the median.
- `warm.sh` heats the GPU for 30 s before each cell and logs the SM clock every second.
- Each variant is built three times in interleaved order. The paper reports the fastest build.
- GPU clocks were pinned during the paper measurements. Without pinning expect larger build-to-build spread.

## Gain prediction model

`model/sparse_gain_model.py` predicts how much sparse FC1 and GELU fusion save over the dense, unfused
version of the same kernel. It does not predict the win or loss against TensorRT.

```
GEMM time        T = a + b * R * K,           R = ceil(#CTAs / #SMs)
Fusion saving    dT = (alpha + beta*H) + delta * s(H / L2) * H - gamma * R * BM * BN
```

`K` is the GEMM inner dimension, `H` the FC1 output size in MB, `BM x BN` the FC1 tile.

```bash
cd model
python sparse_gain_model.py score prereg/prereg_v1.json      # 136 cells, 4 GPUs: MAE 1.56 pp
python sparse_gain_model.py reduced prereg/prereg_v1.json prereg/prereg_v3.json
```

The second command prints the final model on the 71 cells measured after the prediction file was frozen
(MAE 0.67 pp, three GPUs), and a three-coefficient structural form in which 2:4 halves only the
tensor-core term: `T = a + R*K*(t*BM*BN*[1 or 1/2] + m*(BM+BN))` (fitted after the measurements; MAE 0.62 pp on the same cells).

| Data | Content |
|---|---|
| `model/data/calib/gemm_<gpu>.jsonl`, `gemm_k32_<gpu>.jsonl` | Kernel time of FC1/FC2 per tile configuration on 14 synthetic MLP shapes |
| `model/data/calib/fusion_<gpu>.jsonl` | Fused vs unfused FC1 on the same shapes |
| `model/data/e2e/<gpu>/*.fcn3.jsonl` | End-to-end `SF`/`DF`/`DU` measurements: validation cells and calibration-only models |
| `model/prereg/prereg_v1.json` | Predictions frozen before measurement (synthetic calibration only) |
| `model/prereg/prereg_v3.json` | Final model; `already_measured` lists the cells excluded from scoring |

## Results files

| File | Content |
|---|---|
| `results/grid_4gpu.json` | Latency change vs the faster TensorRT 2:4 engine, per GPU and model. Values are ordered by batch 1, 2, 4, ..., 128 (Orin: 1 to 8) |
| `results/ablation_2x2.json` | 2x2 ablation at batch 1, five models, four GPUs |
| `results/unfused_trt_4gpu.json` | A/B/C comparison summary, 41 cells |

## Scope

- The plugin replaces transformer blocks whose residual structure matches `x + p + MLP(LN(x + p))`. Blocks
  that do not match (for example the last BEiT block and CaiT class-attention blocks) stay in TensorRT.
- The INT8 plugin (`fused_mlp_i8_plugin.cpp`) and the LLM configurations of `kernel/build.sh` are included
  as source. Their benchmark harness is not part of this release.
- A new GPU needs its own calibration measurements for the prediction model.

## License

BSD 3-Clause, see `LICENSE`. Files derived from CUTLASS keep the NVIDIA copyright notice
(`third_party/README.md`).
