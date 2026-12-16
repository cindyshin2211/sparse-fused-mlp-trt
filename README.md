# Sparse GEMM + GELU fused MLP kernel for TensorRT

Code and data for our study of 2:4 structured sparsity and GELU fusion in TensorRT transformer MLPs
(paper under review).

TensorRT accelerates 2:4-sparse weights with Sparse Tensor Cores, but in FP16 vision transformers it never
selects a sparse kernel for FC1 (GEMM + GELU). The reason is not that sparse is slower. TensorRT fuses GELU
into the FC1 GEMM, and its kernel library has no FP16 sparse GEMM with a GELU epilogue. This repository
contains:

- a TensorRT plugin that runs the whole MLP block (LayerNorm, sparse FC1 + GELU, sparse FC2, residual) with
  2:4 sparse GEMMs and a GELU epilogue in one kernel;
- the baselines needed to separate the effect of sparsity from the effect of GELU fusion;
- the measurement scripts and the aggregated results for four GPUs;
- an analytical model that predicts the size of the sparse and fusion gains, with its calibration data and
  pre-registered predictions.

## Main results

Latency change is `(ours / baseline - 1) x 100`, negative is faster. End-to-end, CUDA Graph, best of three
engine builds. Baseline is the faster of two TensorRT 2:4 engines (original graph and sequence-first graph).

| GPU | Arch | TensorRT | Median change, 13 models | Batch sizes |
|---|---|---|---:|---|
| RTX 5090 | sm_120 | 11.2 | -11.7% | 1 to 128 |
| RTX 2000 Ada | sm_89 | 10.3 | -9.1% | 1 to 128 |
| RTX A6000 | sm_86 | 10.3 | -5.4% | 1 to 128 |
| Jetson AGX Orin | sm_87 | 10.3 | -4.1% | 1 to 8 |

Our kernel is faster in 357 of 364 cells (range -26.7% to +2.3%). The per-cell numbers are in
`results/grid_4gpu.json`.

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
tensor-core term: `T = a + R*K*(t*BM*BN*[1 or 1/2] + m*(BM+BN))` (post-hoc analysis, MAE 0.62 pp on the same
cells). Table headers printed by the script are in Korean.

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

## Notes and limitations

- Source comments and script log messages are in Korean.
- The final kernel does not use CUTLASS epilogue visitor trees. It is built with
  `-DFC2_SPLITK -DFC1_GELU_AS -DFC2_DIRECT -DH_TOKEN -DNO_EVT` (hand-written epilogue, erf-based GELU).
- The plugin replaces transformer blocks whose residual structure matches `x + p + MLP(LN(x + p))`. Blocks
  that do not match (for example the last BEiT block and CaiT class-attention blocks) stay in TensorRT.
- The INT8 plugin (`fused_mlp_i8_plugin.cpp`) and the LLM configurations of `kernel/build.sh` are included
  as source. Their benchmark harness is not part of this release.
- A new GPU needs its own calibration measurements for the prediction model.

## License

BSD 3-Clause, see `LICENSE`. Files derived from CUTLASS keep the NVIDIA copyright notice
(`third_party/README.md`).
