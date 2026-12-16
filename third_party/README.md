# Third-party code

## CUTLASS (BSD-3-Clause, NVIDIA Corporation)

The kernel is built against CUTLASS at commit `cf064d2e` (`v4.5.0-20-gcf064d2e`). CUTLASS is not vendored.

```bash
git clone https://github.com/NVIDIA/cutlass.git ~/cutlass
cd ~/cutlass && git checkout cf064d2e
git apply /path/to/this/repo/third_party/cutlass_cf064d2e.patch
```

`cutlass_cf064d2e.patch` changes two lines of `include/cutlass/gemm/threadblock/mma_sparse_multistage.h`.
Upstream computes the number of warps that load the sparse metadata operand as `kThreads / 32`, which is 0
when the metadata tile needs fewer than 32 threads (small N tiles such as 128x32). The patch rounds up and
selects loader threads by thread index.

Two files under `kernel/src/` are modified copies of CUTLASS headers and keep the NVIDIA copyright
notice and BSD-3-Clause license text:

| File | Derived from |
|---|---|
| `kernel/src/k5/mma_sparse_multistage_opt.h` | `cutlass/gemm/threadblock/mma_sparse_multistage.h` |
| `kernel/src/kroot/sparse_gemm_with_visitor_splitk.h` | `cutlass/gemm/kernel/sparse_gemm_with_visitor.h` |

`kernel/src/kroot/dense_gemm_with_visitor.h` is written for this project and follows the structure of the
CUTLASS kernel classes.

TensorRT, CUDA and the pretrained timm models are not redistributed. Install them from their own sources.
