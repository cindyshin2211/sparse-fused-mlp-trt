// fused_mlp.h - interface between the TensorRT plugin and the kernels. The channel MLP (fc1 + GELU + fc2) runs as two fused kernels.
//   Output: [N, M2] (token-major). The fc2 epilogue writes this layout directly, without a transpose kernel.
//   MLP_CLASS is also the plugin name (it must match the ONNX op name).
#pragma once
#include <cuda_runtime.h>
#ifndef MLP_CLASS
#define MLP_CLASS FusedMlpL
#endif
#ifndef MLP_DATA
#define MLP_DATA "vitL"
#endif

class MLP_CLASS {
public:
  // M1,K1: fc1 [hidden,dim];  M2,K2: fc2 [dim,hidden]
  // block >= 0: load data/allblk/<MLP_DATA>_b{NN}_* (path relative to the working directory)
  MLP_CLASS(int M1, int K1, int M2, int K2, int block = -1);
  ~MLP_CLASS();
  // x_dev: [N, K1] fp16, out_dev: [N, M2] fp16
  int run(const void* x_dev, void* out_dev, int N, cudaStream_t stream);
#ifdef MLP_RESLN
  // p_dev: proj output [N,K1], x_dev: residual [N,K1] -> out = x+p + MLP(LN(x+p))  (K1==M2)
  int run2(const void* p_dev, const void* x_dev, void* out_dev, int N, cudaStream_t stream, int pB=0, int pN=0, void* z_dev=nullptr, int zB=0, int zN=0);  // pB>0: p is [N,B,D]. z: LN1 output for the next block (zB>0: [N,B,D])
#endif
private:
  struct Impl; Impl* impl_;
};
