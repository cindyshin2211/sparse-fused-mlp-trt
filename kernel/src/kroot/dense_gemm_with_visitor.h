// dense_gemm_with_visitor.h - dense kernel with the same structure as sparse_gemm_with_visitor_splitk.h (the dense arm of the ablation).
//   Same direct epilogue (Fc2DirectEpi), ThreadblockSwizzle, tile and stage count. Only the main loop is DefaultMma (dense).
#pragma once
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_coord.h"
namespace cutlass { namespace gemm { namespace kernel {
template <typename Mma_, typename Epilogue_, typename ThreadblockSwizzle_>
struct DenseGemmWithEpilogueVisitor {
  using Mma = Mma_; using Epilogue = Epilogue_; using ThreadblockSwizzle = ThreadblockSwizzle_;
  using FusionCallbacks = typename Epilogue::FusionCallbacks;
  using WarpCount = typename Mma::WarpCount;
  static int const kThreadCount = 32 * WarpCount::kCount;
  union SharedStorage { typename Mma::SharedStorage main_loop; typename Epilogue::SharedStorage epilogue; };
  struct Params {
    GemmCoord problem_size, grid_tiled_shape; int swizzle_log_tile = 0;
    typename Mma::IteratorA::Params params_A; typename Mma::IteratorA::TensorRef ref_A;
    typename Mma::IteratorB::Params params_B; typename Mma::IteratorB::TensorRef ref_B;
    typename FusionCallbacks::Params output_op;
    CUTLASS_HOST_DEVICE Params() {}
    CUTLASS_HOST_DEVICE Params(GemmCoord const& p, GemmCoord const& g, typename Mma::IteratorA::TensorRef a,
                               typename Mma::IteratorB::TensorRef b, typename FusionCallbacks::Arguments o)
      : problem_size(p), grid_tiled_shape(g), swizzle_log_tile(ThreadblockSwizzle().get_log_tile(g)),
        params_A(a.layout()), ref_A(a), params_B(b.layout()), ref_B(b),
        output_op(FusionCallbacks::to_underlying_arguments(p, o, nullptr)) {}
  };
  CUTLASS_DEVICE void operator()(Params const& params, SharedStorage& ss) {
    ThreadblockSwizzle sw;
    GemmCoord tb = sw.get_tile_offset(params.swizzle_log_tile);
    if (params.grid_tiled_shape.m() <= tb.m() || params.grid_tiled_shape.n() <= tb.n()) return;
    const int K = params.problem_size.k();
    MatrixCoord oA{tb.m() * Mma::Shape::kM, 0}, oB{0, tb.n() * Mma::Shape::kN};
    const int iters = (K + Mma::Shape::kK - 1) / Mma::Shape::kK;
    const int t = threadIdx.x, warp = canonical_warp_idx_sync(), lane = threadIdx.x % 32;
    typename Mma::IteratorA itA(params.params_A, params.ref_A.data(), {params.problem_size.m(), K}, t, oA);
    typename Mma::IteratorB itB(params.params_B, params.ref_B.data(), {K, params.problem_size.n()}, t, oB);
    Mma mma(ss.main_loop, t, warp, lane);
    typename Mma::FragmentC acc; acc.clear();
    if (iters > 0) mma(iters, acc, itA, itB, acc);
    Epilogue epi(params.output_op, ss.epilogue, t, warp, lane);
    epi(acc, tb, cute::make_shape(int32_t(params.problem_size.m()), int32_t(params.problem_size.n()), int32_t(1)), t);
  }
};
}}}
