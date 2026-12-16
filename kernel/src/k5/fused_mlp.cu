// fused_mlp.cu - transformer MLP block (fc1 + activation + fc2) on 2:4 sparse tensor cores, two GEMM kernels per block.
//   One source for every model, precision and GPU. Model sizes are run-time arguments; models differ only in build macros.
//
//   fc1: W1[M1,K1] (2:4 sparse) x X^T[K1,Np] -> H            + bias + GELU   (fused epilogue)
//   fc2: W2[M2,K2] (2:4 sparse) x H  [K2,Np] -> out[Np,M2]   + bias (+ residual), stored token-major
//   No separate GELU, transpose or input-copy kernel runs.
//
//   Model macros: MLP_CLASS, MLP_DATA (weight file prefix under data/allblk), N_PAD_MAX (upper bound on batch x tokens),
//                 MLP_M1, MLP_K1, MLP_M2, MLP_K2 (plugin defaults).
//   Tiles: TB1_M/N/K, WP1_M/N/K, ST1 (fc1 threadblock tile, warp tile, pipeline stages), TB2_*, WP2_*, ST2 (fc2),
//          SWZ1, SWZ2 (threadblock swizzle group). Defaults are defined below.
//
//   Build macros (FP16)
//     -DTRANSPOSED_EPI  : fc2 epilogue stores token-major through shared memory (no transpose kernel)
//     -DSCOUT_NOCOPY    : fc1 reads the input tensor directly as operand B (no per-call input copy)
//     -DNOPAD_N         : GEMM problem size N is the real row count; tile predication guards the last tile (no Pad node)
//     -DSWIZZLE         : XOR-swizzled shared-memory layout for the transposed store (no bank conflicts, no row padding)
//     -DFC2_SPLITK      : adds the fc2 split-K path (needs TRANSPOSED_EPI)
//     -DFC2_DIRECT      : direct fc2 epilogue (needs FC2_SPLITK)
//     -DH_TOKEN         : direct fc1 epilogue, H stored token-major (needs FC2_DIRECT, SCOUT_NOCOPY)
//     -DNO_EVT          : uses the Mma main loop directly without epilogue visitor trees; allows tile N = 32 (needs H_TOKEN, FC2_SPLITK)
//     -DFC1_GELU_AS     : erf GELU with the Abramowitz-Stegun 7.1.25 approximation; -DFC1_GELU_TANH3: tanh-approximation GELU
//     -DFC1_DENSE2      : fc1 main loop dense, same tile, swizzle and direct epilogue; weights are the unpacked 2:4 values (needs NO_EVT, H_TOKEN)
//     -DFC1_UNFUSED     : fc1 epilogue adds bias only, GELU runs as a separate in-place kernel on H (needs NO_EVT, H_TOKEN)
//     -DFC1_DTK=32      : K tile of the dense fc1 variant (with FC1_DENSE2)
//     -DFC1_GEGLU / -DFC1_SWIGLU : gated-MLP fc1 epilogue (GELU_tanh(gate) x up / SiLU(gate) x up), needs H_TOKEN
//     -DMLP_RESLN       : residual add + LayerNorm kernel before the MLP, residual added in the fc2 epilogue
//     -DMLP_LN1         : also computes the next block's LayerNorm; -DLN_WARP: one warp per row LayerNorm kernel
//     -DRES_PREFETCH    : reads the residual before the epilogue barrier
//     -DSHARED_BUF      : intermediate buffers H and Hin are shared by all blocks (memory at large batch)
//     -DMLOOP_OPT       : modified sparse main loop (mma_sparse_multistage_opt.h); MLOOP_CLD, MLOOP_CLD1, MLOOP_BNOPRED are its options
//     -DFC2_EPI_SMEM_MAX=bytes : the fc2 direct epilogue uses two rounds when the f32 tile exceeds this size
//     -DHLD_ALIGN=64    : row pitch of H is a multiple of 64 elements (128 B)
//     -DALLOC_UNUSED    : also allocates the unused xpad and Y buffers
//     -DLEGACY_BLOCK0   : block < 0 reads the block-0 weight files (otherwise the block attribute is required)
//     -DACC16           : fp16 accumulators (RTX 5090 builds); unrolls the accumulator-to-smem loops (also forced by -DEPI_UNROLL)
//     -DFC1_DENSE       : fc1 dense through the CUTLASS device GEMM (cannot be combined with SCOUT_NOCOPY)
//     -DFC2_REGDIRECT, -DFC1_ONLY, -DALIGNO=n, -DFC1_B_ROWMAJOR, -DPOISON, -DDN1_*, -DDW1_*, -DDST1, -DSPLITK_RES,
//     -DFC2_DIRECT_NOSWZ, -DFC2_EPI_R2FIX, -DSWZ1_H : experimental
//
//   Build macros (INT8, -DMLP_INT8; see the INT8 section at the end of the file)
//     -DFC1_DIRECT      : fc1 stores from registers without shared memory (W1 rows permuted)
//     -DI8_FC1_SMEM0    : minimal fc1 shared storage when FC1_DIRECT is on
//     -DI8_EPI16        : fc2 epilogue keeps f16(acc*s) in shared memory (half the size)
//     -DI8_RESPF=P      : fc2 loads P residual vectors ahead of the stores (needs I8_EPI16)
//     -DI8_FC2_DIRECT   : fc2 stores from registers without shared memory (W2 rows permuted; warp M 64 or 32)
//     -DI8_ERF          : erf GELU (A&S approximation) in fc1; default is tanh GELU
//     -DI8_F2IP         : float-to-int8 conversion emitted as packed F2IP
//     -DI8_GLU, -DI8_RMS: gated MLP (GeGLU) and RMSNorm (Gemma)
//     -DI8_LNW          : one warp per row LayerNorm + quantize kernel
//     -DI8_PROJ, -DI8_RADD, -DI8_FC2ONLY : attention projection, residual add and fc2-only variants
//     -DFC2_DENSE2, -DI8_TK2=64, -DDN_EPI_FIX : dense fc2 control variant, its K tile, and forced epilogue unrolling
//     -DI8_TEST         : standalone test main
//
//   Epilogue visitor tree constraint: the bias map and the output map must have the same kAccessWidth
//   (see pick_align_c below); a mismatch produces wrong values without any error.
#include "fused_mlp.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <type_traits>
#include <cuda_fp16.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_sparse_with_visitor.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination_gelu.h"
#include "cutlass/epilogue/warp/fragment_iterator_tensor_op.h"
#include "cutlass/gemm/threadblock/default_sparse_mma.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/host_reorder.h"
#include "cutlass/util/device_memory.h"
#ifdef FC2_SPLITK
#include "mma_sparse_multistage_opt.h"
#include "sparse_gemm_with_visitor_splitk.h"   // fc2 split-K kernel (sparse metadata offset per K slice)
#include "dense_gemm_with_visitor.h"
#endif
using namespace cute;
using half_t=cutlass::half_t;
#ifdef ACC16
using EAcc=half_t;
#else
using EAcc=float;
#endif
using EComp=float; using EOut=half_t;
using LA=cutlass::layout::RowMajor; using LC=cutlass::layout::RowMajor;
using OP=cutlass::gemm::GemmShape<16,8,32>;
// Separate threadblock swizzles for fc1 and fc2.
//   The CTA-to-tile order controls L2 locality and wave balance, and the two GEMMs behave in opposite ways:
//   fc1 has many M tiles (4096/128 = 32), so a larger group clusters the CTAs that share a B panel and improves L2 reuse;
//   fc2 has only 8 M tiles (1024/128), so a larger group only breaks the wave balance.
//   Defaults: SWZ1=8, SWZ2=1.
#ifndef N_PAD_MAX
#define N_PAD_MAX 512   // upper bound on rows = batch x tokens
#endif
#ifndef SWZ1
#define SWZ1 8      // fc1 has many M tiles: a larger group clusters the CTAs that share a B panel (better L2 reuse)
#endif
#ifndef SWZ2
#define SWZ2 1
#endif
#ifdef SWZ1_H
// TensorRT-style order: blockIdx.x = token (n) tile, blockIdx.y = weight (m) tile, no grouping.
//   Adapter that gives the CUTLASS GemmHorizontalThreadblockSwizzle placement through the get_tile_offset(int) interface used here.
struct SwzH : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1> {
  CUTLASS_HOST_DEVICE int get_log_tile(cutlass::gemm::GemmCoord) const { return 0; }
  CUTLASS_HOST_DEVICE dim3 get_grid_shape(cutlass::gemm::GemmCoord t) const { return dim3(t.n(), t.m(), t.k()); }
  CUTLASS_DEVICE static cutlass::gemm::GemmCoord get_tile_offset(int) {
    return cutlass::gemm::GemmCoord{cutlass::gemm::threadblock::RematerializeBlockIdxY(), cutlass::gemm::threadblock::RematerializeBlockIdxX(), cutlass::gemm::threadblock::RematerializeBlockIdxZ()}; }
};
using Swz1=SwzH;
#else
using Swz1=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SWZ1>;
#endif
using Swz2=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SWZ2>;
#ifndef ST1
#define ST1 3
#endif
#ifndef ST2
#define ST2 4
#endif
#ifndef TB1_K
#define TB1_K 64
#endif
#ifndef WP1_K
#define WP1_K 64
#endif
#ifndef TB2_K
#define TB2_K 64
#endif
#ifndef WP2_K
#define WP2_K 64
#endif
constexpr int Stages=3, AlignA=8, AlignB=8, EvtStages=1;
constexpr int AlignC=128/cutlass::sizeof_bits<EComp>::value;


#ifndef ALIGNO
#define ALIGNO (128/cutlass::sizeof_bits<EOut>::value)
#endif
constexpr int AlignO=ALIGNO;

// The thread map of the bias (VisitorColBroadcast) and the thread map of the output (VisitorAuxStore)
//   must have the same kAccessWidth. If they differ, the visitor tree silently produces wrong values,
//   independent of TileN itself (maps 16/16 or 8/8 are exact, 16/8 or 8/16 are wrong).
//
//   kAccessWidth = min( TileN/Align , min(32, 256/(Align*sizeof(E))) )
//     output map: E=half,  Align=AlignO=8   -> 8 for TileN=64, 16 for 128/256
//     bias map  : E=float, Align=AlignC     -> AlignC is chosen to match
//   With AlignC fixed at 4, only the bias map becomes 16 at TileN=64 and the two maps disagree.
CUTLASS_HOST_DEVICE constexpr int pick_align_c(int TileN){
  int wo = TileN/AlignO; if(wo>16) wo=16;                 // output map width
  const int cand[4]={4,8,2,16};
  for(int i=0;i<4;i++){
    int A=cand[i];
    int t=256/(A*(int)(cutlass::sizeof_bits<EComp>::value/8)); if(t>32) t=32;
    int w=TileN/A; if(w>t) w=t;                            // bias map width
    if(w==wo) return A;
  }
  return AlignC;
}

// -- sparse GEMM visitor-tree builder: bias (column broadcast) [+ GELU] -> store [M,N] row-major --
#ifdef FC1_GELU_TANH3
#include "gelu_fast.h"
#define FC1_GELU_OP GeluT3      // tanh-approximation GELU (experimental); default is erff
#elif defined(FC1_GELU_AS)
#include "gelu_fast.h"
#define FC1_GELU_OP GeluAS      // erf form used by the TensorRT fused kernel (A&S 7.1.25)
#else
#define FC1_GELU_OP cutlass::epilogue::thread::GELU
#endif
template<class TB,class WP,bool GELU,class LB,int NStage=Stages,class SWZT=Swz1>
struct SpB {
  using Accum=cutlass::epilogue::threadblock::VisitorAccFetch;
  using BiasTM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,WP,EComp,pick_align_c(TB::kN),EvtStages>;
  using Bias=cutlass::epilogue::threadblock::VisitorColBroadcast<BiasTM,EComp,cute::Stride<cute::_1,cute::_0,int64_t>>;
  using AddBias=cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus,EComp,EComp,cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTBias=cutlass::epilogue::threadblock::Sm80EVT<AddBias,Accum,Bias>;
  using GeluOp=cutlass::epilogue::threadblock::VisitorCompute<FC1_GELU_OP,EComp,EComp,cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTGelu=cutlass::epilogue::threadblock::Sm80EVT<GeluOp,EVTBias>;
  using AfterBias=typename cutlass::platform::conditional<GELU,EVTGelu,EVTBias>::type;
  using OutTM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,WP,EOut,AlignO,EvtStages>;
  // Guard: if the bias map and the output map have different kAccessWidth the visitor tree silently produces wrong values.
  //   pick_align_c() matches them in most cases, but not all:
  //   with TileN=64 and TB_M/WP_M=4, RowArrangement takes a different branch and no AlignC works.
  //   Such a configuration must fail to build.
  static_assert((int)BiasTM::Base::Detail::kAccessWidth == (int)OutTM::Base::Detail::kAccessWidth,
                "EVT thread map mismatch: bias(kAccessWidth) != output(kAccessWidth) -> silently wrong results. "
                "Change TileN / WarpShape (see FINDINGS 2.3).");
  using Output=cutlass::epilogue::threadblock::VisitorAuxStore<OutTM,EOut,cutlass::FloatRoundStyle::round_to_nearest,cute::Stride<int64_t,cute::_1,int64_t>>;
  using EVTOut=cutlass::epilogue::threadblock::Sm80EVT<Output,AfterBias>;
  using Gemm=cutlass::gemm::device::SparseGemmWithVisitor<half_t,LA,half_t,LB,EOut,LC,EAcc,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,WP,OP,EVTOut,SWZT,NStage,AlignA,AlignB,
      cutlass::arch::OpMultiplyAdd,EvtStages>;
  static typename EVTOut::Arguments margs(typename Bias::Arguments b, typename Output::Arguments o){
    if constexpr(GELU) return typename EVTOut::Arguments{ { { {}, b, {} }, {} }, o };
    else               return typename EVTOut::Arguments{ { {}, b, {} }, o };
  }
};
// -- tile configuration. Override at build time, e.g. -DTB1_N=256. --
//   TB1_N and SWZ1 must be chosen together. With TB1_N=128 the grid has more CTAs, and the CTAs that share an
//   A (weight) panel are spread out, which breaks L2 reuse; SWZ1=8 groups them again.
//   The two GEMMs are not independent: the fc1 tile changes the write order of the intermediate tensor H,
//   which changes how well the fc2 reads of H fit in L2.
#ifndef TB1_M
#define TB1_M 128
#endif
#ifndef TB1_N
#define TB1_N 128   // paired with SWZ1=8
#endif
#ifndef WP1_M
#define WP1_M 64
#endif
#ifndef WP1_N
#define WP1_N 64
#endif
#ifndef TB2_M
#define TB2_M 128
#endif
#ifndef TB2_N
#define TB2_N 128
#endif
#ifndef WP2_M
#define WP2_M 64
#endif
#ifndef WP2_N
#define WP2_N 64
#endif
using TBS1=cutlass::gemm::GemmShape<TB1_M,TB1_N,TB1_K>; using WPS1=cutlass::gemm::GemmShape<WP1_M,WP1_N,WP1_K>;
using TBS2=cutlass::gemm::GemmShape<TB2_M,TB2_N,TB2_K>; using WPS2=cutlass::gemm::GemmShape<WP2_M,WP2_N,WP2_K>;
// fc1 sparse(+GELU, B=Colmajor), fc2 sparse(bias, B=Rowmajor)
#ifdef FC1_B_ROWMAJOR
using LB1=cutlass::layout::RowMajor;
#else
using LB1=cutlass::layout::ColumnMajor;
#endif
using GB1=SpB<TBS1,WPS1,true, LB1,ST1,Swz1>;
#ifdef H_TOKEN
using LB2=cutlass::layout::ColumnMajor;     // H[Np,K]: fc2 operand B is M88
#else
using LB2=cutlass::layout::RowMajor;        // H[K,Np]: fc2 operand B is MT88
#endif
using GB2=SpB<TBS2,WPS2,false,LB2,ST2,Swz2>;

// ══════════════════════════════════════════════════════════════════════════
// TRANSPOSED_EPI: the fc2 epilogue stores token-major through shared memory,
//   so there is no global round trip of an intermediate Y[M2,N] and no transpose kernel.
// ══════════════════════════════════════════════════════════════════════════
template<class ThreadMap, class Element, cutlass::FloatRoundStyle RoundStyle,
         class StrideMNL, int TileM, int TileN, int PADT=8>
struct VisitorAuxStoreT {
  struct Arguments { Element* ptr_aux=nullptr; StrideMNL dAux={}; int total_M=0; int total_N=0; };
  using Params = Arguments;
  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& a, void*){ return a; }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&){ return 0; }

  static_assert(TileN % (128/cutlass::sizeof_bits<Element>::value)==0,
                "TileN must be a multiple of the store vector length");
  static int constexpr vec_bits = ThreadMap::kElementsPerAccess*cutlass::sizeof_bits<Element>::value;
  using VecType = cute::uint_bit_t<cute::min(128, vec_bits)>;
  static int constexpr VecLength = sizeof(VecType)/sizeof(Element);

#ifdef SWIZZLE
  // -- XOR swizzle: avoids bank conflicts without row padding --
  //   Problem: in the transposed read, consecutive threads (consecutive mv) hit addresses mv*V*SROW apart.
  //            SROW%8==0 makes this a multiple of 32 banks: a 32-way conflict at TileN=128.
  //   Fix: XOR the vector slot inside a row with (m/V). Moving whole vectors keeps 16 B alignment and
  //        spreads the banks. Without padding, shared memory is TileM*TileN.
  static int constexpr NV = TileN / VecLength;   // vector slots per row (must be a power of two)
  static_assert((NV & (NV-1))==0, "NV(=TileN/VecLength) must be power of two for XOR swizzle");
  CUTLASS_HOST_DEVICE static int smem_off(int m, int n){
    int vc = n / VecLength;
    int sc = vc ^ ((m / VecLength) % NV);
    return m * TileN + sc * VecLength + (n % VecLength);
  }
  struct SharedStorage { cutlass::AlignedArray<Element, TileM*TileN, 16> tile; };  // no padding needed
#else
  static int constexpr PAD=PADT, SROW=TileN+PAD;
  CUTLASS_HOST_DEVICE static int smem_off(int m, int n){ return m*SROW + n; }
  struct SharedStorage { cutlass::AlignedArray<Element, TileM*SROW, 16> tile; };
#endif

  CUTLASS_HOST_DEVICE VisitorAuxStoreT(){}
  CUTLASS_HOST_DEVICE VisitorAuxStoreT(Params const& p, SharedStorage const& s)
    : params_ptr(&p), smem_tile(const_cast<Element*>(s.tile.data())) {}
  Params const* params_ptr; Element* smem_tile;

  template <class RTensor,class CTensor,class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CUTLASS_DEVICE Callbacks(RTensor&& r,CTensor&& c,ProblemShape ps,Params const* p,
                             Element* sm,int m0,int n0,int tid)
      : tC_rAux(cute::forward<RTensor>(r)), tC_cAux(cute::forward<CTensor>(c)),
        problem_shape(ps), params_ptr(p), smem_tile(sm), tb_m0(m0), tb_n0(n0), thread_idx(tid) {}
    RTensor tC_rAux; CTensor tC_cAux; ProblemShape problem_shape;
    Params const* params_ptr; Element* smem_tile; int tb_m0,tb_n0,thread_idx;

    CUTLASS_DEVICE void begin_step(int){ cute::clear(tC_rAux); }

    template <class EA,class EI,int FS>
    CUTLASS_DEVICE auto visit(int,int,int,int frg_idx,
        cutlass::Array<EA,FS> const&, cutlass::Array<EI,FS> const& frg_input){
      using CI=cutlass::NumericArrayConverter<Element,EI,FS,RoundStyle>; CI ci{};
      cute::Tensor f = cute::recast<cutlass::Array<Element,FS>>(cute::coalesce(tC_rAux));
      f(frg_idx)=ci(frg_input); return frg_input; }

    // store 16 B vectors to shared memory instead of global (address = smem_off: padding or swizzle)
    CUTLASS_DEVICE void end_step(int step_idx){
      auto src=cute::filter(tC_rAux);
      auto crd=cute::filter(tC_cAux(cute::_,cute::_,cute::_,step_idx));
      CUTLASS_PRAGMA_UNROLL
      for(int i=0;i<cute::size(src);++i){
        auto c=crd(i); int ml=cute::get<0>(c)-tb_m0, nl=cute::get<1>(c)-tb_n0;
        if(ml>=0&&ml<TileM&&nl>=0&&nl+VecLength<=TileN)
          *reinterpret_cast<VecType*>(&smem_tile[VisitorAuxStoreT::smem_off(ml,nl)])=src(i); } }

    // read shared memory in the transposed direction and store 16 B to out[n*M+m]
    //   SWIZZLE: consecutive threads (consecutive mv) = consecutive m of the same n -> coalesced global writes, banks spread
    //   default: consecutive threads = different n -> uncoalesced global writes (shared memory is contiguous)
    CUTLASS_DEVICE void end_epilogue(){
      __syncthreads();
      const int M=params_ptr->total_M, Nreal=params_ptr->total_N;
      Element* __restrict__ out=params_ptr->ptr_aux;
      const int nth=blockDim.x*blockDim.y*blockDim.z;
      constexpr int MV=TileM/VecLength;         // m vectors per column
      const int units=TileN*MV;
      for(int idx=thread_idx; idx<units; idx+=nth){
#ifdef SWIZZLE
        int nl=idx/MV, mv=idx%MV;               // consecutive threads -> consecutive m of the same n (coalesced)
#else
        int nl=idx%TileN, mv=idx/TileN;         // consecutive threads -> different n (uncoalesced)
#endif
        int ml=mv*VecLength;
        int ng=tb_n0+nl, mg=tb_m0+ml;
        if(ng>=Nreal||mg>=M) continue;
        Element buf[VecLength];
        CUTLASS_PRAGMA_UNROLL
        for(int j=0;j<VecLength;++j) buf[j]=smem_tile[VisitorAuxStoreT::smem_off(ml+j,nl)];
        *reinterpret_cast<VecType*>(&out[(size_t)ng*M+mg])=*reinterpret_cast<VecType*>(buf); } }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord tb, int thread_idx, ProblemShape ps){
    cute::Tensor mAux=cute::make_tensor(cute::make_gmem_ptr(params_ptr->ptr_aux),ps,params_ptr->dAux);
    cute::Tensor g=cute::recast<VecType>(cute::group_modes<3,6>(ThreadMap::partition(mAux,thread_idx,tb)));
    cute::Tensor r=cute::make_tensor_like(cute::take<0,3>(g));
    cute::Tensor cA=cute::make_identity_tensor(mAux.shape());
    cute::Tensor c=cute::outer_partition(
        cute::group_modes<3,6>(ThreadMap::partition(cA,thread_idx,tb)),
        cute::Shape<cute::Int<VecLength>>{},(cute::_0{}));
    return Callbacks<decltype(r),decltype(c),ProblemShape>(
        cute::move(r),cute::move(c),ps,params_ptr,smem_tile,tb.m()*TileM,tb.n()*TileN,thread_idx); }
};

// fc2 builder (bias only, transposed store)
template<class TB,class WP,class LB,int NStage,class SWZT=Swz2,bool GELU=false>
struct SpBT {
  using Accum=cutlass::epilogue::threadblock::VisitorAccFetch;
  using BiasTM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,WP,EComp,pick_align_c(TB::kN),EvtStages>;
  using Bias=cutlass::epilogue::threadblock::VisitorColBroadcast<BiasTM,EComp,cute::Stride<cute::_1,cute::_0,int64_t>>;
  using AddBias=cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus,EComp,EComp,cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTBias=cutlass::epilogue::threadblock::Sm80EVT<AddBias,Accum,Bias>;
  using GeluOp=cutlass::epilogue::threadblock::VisitorCompute<cutlass::epilogue::thread::GELU,EComp,EComp,cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTGelu=cutlass::epilogue::threadblock::Sm80EVT<GeluOp,EVTBias>;
  using AfterBias=typename cutlass::platform::conditional<GELU,EVTGelu,EVTBias>::type;
  using OutTM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,WP,EOut,AlignO,EvtStages>;
  // Guard: if the bias map and the output map have different kAccessWidth the visitor tree silently produces wrong values.
  //   pick_align_c() matches them in most cases, but not all:
  //   with TileN=64 and TB_M/WP_M=4, RowArrangement takes a different branch and no AlignC works.
  //   Such a configuration must fail to build.
  static_assert((int)BiasTM::Base::Detail::kAccessWidth == (int)OutTM::Base::Detail::kAccessWidth,
                "EVT thread map mismatch: bias(kAccessWidth) != output(kAccessWidth) -> silently wrong results. "
                "Change TileN / WarpShape (see FINDINGS 2.3).");
  using Output=VisitorAuxStoreT<OutTM,EOut,cutlass::FloatRoundStyle::round_to_nearest,
                                cute::Stride<int64_t,cute::_1,int64_t>,TB::kM,TB::kN>;
  using EVTOut=cutlass::epilogue::threadblock::Sm80EVT<Output,AfterBias>;
  static typename EVTOut::Arguments margs(typename Bias::Arguments b, typename Output::Arguments o){
    if constexpr(GELU) return typename EVTOut::Arguments{ { { {}, b, {} }, {} }, o };
    else               return typename EVTOut::Arguments{ { {}, b, {} }, o }; }
  using Gemm=cutlass::gemm::device::SparseGemmWithVisitor<half_t,LA,half_t,LB,EOut,LC,EAcc,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,WP,OP,EVTOut,SWZT,NStage,AlignA,AlignB,
      cutlass::arch::OpMultiplyAdd,EvtStages>;
};
using GB2T=SpBT<TBS2,WPS2,LB2,ST2,Swz2,false>;
using GB1T=SpBT<TBS1,WPS1,cutlass::layout::ColumnMajor,ST1,Swz1,true>;
#ifdef FC1_ONLY
using GB1X=GB1T;     // fc1 is the final output -> transposed epilogue
#else
using GB1X=GB1;
#endif

// builder actually used for fc2
#ifdef TRANSPOSED_EPI
using GB2X=GB2T;
#else
using GB2X=GB2;
#endif

#ifdef FC2_SPLITK
// -- fc2 split-K --
//   When fc2 has fewer CTAs than SMs (small N), K is cut into s slices to fill the GPU. Each slice writes an fp32 partial sum
//   P[z][M2][Hld] without bias, and fc2_splitk_reduce writes sum_z P + bias -> fp16, transposed, to out[N,M2].
//   Metadata (E) and packed weights (A) use the same tiles, so they are shared with GB2X. S=1 is the plain path.
template<class TB,class WP,int NStage,class SWZT=Swz2>
struct SpBK {
  using Accum=cutlass::epilogue::threadblock::VisitorAccFetch;
  using OutTM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,WP,float,4,EvtStages>;
  using Output=cutlass::epilogue::threadblock::VisitorAuxStore<OutTM,float,cutlass::FloatRoundStyle::round_to_nearest,cute::Stride<int64_t,cute::_1,int64_t>>;
  using EVTOut=cutlass::epilogue::threadblock::Sm80EVT<Output,Accum>;
  using Gemm=cutlass::gemm::device::SparseGemmWithVisitor<half_t,LA,half_t,LB2,float,LC,EAcc,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,WP,OP,EVTOut,SWZT,NStage,AlignA,AlignB,
      cutlass::arch::OpMultiplyAdd,EvtStages>;
  using Kernel=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<
      typename Gemm::GemmKernel::Mma, typename Gemm::GemmKernel::Epilogue, SWZT>;
};
using GB2K=SpBK<TBS2,WPS2,ST2>;
// sum_z P[z][m][n] + bias[m] -> fp16 -> out[n][m]. Block = 32 (m) x 64 (n) tile, 256 threads.
template<int S>
__global__ void fc2_splitk_reduce(const float* __restrict__ P, int M2, int Np, int N,
                                  const float* __restrict__ bias, half_t* __restrict__ out){
  __shared__ float t[32][64+4];
  const int n0=blockIdx.x*64, m0=blockIdx.y*32, tid=threadIdx.x;
  const size_t zs=(size_t)M2*Np;
  { const int tx=tid%16, ty=tid/16;
    const int n=n0+tx*4;
    CUTLASS_PRAGMA_UNROLL
    for(int r=0;r<2;r++){
      const int ml=ty+r*16, m=m0+ml;
      float4 a=make_float4(0.f,0.f,0.f,0.f);
      if(m<M2 && n<Np){
        const float* q=P+(size_t)m*Np+n;
        float4 v[S];
        CUTLASS_PRAGMA_UNROLL
        for(int z=0;z<S;z++) v[z]=__ldg(reinterpret_cast<const float4*>(q+z*zs));
        CUTLASS_PRAGMA_UNROLL
        for(int z=0;z<S;z++){ a.x+=v[z].x; a.y+=v[z].y; a.z+=v[z].z; a.w+=v[z].w; }
        const float bb=bias[m]; a.x+=bb; a.y+=bb; a.z+=bb; a.w+=bb;
      }
      t[ml][tx*4+0]=a.x; t[ml][tx*4+1]=a.y; t[ml][tx*4+2]=a.z; t[ml][tx*4+3]=a.w;
    } }
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for(int r=0;r<4;r++){
    const int idx=tid+r*256, nl=idx/16, mp=(idx%16)*2;
    const int n=n0+nl, m=m0+mp;
    if(n<N && m+1<M2+1){
      half_t h0=half_t(t[mp][nl]), h1=half_t(t[mp+1][nl]);
      const size_t o=(size_t)n*M2+m;
      __half2 hv=__halves2half2(reinterpret_cast<__half&>(h0), reinterpret_cast<__half&>(h1));
      *reinterpret_cast<__half2*>(out+o)=hv;
    }
  }
}
template<int S> static void launch_reduce(const float* P,int M2,int Np,int N,const float* b,half_t* out,cudaStream_t st){
  dim3 g((Np+63)/64,(M2+31)/32); fc2_splitk_reduce<S><<<g,256,0,st>>>(P,M2,Np,N,b,out);
}
#ifdef SPLITK_RES
// Reduction that also adds the residual (MLP_RESLN + split-K). Same as fc2_splitk_reduce, with res added just before the store.
template<int S>
__global__ void fc2_splitk_reduce_res(const float* __restrict__ P, int M2, int Np, int N,
                                  const float* __restrict__ bias, const half_t* res, half_t* out){
  __shared__ float t[32][64+4];
  const int n0=blockIdx.x*64, m0=blockIdx.y*32, tid=threadIdx.x;
  const size_t zs=(size_t)M2*Np;
  { const int tx=tid%16, ty=tid/16;
    const int n=n0+tx*4;
    CUTLASS_PRAGMA_UNROLL
    for(int r=0;r<2;r++){
      const int ml=ty+r*16, m=m0+ml;
      float4 a=make_float4(0.f,0.f,0.f,0.f);
      if(m<M2 && n<Np){
        const float* q=P+(size_t)m*Np+n;
        float4 v[S];
        CUTLASS_PRAGMA_UNROLL
        for(int z=0;z<S;z++) v[z]=__ldg(reinterpret_cast<const float4*>(q+z*zs));
        CUTLASS_PRAGMA_UNROLL
        for(int z=0;z<S;z++){ a.x+=v[z].x; a.y+=v[z].y; a.z+=v[z].z; a.w+=v[z].w; }
        const float bb=bias[m]; a.x+=bb; a.y+=bb; a.z+=bb; a.w+=bb;
      }
      t[ml][tx*4+0]=a.x; t[ml][tx*4+1]=a.y; t[ml][tx*4+2]=a.z; t[ml][tx*4+3]=a.w;
    } }
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for(int r=0;r<4;r++){
    const int idx=tid+r*256, nl=idx/16, mp=(idx%16)*2;
    const int n=n0+nl, m=m0+mp;
    if(n<N && m+1<M2+1){
      const size_t o=(size_t)n*M2+m;
      // same order as the epilogue: (sum+bias) + float(res) -> fp16. res and out may be the same buffer (the same thread reads and writes).
      half_t h0=half_t(t[mp][nl]+float(res[o])), h1=half_t(t[mp+1][nl]+float(res[o+1]));
      __half2 hv=__halves2half2(reinterpret_cast<__half&>(h0), reinterpret_cast<__half&>(h1));
      *reinterpret_cast<__half2*>(out+o)=hv;
    }
  }
}
template<int S> static void launch_reduce_res(const float* P,int M2,int Np,int N,const float* b,const half_t* r,half_t* out,cudaStream_t st){
  dim3 g((Np+63)/64,(M2+31)/32); fc2_splitk_reduce_res<S><<<g,256,0,st>>>(P,M2,Np,N,b,r,out);
}
#endif
// Number of slices. FUSED_FC2_SPLITK unset = automatic: S=2 only when the wave ratio ceil(T*S/SM)/S drops by 20% or more.
//   =0/1 off, =2,3,4,6,8 forced (experimental).
static int envi(const char* k,int d){ const char* e=std::getenv(k); return (e&&*e)? std::atoi(e) : d; }
static int kFc2SplitKEnv(){ static const int v=envi("FUSED_FC2_SPLITK",-1); return v; }
static int num_sms(){ static const int v=[]{ int d=0,n=0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n,cudaDevAttrMultiProcessorCount,d); return n>0?n:1; }(); return v; }
static int fc2_split_slices(int M2,int N,int tileM,int tileN){
  const int e=kFc2SplitKEnv();
  if(e>=0) return e<2? 1 : e;
  const int T=((M2+tileM-1)/tileM)*((N+tileN-1)/tileN), sm=num_sms();
  auto waves=[&](int S){ return (double)((T*S+sm-1)/sm)/S; };
  return (waves(2) <= 0.8*waves(1)) ? 2 : 1;
}
#endif


// -- direct fc2 epilogue (-DFC2_DIRECT) --
//   Visitor tree: accumulators -> 8 rounds (row-order shared-memory round trip, 2 barriers each) -> f16 smem -> transposed store loop -> global.
//   Direct: accumulators are written once to shared memory as f32 in column order; after one barrier each thread reads 8 elements, adds bias, converts and stores.
//   Thread to element: round t, mma column j, element e -> m = warp_m*WM + t*8 + lane/4, n = warp_n*WN + j*8 + (lane%4)*2 + e.
// EPI_UNROLL: unrolls the accumulator-to-smem s loops (keeps fp16 accumulators in registers).
//   Enabled with ACC16, or forced with -DEPI_UNROLL.
template<int S,int N> struct K5U { template<class F> __device__ __forceinline__ static void run(F& f){ f(std::integral_constant<int,S>{}); K5U<S+1,N>::run(f);} };
template<int N> struct K5U<N,N> { template<class F> __device__ __forceinline__ static void run(F&){} };
template<int N,class F> __device__ __forceinline__ void k5_unroll(F f){ K5U<0,N>::run(f); }
#if defined(ACC16) || defined(EPI_UNROLL)
#define K5_EPI_UNROLL CUTLASS_PRAGMA_UNROLL
#else
#define K5_EPI_UNROLL
#endif
// Activation argument of the direct epilogue:
//   None   : +bias                       (fc2)
//   Gelu   : +bias -> GELU                          (fc1, ViT family)
//   SwiGlu : gate/up pair -> SiLU(g) x u            (fc1, LLaMA family, -DFC1_SWIGLU)
//   GeGlu  : gate/up pair -> GELU_tanh(g) x u       (fc1, Gemma family, -DFC1_GEGLU). Same weight layout as SwiGlu
//     The fc1 weight is one [2h, d] matrix. Rows are interleaved so that gate and up alternate in groups of SWIGLU_G rows
//     (gate[0:G], up[0:G], gate[G:2G], up[G:2G], ...). If tile M is a multiple of 2G, each pair lies in one tile.
//     Output H is [N, h] token-major (M/2 columns). fc2 (down projection) is unchanged. The INT8 version is I8Cfg::Epi at the end of the file (same row layout).
enum class Act { None, Gelu, SwiGlu, GeGlu };
#ifndef SWIGLU_G
#define SWIGLU_G 32
#endif
#ifndef MLP_K2   // GeGLU builds take the dimensions from plugin attributes instead of macros. KK of NE is used only by MLOOP_CLD
#define MLP_K2 0
#endif
#ifndef MLP_K1
#define MLP_K1 0
#endif
#ifdef FC2_DIRECT
template<class TB,class WP,class BaseEpi,Act ACT=Act::None>
struct Fc2DirectEpi {
  static constexpr bool GELU=(ACT==Act::Gelu);
  static constexpr int TM=TB::kM, TN=TB::kN, WM=WP::kM, WN=WP::kN, V=8, MV=TM/V;
  static constexpr int WCM=TM/WM, WCN=TN/WN, NTH=WCM*WCN*32;
#ifndef FC2_EPI_SMEM_MAX
#define FC2_EPI_SMEM_MAX (1<<30)
#endif
  // If the f32 tile exceeds FC2_EPI_SMEM_MAX, use 2 rounds along N (half of warp_n each), e.g. 256x128 within a 99 KB per-block limit.
  static constexpr int R0=(TM*TN*4>FC2_EPI_SMEM_MAX)?2:1, R=(WCN%R0==0)?R0:1, TNR=TN/R;
  static_assert((MV&(MV-1))==0 && NTH%MV==0, "each thread must own exactly one m vector so that bias is read once");
  using OutputOp=typename BaseEpi::OutputOp;
  using OutputTileIterator=typename BaseEpi::OutputTileIterator;
  struct FusionCallbacks {
    struct Arguments { half_t* out=nullptr; const float* bias=nullptr; int M=0; int N=0; const half_t* res=nullptr; };  // res: MLP_RESLN residual
    using Params=Arguments;
    template<class PS> CUTLASS_HOST_DEVICE static Params to_underlying_arguments(PS const&,Arguments const& a,void*){ return a; }
  };
  using Params=typename FusionCallbacks::Params;
  struct SharedStorage { cutlass::AlignedArray<float,TM*TNR,16> t; };
  // XOR the m vector slot with the column index so that the lanes of one STS do not hit the same bank.
  CUTLASS_DEVICE static int off(int m,int n){
#ifdef FC2_DIRECT_NOSWZ
    return n*TM+m;
#else
    return n*TM+(((m>>3)^((n>>1)&(MV-1)))<<3)+(m&7);
#endif
  }
  CUTLASS_DEVICE Fc2DirectEpi(Params const& p,SharedStorage& s,int,int warp_idx,int lane_idx)
    : params(&p), t(s.t.data()), warp(warp_idx%(WCM*WCN)), lane(lane_idx) {}
  template<class Acc,class PS>
  CUTLASS_DEVICE void operator()(Acc const& acc,cutlass::gemm::GemmCoord tb,PS const&,int thread_idx){
    using It=typename BaseEpi::AccumulatorFragmentIterator;
    It it(reinterpret_cast<typename It::AccumulatorTile const&>(acc));
    typename It::Fragment f;
    const int r0=(warp%WCM)*WM+lane/4, c0=(warp/WCM)*WN+(lane%4)*2;
    const int wr=(warp/WCM)/(WCN/R);   // round in which this warp writes to shared memory
    constexpr int OPC=WN/8;
    const int M=params->M, Nreal=params->N, m0=tb.m()*TM, n0=tb.n()*TN;
    const int mv=thread_idx%MV, mg=m0+mv*V; const bool ok=mg<M;
    float4 b0=make_float4(0.f,0.f,0.f,0.f), b1=b0;
    if(ok){ b0=*reinterpret_cast<const float4*>(params->bias+mg); b1=*reinterpret_cast<const float4*>(params->bias+mg+4); }
    half_t* __restrict__ out=params->out;
    using VecT=cute::uint_bit_t<128>;
    cutlass::NumericArrayConverter<half_t,float,8,cutlass::FloatRoundStyle::round_to_nearest> conv{};
    constexpr int steps=TNR*MV/NTH, nstep=NTH/MV;
#ifndef FC2_EPI_R2FIX
#define FC2_EPI_R2FIX 1
#endif
    // With R=2, sharing one accumulator iterator between the rounds through a dynamic s sends the whole accumulator to local memory.
    //   For R>1 a new iterator is created per round and the s loop is unrolled. The R=1 path is unchanged.
#ifdef FC2_REGDIRECT
    // -DFC2_REGDIRECT: FP16 fc2 without shared memory. W2 rows (packed and metadata) are permuted inside groups of 64 rows (stored row l = s*8+g is original channel g*8+s, same rule as INT8 FC1_DIRECT).
    //   Iterations s = 0..7 of a thread (g = lane/4) are consecutive channels c0g..c0g+7 -> 8 f16 values stored per token. Same arithmetic order: acc + bias -> + residual -> f16 (round to nearest).
    if constexpr(!GELU && ACT==Act::None && WM==64 && It::kIterations==8){
      float v[8][OPC*2];
      k5_unroll<8>([&](auto sc){ constexpr int s=decltype(sc)::value; It it3(reinterpret_cast<typename It::AccumulatorTile const&>(acc)); it3.load(f,s);
        CUTLASS_PRAGMA_UNROLL
        for(int e=0;e<OPC*2;++e) v[s][e]=float(EAcc(f[e])); });
      const int c0g=m0+(warp%WCM)*WM+(lane/4)*8;
      if(c0g>=M) return;
      const float4 bb0=*reinterpret_cast<const float4*>(params->bias+c0g), bb1=*reinterpret_cast<const float4*>(params->bias+c0g+4);
      const float bz[8]={bb0.x,bb0.y,bb0.z,bb0.w,bb1.x,bb1.y,bb1.z,bb1.w};
      constexpr int E=OPC*2, P=(E%4==0)?4:2;
      CUTLASS_PRAGMA_UNROLL
      for(int e0=0;e0<E;e0+=P){
        VecT rv[P];
        CUTLASS_PRAGMA_UNROLL
        for(int p=0;p<P;++p){ const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1);
#ifdef MLP_RESLN
          if(params->res && ng<Nreal) rv[p]=*reinterpret_cast<const VecT*>(params->res+(size_t)ng*M+c0g);
#endif
        }
        CUTLASS_PRAGMA_UNROLL
        for(int p=0;p<P;++p){
          const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1);
          if(ng<Nreal){
            cutlass::Array<float,8> a;
            CUTLASS_PRAGMA_UNROLL
            for(int q=0;q<8;++q) a[q]=v[q][e]+bz[q];
#ifdef MLP_RESLN
            if(params->res){ const half_t* rr=reinterpret_cast<const half_t*>(&rv[p]); for(int q=0;q<8;++q) a[q]+=float(rr[q]); }
#endif
            auto h=conv(a);
            *reinterpret_cast<VecT*>(out+(size_t)ng*M+c0g)=*reinterpret_cast<VecT const*>(&h);
          }
        }
      }
      return;
    }
#endif
    constexpr bool kFix=(R>1)&&FC2_EPI_R2FIX;
    CUTLASS_PRAGMA_UNROLL
    for(int r=0;r<R;++r){
      if(r) __syncthreads();
      if(kFix){
        if(wr==r){
          It it2(reinterpret_cast<typename It::AccumulatorTile const&>(acc));
          CUTLASS_PRAGMA_UNROLL
          for(int s=0;s<It::kIterations;++s,++it2){
            it2.load(f);
            const int m=r0+s*8;
            CUTLASS_PRAGMA_UNROLL
            for(int j=0;j<OPC;++j){
              const int n=c0-r*TNR+j*8;
              t[off(m,n)]=float(EAcc(f[j*2])); t[off(m,n+1)]=float(EAcc(f[j*2+1])); }
          }
        }
      } else
      if(wr==r){
        K5_EPI_UNROLL
        for(int s=0;s<It::kIterations;++s,++it){
          it.load(f);
          const int m=r0+s*8;
          CUTLASS_PRAGMA_UNROLL
          for(int j=0;j<OPC;++j){
            const int n=c0-r*TNR+j*8;
            t[off(m,n)]=float(EAcc(f[j*2])); t[off(m,n+1)]=float(EAcc(f[j*2+1])); }
        }
      }
#if defined(MLP_RESLN) && defined(RES_PREFETCH)
      // read the residual for this round before the barrier (the accumulators are already in shared memory)
      VecT rvp[steps];
      if constexpr(!GELU){ if(params->res && ok){ int nl_=thread_idx/MV;
        CUTLASS_PRAGMA_UNROLL
        for(int i=0;i<steps;++i,nl_+=nstep){ const int ng_=n0+r*TNR+nl_; if(ng_<Nreal) rvp[i]=*reinterpret_cast<const VecT*>(params->res+(size_t)ng_*M+mg); } } }
#endif
      __syncthreads();
      if constexpr(ACT==Act::SwiGlu || ACT==Act::GeGlu){ static_assert(R==1,"GLU uses one round"); swiglu_store(tb,thread_idx); return; }
      if(ok){
        int nl=thread_idx/MV;
        // Unrolling the GELU (fc1) path enlarges the kernel and slows fc1 at batch 1.
        //   Unrolling is only needed for the fc2 register array rvp[i], so the GELU path is not unrolled.
        #pragma unroll (GELU ? 1 : steps)
        for(int i=0;i<steps;++i,nl+=nstep){
          const int ng=n0+r*TNR+nl;
          if(ng>=Nreal) break;
          const float* q=t+off(mv*V,nl);
          const float4 a0=*reinterpret_cast<const float4*>(q), a1=*reinterpret_cast<const float4*>(q+4);
          cutlass::Array<float,8> a;
          a[0]=a0.x+b0.x; a[1]=a0.y+b0.y; a[2]=a0.z+b0.z; a[3]=a0.w+b0.w;
          a[4]=a1.x+b1.x; a[5]=a1.y+b1.y; a[6]=a1.z+b1.z; a[7]=a1.w+b1.w;
          if constexpr(GELU){ FC1_GELU_OP<cutlass::Array<float,8>> g{}; a=g(a); }
#ifdef MLP_RESLN
          if constexpr(!GELU){
            if(params->res){
#ifdef RES_PREFETCH
              const VecT rv=rvp[i];
#else
              const VecT rv=*reinterpret_cast<const VecT*>(params->res+(size_t)ng*M+mg);
#endif
              const half_t* rr=reinterpret_cast<const half_t*>(&rv);
              for(int e=0;e<8;++e) a[e]+=float(rr[e]);
            }
          }
#endif
          auto h=conv(a);
          *reinterpret_cast<VecT*>(out+(size_t)ng*M+mg)=*reinterpret_cast<VecT const*>(&h);
        }
      }
    }
  }
  // SwiGLU / GeGLU: for each output m vector of the tile (TM/16 of them), read gate row lg and up row lg+G from shared memory and write act(g+bg) x (u+bu).
  //   act = SiLU (SwiGlu) or tanh-approximation GELU (GeGlu, same as PyTorch gelu(approximate="tanh")).
  //   params->M = 2h (weight rows), output columns = h. bias has 2h entries in the interleaved row order (0 for LLaMA).
  CUTLASS_DEVICE void swiglu_store(cutlass::gemm::GemmCoord tb,int thread_idx){
    constexpr int G=SWIGLU_G, MVO=MV/2;
    static_assert(G%V==0 && TM%(2*G)==0, "SwiGLU: tile M must be a multiple of 2*SWIGLU_G so that each gate/up pair lies in one tile");
    const int M=params->M, Mo=M/2, Nreal=params->N, m0=tb.m()*TM, n0=tb.n()*TN;
    using VecT=cute::uint_bit_t<128>;
    cutlass::NumericArrayConverter<half_t,float,8,cutlass::FloatRoundStyle::round_to_nearest> conv{};
    half_t* __restrict__ out=params->out;
    for(int idx=thread_idx; idx<MVO*TN; idx+=NTH){
      const int o=idx%MVO, nl=idx/MVO, ng=n0+nl;
      const int lg=(o*V/G)*2*G+(o*V)%G, lu=lg+G;          // gate and up rows inside the tile
      const int og=m0/2+o*V;                               // output column (h axis)
      if(ng>=Nreal || m0+lu>=M) continue;
      const float* qg=t+off(lg,nl); const float* qu=t+off(lu,nl);
      const float* bg=params->bias+m0+lg; const float* bu=params->bias+m0+lu;
      cutlass::Array<float,8> a;
      CUTLASS_PRAGMA_UNROLL
      for(int e=0;e<8;++e){ const float g=qg[e]+bg[e], u=qu[e]+bu[e];
        if constexpr(ACT==Act::GeGlu) a[e]=0.5f*g*(1.f+tanhf(0.7978845608f*(g+0.044715f*g*g*g)))*u;
        else a[e]=g/(1.f+__expf(-g))*u; }
      auto h=conv(a);
      *reinterpret_cast<VecT*>(out+(size_t)ng*Mo+og)=*reinterpret_cast<VecT const*>(&h);
    }
  }
  Params const* params; float* t; int warp,lane;
};
#if defined(FC1_SWIGLU) || defined(FC1_GEGLU)
#ifndef H_TOKEN
#error "FC1_SWIGLU / FC1_GEGLU require H_TOKEN (direct fc1 epilogue)"
#endif
#ifdef FC1_GEGLU
constexpr Act FC1_ACT=Act::GeGlu;
#else
constexpr Act FC1_ACT=Act::SwiGlu;
#endif
#else
constexpr Act FC1_ACT=Act::Gelu;
#endif
#ifdef NO_EVT
// Path without epilogue visitor trees and SparseGemmWithVisitor (-DNO_EVT, needs H_TOKEN and FC2_SPLITK).
//   The visitor-tree output map rejects warp N=16. Using only Mma and the accumulator fragment iterator allows tile N=32.
// Precision argument: FP16 and INT8 share the same main-loop template. Only the element type, accumulator type, mma instruction shape and alignment differ.
struct PrecF16 { using E=half_t; using Acc=EAcc; using Inst=OP; using MathOp=cutlass::arch::OpMultiplyAdd; static constexpr int kAlignA=AlignA, kAlignB=AlignB, kTileK=64; };
struct PrecI8  { using E=int8_t; using Acc=int32_t; using Inst=cutlass::gemm::GemmShape<16,8,64>; using MathOp=cutlass::arch::OpMultiplyAddSaturate; static constexpr int kAlignA=16, kAlignB=16, kTileK=128; };
template<class TB,class WP,class LB,int ST,int KK=0,bool BNP=false,class PR=PrecF16>
struct NE {
  using Mma0=typename cutlass::gemm::threadblock::DefaultSparseMma<typename PR::E,LA,PR::kAlignA,typename PR::E,LB,PR::kAlignB,typename PR::Acc,LC,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,WP,typename PR::Inst,ST,typename PR::MathOp>::ThreadblockMma;
#ifdef MLOOP_OPT   // modified main loop (mma_sparse_multistage_opt.h)
#ifdef MLOOP_CLD   // A ld = K/2 (packed), B ld = K (ColumnMajor). Checked at run time.
  using Mma=typename cutlass::gemm::threadblock::ToSparseMmaOpt<Mma0,KK/2,KK,BNP>::type;
#else
  using Mma=typename cutlass::gemm::threadblock::ToSparseMmaOpt<Mma0>::type;
#endif
#else
  using Mma=Mma0;
#endif
  using WM=typename Mma::Operator;
  using AccumulatorFragmentIterator=cutlass::epilogue::warp::FragmentIteratorTensorOp<typename WM::Shape,
      typename WM::Policy::Operator::Shape,typename WM::Policy::Operator::ElementC,typename WM::Policy::Operator::FragmentC,LC>;
  struct OutputOp {};
  struct OutputTileIterator { struct Params{}; struct TensorRef{}; static const int kElementsPerAccess=4; };
};
// split-K partial sums: accumulators are written directly to P[z][m][n] as f32. fc2_splitk_reduce does the sum and bias.
template<class TB,class WP,class BaseEpi>
struct Fc2PartEpi {
  static constexpr int TM=TB::kM, TN=TB::kN, WM=WP::kM, WN=WP::kN, WCM=TM/WM, WCN=TN/WN;
  using OutputOp=typename BaseEpi::OutputOp; using OutputTileIterator=typename BaseEpi::OutputTileIterator;
  struct FusionCallbacks {
    struct Arguments { float* P=nullptr; int M=0; int Ld=0; int N=0; };
    using Params=Arguments;
    template<class PS> CUTLASS_HOST_DEVICE static Params to_underlying_arguments(PS const&,Arguments const& a,void*){ return a; }
  };
  using Params=typename FusionCallbacks::Params;
  struct SharedStorage { char x[16]; };
  CUTLASS_DEVICE Fc2PartEpi(Params const& p,SharedStorage&,int,int warp_idx,int lane_idx):params(&p),warp(warp_idx%(WCM*WCN)),lane(lane_idx){}
  template<class Acc,class PS>
  CUTLASS_DEVICE void operator()(Acc const& acc,cutlass::gemm::GemmCoord tb,PS const&,int){
    using It=typename BaseEpi::AccumulatorFragmentIterator;
    It it(reinterpret_cast<typename It::AccumulatorTile const&>(acc));
    typename It::Fragment f;
    const int M=params->M, Ld=params->Ld, Nr=params->N, m0=tb.m()*TM+(warp%WCM)*WM+lane/4, n0=tb.n()*TN+(warp/WCM)*WN+(lane%4)*2;
    float* base=params->P+(size_t)tb.k()*M*Ld;
    K5_EPI_UNROLL
    for(int s=0;s<It::kIterations;++s,++it){
      it.load(f);
      const int m=m0+s*8;
      if(m>=M) continue;
      CUTLASS_PRAGMA_UNROLL
      for(int j=0;j<WN/8;++j){
        const int n=n0+j*8;
        if(n<Nr){ float* q=base+(size_t)m*Ld+n; q[0]=float(EAcc(f[j*2])); q[1]=float(EAcc(f[j*2+1])); } }
    }
  }
  Params const* params; int warp,lane;
};
#ifdef MLOOP_CLD1   // fc1 input is the TensorRT buffer, so B predicates cannot be dropped and CLD brings no gain. Off by default.
using N1=NE<TBS1,WPS1,cutlass::layout::ColumnMajor,ST1,MLP_K1>;
#else
using N1=NE<TBS1,WPS1,cutlass::layout::ColumnMajor,ST1>;
#endif
#ifdef MLOOP_BNOPRED   // skip fc2 B (H) predicates. H has N_PAD rows, so reading up to a tile multiple stays inside the buffer (checked at run time).
using N2=NE<TBS2,WPS2,LB2,ST2,MLP_K2,true>;
#else
using N2=NE<TBS2,WPS2,LB2,ST2,MLP_K2>;
#endif
using EpiD=Fc2DirectEpi<TBS2,WPS2,N2>;
using KD=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<typename N2::Mma,EpiD,Swz2>;
#ifdef FC1_UNFUSED
constexpr Act kFc1Gelu=Act::None;
#else
constexpr Act kFc1Gelu=FC1_ACT;
#endif
#ifdef FC1_DENSE2
// dense fc1: same TB, WP and stages as sparse; only the instruction shape is 16x8x16 (dense mma.sync)
struct N1D {
  using Mma=typename cutlass::gemm::threadblock::DefaultMma<half_t,LA,AlignA,half_t,cutlass::layout::ColumnMajor,AlignB,EAcc,LC,
#ifdef FC1_DTK   // K tile of the dense variant (K 32 reduces shared memory, as in TensorRT dense fc1)
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,cutlass::gemm::GemmShape<TBS1::kM,TBS1::kN,FC1_DTK>,cutlass::gemm::GemmShape<WPS1::kM,WPS1::kN,FC1_DTK>,cutlass::gemm::GemmShape<16,8,16>,ST1,cutlass::arch::OpMultiplyAdd>::ThreadblockMma;
#else
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TBS1,WPS1,cutlass::gemm::GemmShape<16,8,16>,ST1,cutlass::arch::OpMultiplyAdd>::ThreadblockMma;
#endif
  using WM=typename Mma::Operator;
  using AccumulatorFragmentIterator=cutlass::epilogue::warp::FragmentIteratorTensorOp<typename WM::Shape,
      typename WM::Policy::Operator::Shape,typename WM::Policy::Operator::ElementC,typename WM::Policy::Operator::FragmentC,LC>;
  struct OutputOp {};
  struct OutputTileIterator { struct Params{}; struct TensorRef{}; static const int kElementsPerAccess=4; };
};
using EpiD1=Fc2DirectEpi<TBS1,WPS1,N1D,kFc1Gelu>;
using KD1=cutlass::gemm::kernel::DenseGemmWithEpilogueVisitor<typename N1D::Mma,EpiD1,Swz1>;
#else
using EpiD1=Fc2DirectEpi<TBS1,WPS1,N1,kFc1Gelu>;
using KD1=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<typename N1::Mma,EpiD1,Swz1>;
#endif
using EpiP=Fc2PartEpi<TBS2,WPS2,N2>;
using KP=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<typename N2::Mma,EpiP,Swz2>;
#else
using EpiD=Fc2DirectEpi<TBS2,WPS2,typename GB2X::Gemm::GemmKernel::Epilogue>;
using KD=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<typename GB2X::Gemm::GemmKernel::Mma,EpiD,Swz2>;
#ifdef H_TOKEN
static_assert(TB1_M<=128, "fc1 M tile 256 with H_TOKEN is not supported");
// fc1 also uses the direct epilogue. H is stored token-major [Np,K] (as TensorRT does) and fc2 reads it as ColumnMajor (M88).
using EpiD1=Fc2DirectEpi<TBS1,WPS1,typename GB1X::Gemm::GemmKernel::Epilogue,FC1_ACT>;
using KD1=cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<typename GB1X::Gemm::GemmKernel::Mma,EpiD1,Swz1>;
#endif
#endif
#endif
#ifdef NO_EVT
using GK1=KD1; using GK2=KD;
#else
using GK1=typename GB1X::Gemm::GemmKernel; using GK2=typename GB2X::Gemm::GemmKernel;
#endif

#ifndef MLP_INT8   // -- from here to #else: FP16 host code and helper kernels. INT8 is the #else section at the end of the file --
#ifndef DN1_M
#define DN1_M 128
#endif
#ifndef DN1_N
#define DN1_N 256
#endif
#ifndef DN1_K
#define DN1_K 32
#endif
#ifndef DW1_M
#define DW1_M 64
#endif
#ifndef DW1_N
#define DW1_N 64
#endif
#ifndef DW1_K
#define DW1_K 32
#endif
#ifndef DST1
#define DST1 3
#endif
#ifdef FC1_DENSE
using EpiD=cutlass::epilogue::thread::LinearCombinationGELU<EOut,AlignO,EAcc,EComp>;
using DnGemm1=cutlass::gemm::device::Gemm<half_t,LA,half_t,cutlass::layout::ColumnMajor,EOut,LC,EAcc,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<DN1_M,DN1_N,DN1_K>,cutlass::gemm::GemmShape<DW1_M,DW1_N,DW1_K>,cutlass::gemm::GemmShape<16,8,16>,
    EpiD,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,DST1>;
#endif

#ifdef FC1_UNFUSED
__global__ void gelu_as_inplace(half_t* __restrict__ h, size_t n8){
  using VecT=cute::uint_bit_t<128>;
  cutlass::NumericArrayConverter<float,half_t,8> up; cutlass::NumericArrayConverter<half_t,float,8,cutlass::FloatRoundStyle::round_to_nearest> dn;
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n8;i+=(size_t)gridDim.x*blockDim.x){
    cutlass::Array<half_t,8> v; *reinterpret_cast<VecT*>(&v)=reinterpret_cast<const VecT*>(h)[i];
    FC1_GELU_OP<cutlass::Array<float,8>> g{}; auto o=dn(g(up(v)));
    reinterpret_cast<VecT*>(h)[i]=*reinterpret_cast<VecT const*>(&o); }
}
#endif
#define TT 32
__global__ void transpose_vec(const __half* in, __half* out, int M, int N, int Np){
  __shared__ __half t[TT][TT+2]; int m0=blockIdx.y*TT,n0=blockIdx.x*TT,tx=threadIdx.x,ty=threadIdx.y;
  int m=m0+ty,n=n0+tx*2;
  if(m<M){ if(n+1<Np){__half2 h=*(const __half2*)&in[(size_t)m*Np+n]; t[tx*2][ty]=h.x; t[tx*2+1][ty]=h.y;}
           else{ t[tx*2][ty]=(n<Np)?in[(size_t)m*Np+n]:__half(0); t[tx*2+1][ty]=(n+1<Np)?in[(size_t)m*Np+n+1]:__half(0);} }
  __syncthreads();
  int no=n0+ty,mo=m0+tx*2;
  if(no<N&&mo<M){ __half2 h; h.x=t[ty][tx*2]; h.y=t[ty][tx*2+1];
    if(mo+1<M)*(__half2*)&out[(size_t)no*M+mo]=h; else out[(size_t)no*M+mo]=h.x; }
}

static std::vector<char> rb(const char* p,size_t bytes){ FILE* f=fopen(p,"rb"); if(!f){printf("open fail %s\n",p);exit(1);}
  std::vector<char> v(bytes); size_t n=fread(v.data(),1,bytes,f); fclose(f); if(n!=bytes){printf("size mismatch %s\n",p);exit(1);} return v; }

#ifdef SHARED_BUF
// The intermediate buffers H (M1 x N_PAD) and Hin (K1 x N_PAD) are shared by all blocks (plugin instances) through one static pool in the .so.
//   Blocks run one after another on a stream and H, Hin are used only inside a block. This avoids one buffer per block at large batch.
//   A larger request allocates a new buffer and the old one is kept (blocks initialized earlier hold its address).
template<int TAG> struct SBuf { half_t* p=nullptr; half_t* get() const { return p; }
  void reset(size_t n){ static half_t* gp=nullptr; static size_t gn=0; if(n>gn){ void* q=nullptr; if(cudaMalloc(&q,n*sizeof(half_t))==cudaSuccess){ gp=(half_t*)q; gn=n; } } p=gp; } };
#endif
struct MLP_CLASS::Impl {
  int M1,K1,M2,K2; static constexpr int N_PAD=N_PAD_MAX;   // upper bound on rows; over-allocation wastes GPU memory in every block
#ifndef FC1_ONLY
  // fc2 sparse
  cutlass::HostTensor<half_t,LA> A2; cutlass::HostTensor<typename GK2::ElementE, typename GK2::LayoutE> E2;
  cutlass::device_memory::allocation<float> b2d;
#ifndef NO_EVT
  typename GB2X::Gemm op2; cutlass::device_memory::allocation<uint8_t> ws2;
#endif
#endif
#ifdef FC1_DENSE
  cutlass::HostTensor<half_t,LA> W1; cutlass::HostTensor<EOut,LC> b1mat; DnGemm1 op1; cutlass::device_memory::allocation<uint8_t> ws1;
#elif defined(FC1_DENSE2)
  cutlass::HostTensor<half_t,LA> W1d; cutlass::device_memory::allocation<float> b1d;
#else
  cutlass::HostTensor<half_t,LA> A1; cutlass::HostTensor<typename GK1::ElementE, typename GK1::LayoutE> E1;
  cutlass::device_memory::allocation<float> b1d;
#ifndef NO_EVT
  typename GB1X::Gemm op1; cutlass::device_memory::allocation<uint8_t> ws1;
#endif
#endif
#ifdef SHARED_BUF
  SBuf<0> H; cutlass::device_memory::allocation<half_t> xpad, Y;
#else
  cutlass::device_memory::allocation<half_t> xpad, H, Y;
#endif
#ifdef FC2_SPLITK
  cutlass::device_memory::allocation<float> P2;   // fc2 split-K partial sums [S][M2][Hld]
  bool k_smem_set=false;
#endif
  int last_Np=-1, last_Ngemm=-1;
  const void* res=nullptr;   // MLP_RESLN: residual added in the fc2 epilogue (set by run2)
#ifdef MLP_RESLN
#ifdef SHARED_BUF
  SBuf<1> Hin;
#else
  cutlass::device_memory::allocation<half_t> Hin;
#endif
  cutlass::device_memory::allocation<float> lng, lnb; float eps=1e-6f;
#endif
#ifdef MLP_LN1
  cutlass::device_memory::allocation<float> l1g, l1b; float eps1=1e-6f;
#endif
  void* last_out=nullptr; const void* last_in=nullptr;   // TRANSPOSED_EPI: fc2 writes to out_dev directly, so pointer changes must be detected
};

// block>=0 -> data/allblk/<prefix>_b{NN}_*  |  block<0 -> block-0 files
namespace {
struct WPaths {
  std::string fc1_pk, fc1_mt, fc1_b, fc2_pk, fc2_mt, fc2_b, fc1_w;
  WPaths(int blk){
#ifndef LEGACY_BLOCK0
    if(blk<0){ printf("fused_mlp: the block attribute is required (>=0).\n"); exit(1); }
#endif
    if(blk>=0){
      char t[64]; snprintf(t,sizeof(t),"data/allblk/" MLP_DATA "_b%02d",blk); std::string p(t);
      fc1_pk=p+"_fc1_packed.bin"; fc1_mt=p+"_fc1_meta.bin"; fc1_b=p+"_fc1_bias.bin";
      fc2_pk=p+"_fc2_packed.bin"; fc2_mt=p+"_fc2_meta.bin"; fc2_b=p+"_fc2_bias.bin";
      fc1_w =p+"_fc1_dense.bin";   // the dense variant is not available in all-block mode
    } else {
      fc1_pk="data/vitL_A_packed.bin"; fc1_mt="data/vitL_E_meta_rm.bin"; fc1_b="data/vitL_bias.bin";
      fc2_pk="data/vitL_fc2_A_packed.bin"; fc2_mt="data/vitL_fc2_E_meta_rm.bin"; fc2_b="data/vitL_fc2_bias.bin";
      fc1_w ="data/vitL_fc1_dense.bin";
    }
  }
};
}

MLP_CLASS::MLP_CLASS(int M1,int K1,int M2,int K2,int block){
  impl_=new Impl(); auto& I=*impl_; I.M1=M1;I.K1=K1;I.M2=M2;I.K2=K2;
  const WPaths P(block);
  // -- load fc2 sparse weights --
#ifndef FC1_ONLY
  { using G=GK2; using EE=typename G::ElementE; using LRO=typename G::LayoutE;
    int Kc=K2/G::kSparse, Ke=K2/G::kSparse/G::kElementsPerElementE;
    I.A2.reset({M2,Kc}); I.E2.reset({M2,Ke}); cutlass::HostTensor<EE,cutlass::layout::RowMajor> Erm({M2,Ke});
    { auto v=rb(P.fc2_pk.c_str(),(size_t)M2*Kc*2); memcpy(I.A2.host_data(),v.data(),v.size()); }
    { auto v=rb(P.fc2_mt.c_str(),(size_t)M2*Ke*sizeof(EE)); memcpy(Erm.host_data(),v.data(),v.size()); }
#ifdef FC2_REGDIRECT   // fc2 row permutation (packed and metadata in the same order). 2:4 is along K, so permuting rows keeps it
    { std::vector<half_t> pa(I.A2.host_data(),I.A2.host_data()+(size_t)M2*Kc); std::vector<EE> pe(Erm.host_data(),Erm.host_data()+(size_t)M2*Ke);
      for(int r=0;r<M2;r++){ const int b=r/64*64, l=r%64, src=b+(l%8)*8+l/8;
        memcpy(I.A2.host_data()+(size_t)r*Kc,pa.data()+(size_t)src*Kc,Kc*sizeof(half_t)); memcpy(Erm.host_data()+(size_t)r*Ke,pe.data()+(size_t)src*Ke,Ke*sizeof(EE)); } }
#endif
    cutlass::reorder_meta(I.E2.host_ref(),Erm.host_ref(),cutlass::gemm::GemmCoord{M2,Impl::N_PAD,Ke});
    I.A2.sync_device(); I.E2.sync_device(); }
  { auto v=rb(P.fc2_b.c_str(),(size_t)M2*2); auto*h=(EOut*)v.data(); std::vector<float> f(M2); for(int i=0;i<M2;i++)f[i]=float(h[i]);
    I.b2d.reset(M2); cudaMemcpy(I.b2d.get(),f.data(),sizeof(float)*M2,cudaMemcpyHostToDevice); }
#endif
#ifdef FC1_DENSE
  I.W1=cutlass::HostTensor<half_t,LA>({M1,K1});
  I.b1mat=cutlass::HostTensor<EOut,LC>({M1,Impl::N_PAD});
  { auto v=rb(P.fc1_w.c_str(),(size_t)M1*K1*2); memcpy(I.W1.host_data(),v.data(),v.size()); }
  { auto v=rb(P.fc1_b.c_str(),(size_t)M1*2); auto*b=(EOut*)v.data(); for(int m=0;m<M1;m++)for(int n=0;n<Impl::N_PAD;n++) I.b1mat.host_data()[(size_t)m*Impl::N_PAD+n]=b[m]; }
  I.W1.sync_device(); I.b1mat.sync_device();
#elif defined(FC1_DENSE2)
  { I.W1d.reset({M1,K1}); auto pk=rb(P.fc1_pk.c_str(),(size_t)M1*K1); auto mt=rb(P.fc1_mt.c_str(),(size_t)M1*(K1/16)*2);
    const uint16_t* p=(const uint16_t*)pk.data(); const uint16_t* me=(const uint16_t*)mt.data(); uint16_t* w=(uint16_t*)I.W1d.host_data();
    memset(w,0,(size_t)M1*K1*2);
    for(int m=0;m<M1;m++) for(int g=0;g<K1/4;g++){ int nib=(me[(size_t)m*(K1/16)+g/4]>>((g%4)*4))&15;
      w[(size_t)m*K1+g*4+(nib&3)]=p[(size_t)m*(K1/2)+g*2]; w[(size_t)m*K1+g*4+((nib>>2)&3)]=p[(size_t)m*(K1/2)+g*2+1]; }
    I.W1d.sync_device(); }
  { auto v=rb(P.fc1_b.c_str(),(size_t)M1*2); auto*h=(EOut*)v.data(); std::vector<float> f(M1); for(int i=0;i<M1;i++)f[i]=float(h[i]);
    I.b1d.reset(M1); cudaMemcpy(I.b1d.get(),f.data(),sizeof(float)*M1,cudaMemcpyHostToDevice); }
#else
  { using G=GK1; using EE=typename G::ElementE; using LRO=typename G::LayoutE;
    int Kc=K1/G::kSparse, Ke=K1/G::kSparse/G::kElementsPerElementE;
    I.A1.reset({M1,Kc}); I.E1.reset({M1,Ke}); cutlass::HostTensor<EE,cutlass::layout::RowMajor> Erm({M1,Ke});
    { auto v=rb(P.fc1_pk.c_str(),(size_t)M1*Kc*2); memcpy(I.A1.host_data(),v.data(),v.size()); }
    { auto v=rb(P.fc1_mt.c_str(),(size_t)M1*Ke*sizeof(EE)); memcpy(Erm.host_data(),v.data(),v.size()); }
    cutlass::reorder_meta(I.E1.host_ref(),Erm.host_ref(),cutlass::gemm::GemmCoord{M1,Impl::N_PAD,Ke});
    I.A1.sync_device(); I.E1.sync_device(); }
  { auto v=rb(P.fc1_b.c_str(),(size_t)M1*2); auto*h=(EOut*)v.data(); std::vector<float> f(M1); for(int i=0;i<M1;i++)f[i]=float(h[i]);
    I.b1d.reset(M1); cudaMemcpy(I.b1d.get(),f.data(),sizeof(float)*M1,cudaMemcpyHostToDevice); }
#endif
#if defined(ALLOC_UNUSED) || !defined(SCOUT_NOCOPY) || defined(FC1_DENSE) || defined(POISON)
  I.xpad.reset((size_t)K1*Impl::N_PAD); cudaMemset(I.xpad.get(),0,sizeof(half_t)*K1*Impl::N_PAD);
#endif
#ifndef FC1_ONLY
  I.H.reset((size_t)M1*Impl::N_PAD);
#if defined(ALLOC_UNUSED) || !defined(TRANSPOSED_EPI)
  I.Y.reset((size_t)M2*Impl::N_PAD);
#endif
#endif
#ifdef MLP_RESLN
  { char t[64]; snprintf(t,sizeof(t),"data/allblk/" MLP_DATA "_b%02d",block); std::string p(t);
    auto w=rb((p+"_ln2_w.bin").c_str(),(size_t)K1*2), bb=rb((p+"_ln2_b.bin").c_str(),(size_t)K1*2), ep=rb((p+"_ln2_eps.bin").c_str(),4);
    std::vector<float> fw(K1),fb(K1); auto*hw=(EOut*)w.data(); auto*hb=(EOut*)bb.data(); for(int i=0;i<K1;i++){fw[i]=float(hw[i]);fb[i]=float(hb[i]);}
    memcpy(&I.eps,ep.data(),4);
    I.lng.reset(K1); I.lnb.reset(K1); cudaMemcpy(I.lng.get(),fw.data(),4*K1,cudaMemcpyHostToDevice); cudaMemcpy(I.lnb.get(),fb.data(),4*K1,cudaMemcpyHostToDevice);
    I.Hin.reset((size_t)K1*Impl::N_PAD); }
#endif
#ifdef MLP_LN1
  { char t[64]; snprintf(t,sizeof(t),"data/allblk/" MLP_DATA "_b%02d",block); std::string p(t);
    auto w=rb((p+"_ln1n_w.bin").c_str(),(size_t)K1*2), bb=rb((p+"_ln1n_b.bin").c_str(),(size_t)K1*2), ep=rb((p+"_ln1n_eps.bin").c_str(),4);
    std::vector<float> fw(K1),fb(K1); auto*hw=(EOut*)w.data(); auto*hb=(EOut*)bb.data(); for(int i=0;i<K1;i++){fw[i]=float(hw[i]);fb[i]=float(hb[i]);}
    memcpy(&I.eps1,ep.data(),4);
    I.l1g.reset(K1); I.l1b.reset(K1); cudaMemcpy(I.l1g.get(),fw.data(),4*K1,cudaMemcpyHostToDevice); cudaMemcpy(I.l1b.get(),fb.data(),4*K1,cudaMemcpyHostToDevice); }
#endif
}
MLP_CLASS::~MLP_CLASS(){ delete impl_; }

int MLP_CLASS::run(const void* x_dev, void* out_dev, int N, cudaStream_t stream){
  auto& I=*impl_; int Np=(N+7)/8*8; if(Np>Impl::N_PAD) return -2;
  // -- no padding (NOPAD_N) --
  //   Ngemm = N of the GEMM problem size. With the real token count, CUTLASS tile predication guards the
  //           last tile and rows >= N of the input X are never read -> no Pad node in the graph.
  //   Hld   = leading dimension of the internal H buffer. It must stay at Np (a multiple of 8).
  //           H is [M1,Hld] row-major, so row m starts at m*Hld. With Hld=197 (197%8=5) the 16 B
  //           boundary breaks from m=1 and 128-bit accesses fault with a misaligned address.
  //   Columns N..Np-1 of H are neither written by fc1 nor read by fc2 (problem size is Ngemm).
  //   Requirement: dim%8==0 (token-axis stride). A violation would be silently wrong, so it fails loudly at run time.
#ifdef H_TOKEN
  const int LdB = I.K2;       // H[Np,K2]
#ifdef MLOOP_CLD   // the main loop uses ld as a compile-time constant; a mismatch would be silently wrong, so fail
  if (I.K1!=MLP_K1 || I.K2!=MLP_K2 || I.A1.layout().stride(0)!=MLP_K1/2 || I.A2.layout().stride(0)!=MLP_K2/2
      || I.M1%TBS1::kM || I.M2%TBS2::kM) {   // A predicates are skipped, so M must be a tile multiple
    fprintf(stderr,"[fused_mlp/MLOOP_CLD] FATAL: ld mismatch K1=%d K2=%d A1ld=%d A2ld=%d\n",I.K1,I.K2,(int)I.A1.layout().stride(0),(int)I.A2.layout().stride(0));
    return -9; }
#endif
#else
#ifdef HLD_ALIGN
  const int LdB = (N+HLD_ALIGN-1)/HLD_ALIGN*HLD_ALIGN;
#else
  const int LdB = Np;         // H[K2,Np]
#endif
#endif
#ifdef NOPAD_N
  if ((I.K1 % 8) || (I.M2 % 8)) {
    fprintf(stderr, "[fused_mlp/NOPAD_N] FATAL: dim is not a multiple of 8 (K1=%d, M2=%d)\n", I.K1, I.M2);
    return -3;
  }
#ifdef HLD_ALIGN
  const int Ngemm = N, Hld = (N+HLD_ALIGN-1)/HLD_ALIGN*HLD_ALIGN;   // row pitch of H as a multiple of the L2 block
#ifdef MLOOP_BNOPRED
  if ((Ngemm+TBS2::kN-1)/TBS2::kN*TBS2::kN > Impl::N_PAD || I.M1!=I.K2) {
    fprintf(stderr,"[fused_mlp/MLOOP_BNOPRED] FATAL: the H buffer cannot hold N rounded up to a tile multiple (N=%d, N_PAD=%d)\n",Ngemm,Impl::N_PAD); return -10; }
#endif
#else
  const int Ngemm = N, Hld = Np;
#endif
#else
  const int Ngemm = Np, Hld = Np;
#endif
  // CUTLASS sparse GEMM requires problem_size.n() % 8 == 0 (sparse_gemm.h can_implement).
  //   N=197 is not allowed -> pad to Np=200, which means copying x into a padded buffer.
#ifdef NO_EVT
  { using K=KD1;
    cutlass::gemm::GemmCoord prob{I.M1,Ngemm,I.K1};
    Swz1 sw; auto g=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},1);
#ifdef FC1_DENSE2
    typename K::Params p(prob,g,typename K::Mma::IteratorA::TensorRef(I.W1d.device_data(),I.W1d.layout()),
        typename K::Mma::IteratorB::TensorRef((half_t*)x_dev,cutlass::layout::ColumnMajor(I.K1)),
        typename EpiD1::FusionCallbacks::Arguments{ I.H.get(), I.b1d.get(), I.M1, N });
#else
    typename K::Params p(prob,g,typename K::Mma::IteratorA::TensorRef(I.A1.device_data(),I.A1.layout()),
        typename K::Mma::IteratorB::TensorRef((half_t*)x_dev,cutlass::layout::ColumnMajor(I.K1)),
        typename K::Mma::IteratorE::TensorRef(I.E1.device_data(),I.E1.layout()),
#if defined(FC1_ONLY) && defined(H_TOKEN)
        // fc1 (+GELU) only. With H_TOKEN the output is [N,M1] token-major and is written straight to the plugin output (rows < N only).
        typename EpiD1::FusionCallbacks::Arguments{ (half_t*)out_dev, I.b1d.get(), I.M1, N });
#else
        typename EpiD1::FusionCallbacks::Arguments{ I.H.get(), I.b1d.get(), I.M1, N });
#endif
#endif
    int smem=int(sizeof(typename K::SharedStorage)); static bool st=false;
    if(!st && smem>=(48<<10)){ if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1; st=true; }
    cutlass::Kernel<K><<<sw.get_grid_shape(g),K::kThreadCount,smem,stream>>>(p); }
#if defined(FC1_ONLY) && defined(H_TOKEN)
  return cudaGetLastError()==cudaSuccess? 0 : -1;
#else
#ifdef FC1_UNFUSED
  { const size_t n8=(size_t)N*I.M1/8; gelu_as_inplace<<<(unsigned)((n8+255)/256),256,0,stream>>>(I.H.get(),n8); }
#endif
  { const int e=kFc2SplitKEnv(); const int S=(I.M2%2==0 && e>=2)? e : 1;
    cutlass::gemm::GemmCoord prob{I.M2,Ngemm,I.K2};
    if(S>=2){ using K=KP;
      size_t need=(size_t)S*I.M2*Hld; if(I.P2.size()<need) I.P2.reset(need);
      Swz2 sw; auto g=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},S);
      typename K::Params p(prob,g,typename K::Mma::IteratorA::TensorRef(I.A2.device_data(),I.A2.layout()),
          typename K::Mma::IteratorB::TensorRef((half_t*)I.H.get(),LB2(LdB)),
          typename K::Mma::IteratorE::TensorRef(I.E2.device_data(),I.E2.layout()),
          typename EpiP::FusionCallbacks::Arguments{ I.P2.get(), I.M2, Hld, Ngemm });
      int smem=int(sizeof(typename K::SharedStorage)); static bool st=false;
      if(!st && smem>=(48<<10)){ if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1; st=true; }
      cutlass::Kernel<K><<<sw.get_grid_shape(g),K::kThreadCount,smem,stream>>>(p);
#ifdef SPLITK_RES
      if(I.res){ const float* P=I.P2.get(); half_t* yo=(half_t*)out_dev; const half_t* rs=(const half_t*)I.res;
        switch(S){ case 2: launch_reduce_res<2>(P,I.M2,Hld,N,I.b2d.get(),rs,yo,stream); break; case 3: launch_reduce_res<3>(P,I.M2,Hld,N,I.b2d.get(),rs,yo,stream); break;
          case 4: launch_reduce_res<4>(P,I.M2,Hld,N,I.b2d.get(),rs,yo,stream); break; case 6: launch_reduce_res<6>(P,I.M2,Hld,N,I.b2d.get(),rs,yo,stream); break;
          case 8: launch_reduce_res<8>(P,I.M2,Hld,N,I.b2d.get(),rs,yo,stream); break; default: return -4; }
        return cudaGetLastError()==cudaSuccess? 0 : -1; }
#else
      if(I.res) return -7;   // MLP_RESLN: the split-K reduce path does not support the residual
#endif
      const float* P=I.P2.get(); half_t* yo=(half_t*)out_dev;
      switch(S){ case 2: launch_reduce<2>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break; case 3: launch_reduce<3>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 4: launch_reduce<4>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break; case 6: launch_reduce<6>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 8: launch_reduce<8>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break; default: return -4; }
    } else { using K=KD;
      Swz2 sw; auto g=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},1);
      typename K::Params p(prob,g,typename K::Mma::IteratorA::TensorRef(I.A2.device_data(),I.A2.layout()),
          typename K::Mma::IteratorB::TensorRef((half_t*)I.H.get(),LB2(LdB)),
          typename K::Mma::IteratorE::TensorRef(I.E2.device_data(),I.E2.layout()),
          typename EpiD::FusionCallbacks::Arguments{ (half_t*)out_dev, I.b2d.get(), I.M2, N, (const half_t*)I.res });
      int smem=int(sizeof(typename K::SharedStorage)); static bool st=false;
      if(!st && smem>=(48<<10)){ if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1; st=true; }
      cutlass::Kernel<K><<<sw.get_grid_shape(g),K::kThreadCount,smem,stream>>>(p); }
  }
  return cudaGetLastError()==cudaSuccess? 0 : -1;
#endif  // FC1_ONLY && H_TOKEN
#else
#ifdef POISON
  {
    const size_t real = (size_t)N * I.K1;
    const size_t cap  = (size_t)I.K1 * Impl::N_PAD;
    cudaMemcpyAsync(I.xpad.get(), x_dev, sizeof(half_t)*real, cudaMemcpyDeviceToDevice, stream);
    cudaMemsetAsync((char*)I.xpad.get() + sizeof(half_t)*real, 0xFF, sizeof(half_t)*(cap-real), stream);
    x_dev = (const void*)I.xpad.get();
  }
#endif
#ifndef SCOUT_NOCOPY
  cudaMemcpyAsync(I.xpad.get(), x_dev, sizeof(half_t)*(size_t)N*I.K1, cudaMemcpyDeviceToDevice, stream);
#endif
#ifdef TRANSPOSED_EPI
  // fc2 writes to out_dev directly, so a changed output pointer requires re-initialization.
  // Ngemm is compared too: with NOPAD_N, N=196 and 197 have the same Np, and an unchanged buffer address would keep the previous problem size.
  const bool need_init = (Np!=I.last_Np) || (Ngemm!=I.last_Ngemm) || (out_dev!=I.last_out) || (x_dev!=I.last_in);
#else
  const bool need_init = (Np!=I.last_Np) || (Ngemm!=I.last_Ngemm);
#endif
  if(need_init){
    // fc1
#ifdef FC1_DENSE
    typename DnGemm1::Arguments a1({I.M1,Ngemm,I.K1}, {(half_t const*)I.W1.device_data(),LA(I.K1)},
        {(half_t const*)I.xpad.get(),cutlass::layout::ColumnMajor(I.K1)},
        {I.b1mat.device_data(),LC(Impl::N_PAD)}, {I.H.get(),LC(Hld)}, {EComp(1),EComp(1)});
    if(I.op1.can_implement(a1)!=cutlass::Status::kSuccess){printf("fc1 dense can_implement fail\n");return -1;}
    { size_t w=DnGemm1::get_workspace_size(a1); if(I.ws1.size()<w) I.ws1.reset(w); }
    if(I.op1.initialize(a1,I.ws1.get(),stream)!=cutlass::Status::kSuccess) return -1;
#else
    { using G=GB1X::Gemm;
      typename GB1X::Bias::Arguments b{ I.b1d.get(), EComp(0), {cute::_1{},cute::_0{},int64_t(I.M1)} };
#ifdef FC1_ONLY
      // transposed epilogue: stores directly to out[n*M1+m] -> no separate transpose kernel
      typename GB1X::Output::Arguments o{ (EOut*)out_dev, {int64_t(Hld),cute::_1{},int64_t(I.M1)*Hld}, I.M1, N };
#else
      typename GB1X::Output::Arguments o{ I.H.get(), {int64_t(Hld),cute::_1{},int64_t(I.M1)*Hld} };
#endif
      typename G::Arguments a1{ cutlass::gemm::GemmCoord{I.M1,Ngemm,I.K1}, I.A1.device_ref(),
#ifdef SCOUT_NOCOPY
#ifdef FC1_B_ROWMAJOR
          {(half_t const*)x_dev, cutlass::layout::RowMajor(Ngemm)}, I.E1.device_ref(), GB1X::margs(b,o) };
#else
          {(half_t const*)x_dev, cutlass::layout::ColumnMajor(I.K1)}, I.E1.device_ref(), GB1X::margs(b,o) };
#endif
#else
          {(half_t const*)I.xpad.get(), cutlass::layout::ColumnMajor(I.K1)}, I.E1.device_ref(), GB1X::margs(b,o) };
#endif
#ifndef NOPAD_N
      if(I.op1.can_implement(a1)!=cutlass::Status::kSuccess){printf("fc1 sparse can_implement fail\n");return -1;}
#endif
      size_t w=G::get_workspace_size(a1); if(I.ws1.size()<w) I.ws1.reset(w);
      if(I.op1.initialize(a1,I.ws1.get(),stream)!=cutlass::Status::kSuccess) return -1; }
#endif
#ifndef FC1_ONLY
    // fc2 sparse: B=H rowmajor [K2,Np] ld=Np
    { using G=GB2X::Gemm;
      typename GB2X::Bias::Arguments b{ I.b2d.get(), EComp(0), {cute::_1{},cute::_0{},int64_t(I.M2)} };
#ifdef TRANSPOSED_EPI
      // the epilogue stores directly to out[n*M2+m] (token-major) -> no intermediate Y and no transpose kernel
      typename GB2X::Output::Arguments o{ (EOut*)out_dev, {int64_t(Hld),cute::_1{},int64_t(I.M2)*Hld}, I.M2, N };
#else
      typename GB2X::Output::Arguments o{ I.Y.get(), {int64_t(Hld),cute::_1{},int64_t(I.M2)*Hld} };
#endif
      typename G::Arguments a2{ cutlass::gemm::GemmCoord{I.M2,Ngemm,I.K2}, I.A2.device_ref(),
          {(half_t const*)I.H.get(), LB2(LdB)}, I.E2.device_ref(), GB2X::margs(b,o) };
#ifndef NOPAD_N
      if(I.op2.can_implement(a2)!=cutlass::Status::kSuccess){printf("fc2 can_implement fail\n");return -1;}
#endif
      size_t w=G::get_workspace_size(a2); if(I.ws2.size()<w) I.ws2.reset(w);
      if(I.op2.initialize(a2,I.ws2.get(),stream)!=cutlass::Status::kSuccess) return -1; }
#endif
    I.last_Np=Np; I.last_Ngemm=Ngemm; I.last_out=out_dev; I.last_in=x_dev;
  }
#ifdef H_TOKEN
  { using K=KD1;
    cutlass::gemm::GemmCoord prob{I.M1,Ngemm,I.K1};
    Swz1 sw; auto grid_shape=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},1);
    typename K::Params p(prob,grid_shape,
        typename K::Mma::IteratorA::TensorRef(I.A1.device_data(), I.A1.layout()),
        typename K::Mma::IteratorB::TensorRef((half_t*)x_dev, cutlass::layout::ColumnMajor(I.K1)),
        typename K::Mma::IteratorE::TensorRef(I.E1.device_data(), I.E1.layout()),
        typename EpiD1::FusionCallbacks::Arguments{ (half_t*)I.H.get(), I.b1d.get(), I.M1, N });
    int smem=int(sizeof(typename K::SharedStorage));
    static bool smem_set=false;
    if(!smem_set && smem>=(48<<10)){
      if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1;
      smem_set=true; }
    cutlass::Kernel<K><<<sw.get_grid_shape(grid_shape),K::kThreadCount,smem,stream>>>(p);
    if(cudaGetLastError()!=cudaSuccess) return -1; }
#else
  if(I.op1(stream)!=cutlass::Status::kSuccess) return -1;
#endif
#ifdef FC2_SPLITK
  { using K=GB2K::Kernel;
    const int S=(I.M2%2==0)? fc2_split_slices(I.M2,Ngemm,K::Mma::Shape::kM,K::Mma::Shape::kN) : 1;
    if(S>=2){
      static_assert(std::is_same<typename K::LayoutE, typename GB2X::Gemm::GemmKernel::LayoutE>::value, "metadata layout cannot be shared");
      size_t need=(size_t)S*I.M2*Hld; if(I.P2.size()<need) I.P2.reset(need);
      cutlass::gemm::GemmCoord prob{I.M2,Ngemm,I.K2};
      Swz2 sw; auto grid_shape=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},S);
      typename GB2K::Output::Arguments o{ I.P2.get(), {int64_t(Hld),cute::_1{},int64_t(I.M2)*Hld} };
      typename K::Params p(prob,grid_shape,
          typename K::Mma::IteratorA::TensorRef(I.A2.device_data(), I.A2.layout()),
          typename K::Mma::IteratorB::TensorRef((half_t*)I.H.get(), LB2(LdB)),
          typename K::Mma::IteratorE::TensorRef(I.E2.device_data(), I.E2.layout()),
          typename GB2K::EVTOut::Arguments{ {}, o });
      // The visitor-tree store bound check is (m,n,l) < problem_shape. With the default L=1 all stores of slices z>=1 are dropped -> L=S.
      p.problem_shape = cute::make_shape(int32_t(I.M2), int32_t(Ngemm), int32_t(S));
      int smem=int(sizeof(typename K::SharedStorage));
      if(!I.k_smem_set && smem>=(48<<10)){
        if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1;
        I.k_smem_set=true; }
      cutlass::Kernel<K><<<sw.get_grid_shape(grid_shape),K::kThreadCount,smem,stream>>>(p);
      const float* P=I.P2.get(); half_t* yo=(half_t*)out_dev;
      switch(S){
        case 2: launch_reduce<2>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 3: launch_reduce<3>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 4: launch_reduce<4>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 6: launch_reduce<6>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        case 8: launch_reduce<8>(P,I.M2,Hld,N,I.b2d.get(),yo,stream); break;
        default: return -4;
      }
      return cudaGetLastError()==cudaSuccess? 0 : -1;
    } }
#endif
#ifdef FC2_DIRECT
  { using K=KD;
    cutlass::gemm::GemmCoord prob{I.M2,Ngemm,I.K2};
    Swz2 sw; auto grid_shape=sw.get_tiled_shape(prob,{K::Mma::Shape::kM,K::Mma::Shape::kN,K::Mma::Shape::kK},1);
    typename K::Params p(prob,grid_shape,
        typename K::Mma::IteratorA::TensorRef(I.A2.device_data(), I.A2.layout()),
        typename K::Mma::IteratorB::TensorRef((half_t*)I.H.get(), LB2(LdB)),
        typename K::Mma::IteratorE::TensorRef(I.E2.device_data(), I.E2.layout()),
        typename EpiD::FusionCallbacks::Arguments{ (half_t*)out_dev, I.b2d.get(), I.M2, N, (const half_t*)I.res });
    int smem=int(sizeof(typename K::SharedStorage));
    static bool smem_set=false;
    if(!smem_set && smem>=(48<<10)){
      if(cudaFuncSetAttribute(cutlass::Kernel<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -1;
      smem_set=true; }
    cutlass::Kernel<K><<<sw.get_grid_shape(grid_shape),K::kThreadCount,smem,stream>>>(p);
    if(cudaGetLastError()!=cudaSuccess) return -1; }
#elif !defined(FC1_ONLY)
  if(I.op2(stream)!=cutlass::Status::kSuccess) return -1;
#endif
#if !defined(TRANSPOSED_EPI) && !defined(FC1_ONLY)
  dim3 blk(TT/2,TT), grd((N+TT-1)/TT,(I.M2+TT-1)/TT);
  transpose_vec<<<grd,blk,0,stream>>>((const __half*)I.Y.get(),(__half*)out_dev,I.M2,N,Np);
#endif
  return 0;
#endif
}

#ifdef MLP_RESLN
// -- residual add + LayerNorm (MLP_RESLN) --
//   s = x + p (fp16, same order as TensorRT) -> s (the fc2 epilogue reads it back as the residual and overwrites it in place). If x is null, s = p and s is not written (LN1).
//   h = LN(s) * g + b. One row = one CTA, 8 elements per thread (128 bit). Statistics in f32, two passes.
//   pB>0: p is in [N,B,D] order (output row r=b*pN+n is row n*pB+b of p). hB>0: h is written in [N,B,D] order.
__device__ __forceinline__ float blk_sum(float v,float* sh){
  for(int o=16;o;o>>=1) v+=__shfl_xor_sync(0xffffffffu,v,o);
  const int w=threadIdx.x>>5, l=threadIdx.x&31, nw=blockDim.x>>5;
  __syncthreads(); if(l==0) sh[w]=v; __syncthreads();
  float t=0.f; for(int i=0;i<nw;i++) t+=sh[i]; return t; }
__global__ void __launch_bounds__(256) add_ln_kernel(const __half* __restrict__ p,const __half* __restrict__ x,__half* __restrict__ s,__half* __restrict__ h,
    const float* __restrict__ g,const float* __restrict__ b,int D,float eps,int pB,int pN,int hB,int hN){
  __shared__ float sh[8];
  const int row=blockIdx.x, c=threadIdx.x*8; const bool on=c<D; const size_t o=(size_t)row*D+c;
  const size_t op=pB>0? ((size_t)(row%pN)*pB+row/pN)*D+c : o;
  const size_t oh=hB>0? ((size_t)(row%hN)*hB+row/hN)*D+c : o;
  float v[8]; float sum=0.f;
  if(on){ const uint4 pa=*reinterpret_cast<const uint4*>(p+op); const __half2* p2=reinterpret_cast<const __half2*>(&pa);
    if(x){ const uint4 xa=*reinterpret_cast<const uint4*>(x+o); const __half2* x2=reinterpret_cast<const __half2*>(&xa); uint4 so; __half2* s2=reinterpret_cast<__half2*>(&so);
      #pragma unroll
      for(int i=0;i<4;i++){ s2[i]=__hadd2(x2[i],p2[i]); const float2 f=__half22float2(s2[i]); v[2*i]=f.x; v[2*i+1]=f.y; sum+=f.x+f.y; }
      *reinterpret_cast<uint4*>(s+o)=so; }
    else {
      #pragma unroll
      for(int i=0;i<4;i++){ const float2 f=__half22float2(p2[i]); v[2*i]=f.x; v[2*i+1]=f.y; sum+=f.x+f.y; } } }
  else { for(int i=0;i<8;i++) v[i]=0.f; }
  const float mean=blk_sum(sum,sh)/D; float q=0.f;
  if(on){ for(int i=0;i<8;i++){ const float d=v[i]-mean; q+=d*d; } }
  const float rstd=rsqrtf(blk_sum(q,sh)/D+eps);
  if(on){ const float4 g0=*reinterpret_cast<const float4*>(g+c), g1=*reinterpret_cast<const float4*>(g+c+4), b0=*reinterpret_cast<const float4*>(b+c), b1=*reinterpret_cast<const float4*>(b+c+4);
    const float gg[8]={g0.x,g0.y,g0.z,g0.w,g1.x,g1.y,g1.z,g1.w}, bb[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
    uint4 ho; __half2* h2=reinterpret_cast<__half2*>(&ho);
    #pragma unroll
    for(int i=0;i<4;i++) h2[i]=__floats2half2_rn((v[2*i]-mean)*rstd*gg[2*i]+bb[2*i],(v[2*i+1]-mean)*rstd*gg[2*i+1]+bb[2*i+1]);
    *reinterpret_cast<uint4*>(h+oh)=ho; }
}
#ifdef LN_WARP
// One row = one warp. NV uint4 (8 half) per lane, column = (j*32+lane)*8. No __syncthreads; g/b are read first.
//   Same semantics as add_ln_kernel (s = x+p in fp16, two-pass f32 statistics, pB/hB row permutation).
template<int NV> __global__ void __launch_bounds__(128) add_ln_warp(const __half* __restrict__ p,const __half* __restrict__ x,__half* __restrict__ s,__half* __restrict__ h,
    const float* __restrict__ g,const float* __restrict__ b,int Nrow,float eps,int pB,int pN,int hB,int hN){
  constexpr int D=NV*256;
  const int lane=threadIdx.x&31, row=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5); if(row>=Nrow) return;
  const size_t o=(size_t)row*D;
  const size_t op=pB>0? ((size_t)(row%pN)*pB+row/pN)*D : o;
  const size_t oh=hB>0? ((size_t)(row%hN)*hB+row/hN)*D : o;
  uint4 pa[NV], xa[NV];
  #pragma unroll
  for(int j=0;j<NV;j++){ const int c=(j*32+lane)*8; pa[j]=*reinterpret_cast<const uint4*>(p+op+c); if(x) xa[j]=*reinterpret_cast<const uint4*>(x+o+c); }
  float4 gv[2*NV], bv[2*NV];
  #pragma unroll
  for(int j=0;j<NV;j++){ const int c=(j*32+lane)*8; gv[2*j]=*reinterpret_cast<const float4*>(g+c); gv[2*j+1]=*reinterpret_cast<const float4*>(g+c+4);
    bv[2*j]=*reinterpret_cast<const float4*>(b+c); bv[2*j+1]=*reinterpret_cast<const float4*>(b+c+4); }
  float v[NV*8]; float sum=0.f;
  #pragma unroll
  for(int j=0;j<NV;j++){ const __half2* p2=reinterpret_cast<const __half2*>(&pa[j]);
    if(x){ const __half2* x2=reinterpret_cast<const __half2*>(&xa[j]); uint4 so; __half2* s2=reinterpret_cast<__half2*>(&so);
      #pragma unroll
      for(int i=0;i<4;i++){ s2[i]=__hadd2(x2[i],p2[i]); const float2 f=__half22float2(s2[i]); v[j*8+2*i]=f.x; v[j*8+2*i+1]=f.y; sum+=f.x+f.y; }
      *reinterpret_cast<uint4*>(s+o+(j*32+lane)*8)=so; }
    else {
      #pragma unroll
      for(int i=0;i<4;i++){ const float2 f=__half22float2(p2[i]); v[j*8+2*i]=f.x; v[j*8+2*i+1]=f.y; sum+=f.x+f.y; } } }
  #pragma unroll
  for(int m=16;m;m>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,m);
  const float mean=sum*(1.f/D); float q=0.f;
  #pragma unroll
  for(int i=0;i<NV*8;i++){ const float d=v[i]-mean; q+=d*d; }
  #pragma unroll
  for(int m=16;m;m>>=1) q+=__shfl_xor_sync(0xffffffffu,q,m);
  const float rstd=rsqrtf(q*(1.f/D)+eps);
  #pragma unroll
  for(int j=0;j<NV;j++){ const float* gg=reinterpret_cast<const float*>(&gv[2*j]); const float* bb=reinterpret_cast<const float*>(&bv[2*j]);
    uint4 ho; __half2* h2=reinterpret_cast<__half2*>(&ho);
    #pragma unroll
    for(int i=0;i<4;i++) h2[i]=__floats2half2_rn((v[j*8+2*i]-mean)*rstd*gg[2*i]+bb[2*i],(v[j*8+2*i+1]-mean)*rstd*gg[2*i+1]+bb[2*i+1]);
    *reinterpret_cast<uint4*>(h+oh+(j*32+lane)*8)=ho; }
}
static int launch_add_ln(const __half* p,const __half* x,__half* s,__half* h,const float* g,const float* b,int D,int N,float eps,int pB,int pN,int hB,int hN,cudaStream_t st){
  const int grid=(N+3)/4;
  switch(D){
    case 1024: add_ln_warp<4><<<grid,128,0,st>>>(p,x,s,h,g,b,N,eps,pB,pN,hB,hN); return 0;
    case 768:  add_ln_warp<3><<<grid,128,0,st>>>(p,x,s,h,g,b,N,eps,pB,pN,hB,hN); return 0;
    default: return -1; }
}
#endif
int MLP_CLASS::run2(const void* p_dev,const void* x_dev,void* out_dev,int N,cudaStream_t stream,int pB,int pN,void* z_dev,int zB,int zN){
  auto& I=*impl_; if(I.K1%8 || I.K1/8>256) return -8; if(N>Impl::N_PAD) return -2;
  const int th=(I.K1/8+31)/32*32;
#ifdef LN_WARP
  if(launch_add_ln((const __half*)p_dev,(const __half*)x_dev,(__half*)out_dev,(__half*)I.Hin.get(),I.lng.get(),I.lnb.get(),I.K1,N,I.eps,pB,pN,0,0,stream))
#endif
  add_ln_kernel<<<N,th,0,stream>>>((const __half*)p_dev,(const __half*)x_dev,(__half*)out_dev,(__half*)I.Hin.get(),I.lng.get(),I.lnb.get(),I.K1,I.eps,pB,pN,0,0);
  I.res=out_dev; const int r=run(I.Hin.get(),out_dev,N,stream); I.res=nullptr; if(r) return r;
#ifdef MLP_LN1
  if(!z_dev) return -11;
#ifdef LN_WARP
  if(launch_add_ln((const __half*)out_dev,nullptr,nullptr,(__half*)z_dev,I.l1g.get(),I.l1b.get(),I.M2,N,I.eps1,0,0,zB,zN,stream))
#endif
  add_ln_kernel<<<N,th,0,stream>>>((const __half*)out_dev,nullptr,nullptr,(__half*)z_dev,I.l1g.get(),I.l1b.get(),I.M2,I.eps1,0,0,zB,zN);
  return cudaGetLastError()==cudaSuccess? 0 : -1;
#else
  return 0;
#endif
}
#endif
#else   // -- MLP_INT8: INT8 2:4 sparse MLP --
// The same design in INT8: LN2 + quantize -> sparse fc1 + tanh GELU + quantize -> sparse fc2 + channel scale, bias, residual.
//   The main loop is the same NE template as FP16 (PrecI8) and the kernel class is the same SparseGemmWithEpilogueVisitorSplitK. Only the epilogue differs.
//   The epilogue follows the arithmetic order of the TensorRT INT8 kernels:
//   fc1: x = acc*alpha[m] + bias_f32[m] -> u = (0.0356774*x*x + 0.797885)*x -> t = tanh.approx(u) -> (t*x + x)*0.5*(1/s_next) -> saturate to s8 -> [tok, H]
//   fc2: f16(acc*s[m]) -> + bias (f16) -> + residual -> [tok, D] f16
//   Build: FP16 flags + -DMLP_INT8 (-ftz=true). Same tile macros (TB1_*, WP1_*, ST1 / TB2_*, WP2_*, ST2); tile K is 128 (INT8 128 = same bytes as FP16 64).
//   -DFC1_DIRECT: fc1 stores from registers without shared memory (W1 rows permuted). -DMLOOP_OPT -DMLOOP_CLD: modified main loop (B predicates skipped, run_ln path only). -DI8_TEST: standalone test main.
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include <algorithm>
#ifndef MLP_K1
#define MLP_K1 1024
#define MLP_K2 4096
#endif
__device__ __forceinline__ float i8_tanh_approx(float x){ float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int i8_f2s8(float x){   // F2IP.S8.F32 (saturating), round to nearest even
  int r;
#ifdef F2I_RZ
  asm("cvt.rzi.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x));
#endif
  return r; }
// -DI8_F2IP: emit F2IP.S8.F32 (two floats -> two packed s8), as TensorRT does.
//   ptxas merges cvt.r?i.sat.s32.f32 + cvt.pack.sat.s8.s32.b32 into one F2IP. Saturating to s32 and then to s8 equals saturating to s8.
__device__ __forceinline__ uint32_t i8_pack4(float a,float b,float c,float d){
  int ia,ib,ic,id; uint32_t lo,r;
#ifdef F2I_RZ
  asm("cvt.rzi.sat.s32.f32 %0,%1;":"=r"(ia):"f"(a)); asm("cvt.rzi.sat.s32.f32 %0,%1;":"=r"(ib):"f"(b));
  asm("cvt.rzi.sat.s32.f32 %0,%1;":"=r"(ic):"f"(c)); asm("cvt.rzi.sat.s32.f32 %0,%1;":"=r"(id):"f"(d));
#else
  asm("cvt.rni.sat.s32.f32 %0,%1;":"=r"(ia):"f"(a)); asm("cvt.rni.sat.s32.f32 %0,%1;":"=r"(ib):"f"(b));
  asm("cvt.rni.sat.s32.f32 %0,%1;":"=r"(ic):"f"(c)); asm("cvt.rni.sat.s32.f32 %0,%1;":"=r"(id):"f"(d));
#endif
  asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,0;":"=r"(lo):"r"(id),"r"(ic));
  asm("cvt.pack.sat.s8.s32.b32 %0,%1,%2,%3;":"=r"(r):"r"(ib),"r"(ia),"r"(lo));
  return r; }
#ifdef I8_ERF   // erf GELU (timm default nn.GELU). Same A&S 7.1.25 form as FP16 GeluAS (error 2.5e-5)
__device__ __forceinline__ float i8_gelu_q(float a,float al,float bi,float qi){
  const float x=__fadd_rn(__fmul_rn(a,al),bi), z=x*0.70710678f, az=fabsf(z);
  float t,e; asm("rcp.approx.ftz.f32 %0, %1;":"=f"(t):"f"(1.f+0.47047f*az)); asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e):"f"(-1.44269502f*z*z));
  const float c=t*(0.3480242f+t*(-0.0958798f+t*0.7478556f))*e;   // erfc(|z|)
  return __fmul_rn(0.5f*x*(x<0.f? c : 2.f-c),qi); }
#else
__device__ __forceinline__ float i8_gelu_q(float a,float al,float bi,float qi){
  const float x=__fadd_rn(__fmul_rn(a,al),bi);
  const float u=__fmul_rn(__fmaf_rn(__fmul_rn(x,0.035677425563335418701f),x,0.79788500070571899414f),x);
  return __fmul_rn(__fmul_rn(__fmaf_rn(i8_tanh_approx(u),x,x),0.5f),qi); }
#endif

// -DFC2_DENSE2: control variant that isolates the sparse share. Only the fc2 main loop is CUTLASS dense (DefaultMma, mma 16x8x32 INT8). Same TB, WP, stages and epilogue.
//   The weights are the same 2:4 INT8 values including the zeros (same approach as FP16 -DFC1_DENSE2).
template<class TB,class WP,int ST> struct I8DenseNE {
  using Mma=typename cutlass::gemm::threadblock::DefaultMma<int8_t,LA,16,int8_t,cutlass::layout::ColumnMajor,16,int32_t,LC,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,WP,cutlass::gemm::GemmShape<16,8,32>,ST,cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;
  using WM=typename Mma::Operator;
  using AccumulatorFragmentIterator=cutlass::epilogue::warp::FragmentIteratorTensorOp<typename WM::Shape,
      typename WM::Policy::Operator::Shape,typename WM::Policy::Operator::ElementC,typename WM::Policy::Operator::FragmentC,LC>;
  struct OutputOp {};
  struct OutputTileIterator { struct Params{}; struct TensorRef{}; static const int kElementsPerAccess=4; };
};
template<int TM_,int TN_,int WM_,int WN_,int ST_,bool FC1,int KK,bool DN=false,bool GLU=false,int TK=PrecI8::kTileK,bool E16=false>
struct I8Cfg {
  using TB=cutlass::gemm::GemmShape<TM_,TN_,TK>; using WP=cutlass::gemm::GemmShape<WM_,WN_,TK>;   // TK: fc2 K tile (-DI8_TK2), default 128
  using NEt=typename std::conditional<DN,I8DenseNE<TB,WP,ST_>,NE<TB,WP,cutlass::layout::ColumnMajor,ST_,KK,true,PrecI8>>::type;   // same main-loop template as FP16 (dense control if DN)
  using Mma=typename NEt::Mma;
  struct Epi {
    static constexpr int TM=TM_, TN=TN_, WM=WM_, WN=WN_, WCM=TM/WM, WCN=TN/WN, NTH=WCM*WCN*32, V=8, MV=TM/V;
    static_assert((MV&(MV-1))==0 && NTH%MV==0, "one m vector per thread");
    using OutputOp=typename NEt::OutputOp; using OutputTileIterator=typename NEt::OutputTileIterator;
    struct FusionCallbacks {
      // fc1: out=int8 H, scale=α, biasf=f32 bias, qinv=1/s_next / fc2: out=f16 Y, scale=s, biash=f16 bias, res
      struct Arguments { void* out=nullptr; const float* scale=nullptr; const float* biasf=nullptr; const __half* biash=nullptr;
                         const __half* res=nullptr; float qinv=0.f; int M=0; int N=0; };
      using Params=Arguments;
      template<class PS> CUTLASS_HOST_DEVICE static Params to_underlying_arguments(PS const&,Arguments const& a,void*){ return a; }
    };
    using Params=typename FusionCallbacks::Params;
#if defined(FC1_DIRECT) && defined(I8_FC1_SMEM0)
    // -DI8_FC1_SMEM0: FC1_DIRECT does not use shared memory in the fc1 epilogue -> minimal fc1 SharedStorage (main-loop part only),
    //   so that fc1 256x128 s2 (warp 4x2) fits in a 99 KB per-block shared-memory limit.
    struct SharedStorage { cutlass::AlignedArray<float,(FC1 && !GLU)? 4 : ((E16 && !FC1)? TM*TN/2 : TM*TN),16> t; };
#else
    struct SharedStorage { cutlass::AlignedArray<float,(E16 && !FC1)? TM*TN/2 : TM*TN,16> t; };   // E16: fc2 keeps f16(acc*s), half the size
#endif
    CUTLASS_DEVICE static int off(int m,int n){ return n*TM+(((m>>3)^((n>>1)&(MV-1)))<<3)+(m&7); }
    CUTLASS_DEVICE Epi(Params const& p,SharedStorage& s,int,int warp_idx,int lane_idx):params(&p),t(s.t.data()),warp(warp_idx%(WCM*WCN)),lane(lane_idx){}
#ifdef I8_EPF
    // Prefetch to L1 the scale and bias lines (channels c0g..c0g+7) that the FC1_DIRECT / I8_FC2_DIRECT epilogue reads, before the main loop (no registers used).
    CUTLASS_DEVICE static void prefetch(Params const& p,cutlass::gemm::GemmCoord tb,int,int warp_idx,int lane_idx){
      const int w=warp_idx%(WCM*WCN); const int c0g=tb.m()*TM+(w%WCM)*WM+(lane_idx/4)*(WM==32? 4 : 8); if(c0g>=p.M) return;
      asm volatile("prefetch.global.L1 [%0];" :: "l"(p.scale+c0g));
      if constexpr(FC1) asm volatile("prefetch.global.L1 [%0];" :: "l"(p.biasf+c0g)); else asm volatile("prefetch.global.L1 [%0];" :: "l"(p.biash+c0g));
    }
#endif
    template<class Acc,class PS>
    CUTLASS_DEVICE void operator()(Acc const& acc,cutlass::gemm::GemmCoord tb,PS const&,int thread_idx){
      using It=typename NEt::AccumulatorFragmentIterator;
      It it(reinterpret_cast<typename It::AccumulatorTile const&>(acc));
      typename It::Fragment f;
      const int r0=(warp%WCM)*WM+lane/4, c0=(warp/WCM)*WN+(lane%4)*2;
      constexpr int OPC=WN/8;
      const int M=params->M, Nr=params->N, m0=tb.m()*TM, n0=tb.n()*TN;
      const int mv=thread_idx%MV, mg=m0+mv*V; const bool ok=mg<M;
      float sc[8], bf[8]; uint4 bb=make_uint4(0,0,0,0);
      if(ok){
        *reinterpret_cast<float4*>(sc)=*reinterpret_cast<const float4*>(params->scale+mg); *reinterpret_cast<float4*>(sc+4)=*reinterpret_cast<const float4*>(params->scale+mg+4);
        if constexpr(FC1){ *reinterpret_cast<float4*>(bf)=*reinterpret_cast<const float4*>(params->biasf+mg); *reinterpret_cast<float4*>(bf+4)=*reinterpret_cast<const float4*>(params->biasf+mg+4); }
        else bb=*reinterpret_cast<const uint4*>(params->biash+mg);
      }
#ifdef FC1_DIRECT
      // Store from registers without shared memory, as TensorRT fc1 does. W1 rows are permuted inside groups of 64 rows (I8Mlp::init): stored row l = s*8+g is original channel g*8+s.
      //   Iterations s = 0..7 of this thread (g = lane/4) are consecutive channels base+g*8 .. +7 -> one 8-byte store per column n.
      if constexpr(FC1 && !GLU){
        static_assert(GLU || (WM==64 && It::kIterations==8), "FC1_DIRECT requires warp M 64");
        float v[8][OPC*2];
        CUTLASS_PRAGMA_UNROLL
        for(int s=0;s<8;++s,++it){
          it.load(f);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<OPC*2;++e) v[s][e]=float(f[e]);
        }
        const int c0g=m0+(warp%WCM)*WM+(lane/4)*8;
        float al[8], bi[8];
        *reinterpret_cast<float4*>(al)=*reinterpret_cast<const float4*>(params->scale+c0g); *reinterpret_cast<float4*>(al+4)=*reinterpret_cast<const float4*>(params->scale+c0g+4);
        *reinterpret_cast<float4*>(bi)=*reinterpret_cast<const float4*>(params->biasf+c0g); *reinterpret_cast<float4*>(bi+4)=*reinterpret_cast<const float4*>(params->biasf+c0g+4);
        const float qi=params->qinv;
        CUTLASS_PRAGMA_UNROLL
        for(int e=0;e<OPC*2;++e){
          const int ng=n0+c0+(e/2)*8+(e&1);
          uint32_t w[2]={0,0};
          CUTLASS_PRAGMA_UNROLL
#ifdef I8_F2IP
          { float qv[8];
            CUTLASS_PRAGMA_UNROLL
            for(int s2=0;s2<8;++s2) qv[s2]=i8_gelu_q(v[s2][e],al[s2],bi[s2],qi);
            w[0]=i8_pack4(qv[0],qv[1],qv[2],qv[3]); w[1]=i8_pack4(qv[4],qv[5],qv[6],qv[7]); }
#else
          for(int s2=0;s2<8;++s2) w[s2/4]|=uint32_t(i8_f2s8(i8_gelu_q(v[s2][e],al[s2],bi[s2],qi))&0xff)<<(8*(s2%4));
#endif
          if(ng<Nr) *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(params->out)+(size_t)ng*M+c0g)=make_uint2(w[0],w[1]);
#ifdef I8_F1STF
          asm volatile("" ::: "memory");   // keep the store here (not deferred to the end)
#endif
        }
        return;
      }
#endif
#ifdef I8_FC2_DIRECT
      // -DI8_FC2_DIRECT: fc2 also stores from registers without shared memory. W2 rows are permuted inside groups of 64 rows (I8Mlp::init): stored row l = s*8+g is original channel g*8+s.
      //   Iterations s = 0..7 of this thread (g = lane/4) are consecutive channels c0g .. c0g+7 -> 8 f16 values (16 bytes) per token at once. Same arithmetic order as E16: f16(acc*s) -> +bias -> +residual (bit-identical).
      if constexpr(!FC1 && !GLU && WM==32){
        // warp M 32 version (fc2 tile M 64, e.g. 64x64, 64x32). 4 iterations -> 4 consecutive channels per thread (8 bytes). W2 rows are permuted inside groups of 32 rows (l = s*8+g <-> original g*4+s).
        static_assert(It::kIterations==4, "I8_FC2_DIRECT WM32 requires 4 iterations");
        float v[4][OPC*2];
        k5_unroll<4>([&](auto sc){ constexpr int s=decltype(sc)::value; it.load(f,s);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<OPC*2;++e) v[s][e]=float(f[e]); });
        const int c0g=m0+(warp%WCM)*WM+(lane/4)*4;
        if(c0g>=M) return;
        float al[4];
        *reinterpret_cast<float4*>(al)=*reinterpret_cast<const float4*>(params->scale+c0g);
        const uint2 bv=*reinterpret_cast<const uint2*>(params->biash+c0g); const __half2* b2=reinterpret_cast<const __half2*>(&bv);
        constexpr int E=OPC*2, P=4; static_assert(E%P==0,"");
        CUTLASS_PRAGMA_UNROLL
        for(int e0=0;e0<E;e0+=P){
          uint2 rv[P];
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){ const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1); rv[p]=(ng<Nr)? *reinterpret_cast<const uint2*>(params->res+(size_t)ng*M+c0g) : make_uint2(0,0); }
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){
            const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1);
            if(ng<Nr){
              const __half2* r2=reinterpret_cast<const __half2*>(&rv[p]); uint2 o; __half2* o2=reinterpret_cast<__half2*>(&o);
              CUTLASS_PRAGMA_UNROLL
              for(int q=0;q<2;++q){ const __half2 h=__floats2half2_rn(__fmul_rn(v[2*q][e],al[2*q]),__fmul_rn(v[2*q+1][e],al[2*q+1])); o2[q]=__hadd2(r2[q],__hadd2(h,b2[q])); }
              *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(params->out)+(size_t)ng*M+c0g)=o;
            }
          }
        }
        return;
      } else
      if constexpr(!FC1 && !GLU){
        static_assert(WM==64 && It::kIterations==8, "I8_FC2_DIRECT requires warp M 64");
        float v[8][OPC*2];
        k5_unroll<8>([&](auto sc){ constexpr int s=decltype(sc)::value; it.load(f,s);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<OPC*2;++e) v[s][e]=float(f[e]); });
        const int c0g=m0+(warp%WCM)*WM+(lane/4)*8;
        if(c0g>=M) return;
        float al[8];
        *reinterpret_cast<float4*>(al)=*reinterpret_cast<const float4*>(params->scale+c0g); *reinterpret_cast<float4*>(al+4)=*reinterpret_cast<const float4*>(params->scale+c0g+4);
        const uint4 bv=*reinterpret_cast<const uint4*>(params->biash+c0g); const __half2* b2=reinterpret_cast<const __half2*>(&bv);
        constexpr int E=OPC*2, P=4; static_assert(E%P==0,"");
        CUTLASS_PRAGMA_UNROLL
        for(int e0=0;e0<E;e0+=P){
          uint4 rv[P];
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){ const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1); rv[p]=(ng<Nr)? *reinterpret_cast<const uint4*>(params->res+(size_t)ng*M+c0g) : make_uint4(0,0,0,0); }
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){
            const int e=e0+p, ng=n0+c0+(e/2)*8+(e&1);
            if(ng<Nr){
              const __half2* r2=reinterpret_cast<const __half2*>(&rv[p]); uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
              CUTLASS_PRAGMA_UNROLL
              for(int q=0;q<4;++q){ const __half2 h=__floats2half2_rn(__fmul_rn(v[2*q][e],al[2*q]),__fmul_rn(v[2*q+1][e],al[2*q+1])); o2[q]=__hadd2(r2[q],__hadd2(h,b2[q])); }
              *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(params->out)+(size_t)ng*M+c0g)=o;
            }
          }
        }
        return;
      }
#endif
#ifdef I8_EPI16   // kept as a preprocessor branch so that builds without the flag are unchanged
      if constexpr(E16 && !FC1){
        // -DI8_EPI16: the first fc2 stage converts to f16(acc*s[m]) (same order as TensorRT: f16(acc*s) -> +bias -> +residual, bit-identical). Half the shared memory, STS and LDS.
        __half* th=reinterpret_cast<__half*>(t);
#ifdef DN_EPI_FIX   // forced unrolling of the s loop for the E16 path too (keeps accumulators out of local memory with warp 64x64)
        k5_unroll<It::kIterations>([&](auto sc){ constexpr int s=decltype(sc)::value; it.load(f,s);
          const int m=r0+s*8; const float sm=(m0+m<M)? __ldg(params->scale+m0+m) : 0.f;
          CUTLASS_PRAGMA_UNROLL
          for(int j=0;j<OPC;++j){ const int n=c0+j*8; th[off(m,n)]=__float2half_rn(__fmul_rn(float(f[j*2]),sm)); th[off(m,n+1)]=__float2half_rn(__fmul_rn(float(f[j*2+1]),sm)); }
        });
#else
        CUTLASS_PRAGMA_UNROLL
        for(int s=0;s<It::kIterations;++s,++it){
          it.load(f);
          const int m=r0+s*8; const float sm=(m0+m<M)? __ldg(params->scale+m0+m) : 0.f;
          CUTLASS_PRAGMA_UNROLL
          for(int j=0;j<OPC;++j){ const int n=c0+j*8; th[off(m,n)]=__float2half_rn(__fmul_rn(float(f[j*2]),sm)); th[off(m,n+1)]=__float2half_rn(__fmul_rn(float(f[j*2+1]),sm)); }
        }
#endif
      } else {
#endif
#ifdef DN_EPI_FIX   // warp 64x64 (128x128 tile): #pragma unroll does not unroll this s loop and the accumulators go to local memory; template recursion forces the unroll
      k5_unroll<It::kIterations>([&](auto sc){ constexpr int s=decltype(sc)::value; it.load(f,s);
        const int m=r0+s*8;
        CUTLASS_PRAGMA_UNROLL
        for(int j=0;j<OPC;++j){ const int n=c0+j*8; t[off(m,n)]=float(f[j*2]); t[off(m,n+1)]=float(f[j*2+1]); }
      });
      for(int s=0;s<0;++s){   // empty loop (closes the original body below)
#else
      CUTLASS_PRAGMA_UNROLL
      K5_EPI_UNROLL
      for(int s=0;s<It::kIterations;++s,++it){
        it.load(f);
#endif
        const int m=r0+s*8;
        CUTLASS_PRAGMA_UNROLL
        for(int j=0;j<OPC;++j){ const int n=c0+j*8; t[off(m,n)]=float(f[j*2]); t[off(m,n+1)]=float(f[j*2+1]); }
      }
#ifdef I8_EPI16
      }
#endif
      __syncthreads();
      // INT8 GeGLU (Gemma): INT8 version of swiglu_store. Same row layout (gate and up alternate in groups of SWIGLU_G rows).
      //   Dequantize g = acc*alpha[gate row], u = acc*alpha[up row] -> GELU_tanh(g) x u (same tanh.approx form as fc1 GELU) -> x 1/s_down -> saturate to s8 -> H [N, h] token-major.
      if constexpr(FC1 && GLU){
        constexpr int G=SWIGLU_G, MVO=MV/2;
        static_assert(G%V==0 && TM%(2*G)==0, "GeGLU: tile M must be a multiple of 2*SWIGLU_G");
        const int Mo=M/2; const float qi=params->qinv;
        for(int idx=thread_idx; idx<MVO*TN; idx+=NTH){
          const int o=idx%MVO, nl=idx/MVO, ng=n0+nl;
          const int lg=(o*V/G)*2*G+(o*V)%G, lu=lg+G, og=m0/2+o*V;
          if(ng>=Nr || m0+lu>=M) continue;
          const float* qg=t+off(lg,nl); const float* qu=t+off(lu,nl);
          float ag[8], au[8];
          *reinterpret_cast<float4*>(ag)=*reinterpret_cast<const float4*>(params->scale+m0+lg); *reinterpret_cast<float4*>(ag+4)=*reinterpret_cast<const float4*>(params->scale+m0+lg+4);
          *reinterpret_cast<float4*>(au)=*reinterpret_cast<const float4*>(params->scale+m0+lu); *reinterpret_cast<float4*>(au+4)=*reinterpret_cast<const float4*>(params->scale+m0+lu+4);
          uint32_t w[2]={0,0};
#ifdef I8_F2IP
          float qv8[8];
#endif
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<8;++e){
            const float x=__fmul_rn(qg[e],ag[e]), u=__fmul_rn(qu[e],au[e]);
            const float z=__fmul_rn(__fmaf_rn(__fmul_rn(x,0.035677425563335418701f),x,0.79788500070571899414f),x);
            const float gl=__fmul_rn(__fmaf_rn(i8_tanh_approx(z),x,x),0.5f);
#ifdef I8_F2IP
            qv8[e]=__fmul_rn(__fmul_rn(gl,u),qi);
#else
            w[e/4]|=uint32_t(i8_f2s8(__fmul_rn(__fmul_rn(gl,u),qi))&0xff)<<(8*(e%4));
#endif
          }
#ifdef I8_F2IP
          w[0]=i8_pack4(qv8[0],qv8[1],qv8[2],qv8[3]); w[1]=i8_pack4(qv8[4],qv8[5],qv8[6],qv8[7]);
#endif
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(params->out)+(size_t)ng*Mo+og)=make_uint2(w[0],w[1]);
        }
        return;
      }
      if(!ok) return;
      constexpr int steps=TN*MV/NTH, nstep=NTH/MV;
      int nl=thread_idx/MV;
#if defined(I8_EPI16) && defined(I8_RESPF)
      // -DI8_RESPF=P: the fc2 output loop loads P residual vectors ahead of the stores. out and res are the same buffer (in place), so the compiler cannot move
      //   a load across the preceding store and the loads would be serialized. Each thread reads and writes only its own elements, so loading first gives the same result.
      if constexpr(E16 && !FC1){
        constexpr int P=I8_RESPF; static_assert(steps%P==0,"I8_RESPF must divide steps");
        const __half2* b2=reinterpret_cast<const __half2*>(&bb);
        CUTLASS_PRAGMA_UNROLL
        for(int i0=0;i0<steps;i0+=P){
          uint4 rv[P];
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){ const int ng=n0+nl+(i0+p)*nstep; rv[p]=(ng<Nr)? *reinterpret_cast<const uint4*>(params->res+(size_t)ng*M+mg) : make_uint4(0,0,0,0); }
          CUTLASS_PRAGMA_UNROLL
          for(int p=0;p<P;++p){
            const int nlp=nl+(i0+p)*nstep, ng=n0+nlp;
            if(ng<Nr){
              const uint4 hv=*reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(t)+off(mv*V,nlp)); const __half2* h2=reinterpret_cast<const __half2*>(&hv);
              const __half2* r2=reinterpret_cast<const __half2*>(&rv[p]);
              uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
              CUTLASS_PRAGMA_UNROLL
              for(int e=0;e<4;++e) o2[e]=__hadd2(r2[e],__hadd2(h2[e],b2[e]));
              *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(params->out)+(size_t)ng*M+mg)=o;
            }
          }
        }
        return;
      }
#endif
#pragma unroll (FC1 ? 1 : steps)
      for(int i=0;i<steps;++i,nl+=nstep){
        const int ng=n0+nl;
        if(ng>=Nr) break;
#ifdef I8_EPI16
        if constexpr(E16 && !FC1){
          const uint4 hv=*reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(t)+off(mv*V,nl)); const __half2* h2=reinterpret_cast<const __half2*>(&hv);
          const uint4 rv=*reinterpret_cast<const uint4*>(params->res+(size_t)ng*M+mg);
          const __half2* r2=reinterpret_cast<const __half2*>(&rv); const __half2* b2=reinterpret_cast<const __half2*>(&bb);
          uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<4;++e) o2[e]=__hadd2(r2[e],__hadd2(h2[e],b2[e]));
          *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(params->out)+(size_t)ng*M+mg)=o;
          continue;
        }
#endif
        const float* q=t+off(mv*V,nl);
        float a[8]; *reinterpret_cast<float4*>(a)=*reinterpret_cast<const float4*>(q); *reinterpret_cast<float4*>(a+4)=*reinterpret_cast<const float4*>(q+4);
        if constexpr(FC1){
          const float qi=params->qinv; uint32_t w[2]={0,0};
          CUTLASS_PRAGMA_UNROLL
#ifdef I8_F2IP
          { float qv[8];
            CUTLASS_PRAGMA_UNROLL
            for(int e=0;e<8;++e) qv[e]=i8_gelu_q(a[e],sc[e],bf[e],qi);
            w[0]=i8_pack4(qv[0],qv[1],qv[2],qv[3]); w[1]=i8_pack4(qv[4],qv[5],qv[6],qv[7]); }
#else
          for(int e=0;e<8;++e) w[e/4]|=uint32_t(i8_f2s8(i8_gelu_q(a[e],sc[e],bf[e],qi))&0xff)<<(8*(e%4));
#endif
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(params->out)+(size_t)ng*M+mg)=make_uint2(w[0],w[1]);
        } else {
#ifdef I8_FC2ONLY
          // -DI8_FC2ONLY: only f16(acc*s) + bias (f16), no residual (residual + LN are done by the next TensorRT kernel).
          const __half2* b2=reinterpret_cast<const __half2*>(&bb);
          uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<4;++e) o2[e]=__hadd2(__floats2half2_rn(__fmul_rn(a[2*e],sc[2*e]),__fmul_rn(a[2*e+1],sc[2*e+1])),b2[e]);
#else
          const uint4 rv=*reinterpret_cast<const uint4*>(params->res+(size_t)ng*M+mg);
          const __half2* r2=reinterpret_cast<const __half2*>(&rv); const __half2* b2=reinterpret_cast<const __half2*>(&bb);
          uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
          CUTLASS_PRAGMA_UNROLL
          for(int e=0;e<4;++e) o2[e]=__hadd2(r2[e],__hadd2(__floats2half2_rn(__fmul_rn(a[2*e],sc[2*e]),__fmul_rn(a[2*e+1],sc[2*e+1])),b2[e]));
#endif
          *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(params->out)+(size_t)ng*M+mg)=o;
        }
      }
    }
    Params const* params; float* t; int warp,lane;
  };
  using K=typename std::conditional<DN,cutlass::gemm::kernel::DenseGemmWithEpilogueVisitor<Mma,Epi,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>>,
      cutlass::gemm::kernel::SparseGemmWithEpilogueVisitorSplitK<Mma,Epi,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>>>::type;
};
#ifdef I8_GLU
#ifdef FC1_DIRECT
#error "I8_GLU requires the shared-memory epilogue (without FC1_DIRECT)"
#endif
constexpr bool I8_GLU_B=true; constexpr int I8_R1=2;   // fc1 rows = 2h (gate, up)
#else
constexpr bool I8_GLU_B=false; constexpr int I8_R1=1;
#endif
#ifdef I8_RMS
constexpr bool I8_RMS_B=true;    // RMSNorm instead of LN2 (mean 0, gamma = 1+w, beta = 0), Gemma
#else
constexpr bool I8_RMS_B=false;
#endif
using I8C1=I8Cfg<TB1_M,TB1_N,WP1_M,WP1_N,ST1,true,MLP_K1,false,I8_GLU_B>;
#ifdef FC2_DENSE2
#if defined(I8_TK2) && defined(I8_EPI16)   // dense control variant + f16 epilogue (half the shared memory)
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2,true,false,I8_TK2,true>;
#elif defined(I8_TK2)   // K tile of the dense control variant
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2,true,false,I8_TK2>;
#else
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2,true>;
#endif
#elif defined(I8_TK2) || defined(I8_EPI16)   // fc2 occupancy options
#ifndef I8_TK2
#define I8_TK2 128
#endif
#ifdef I8_EPI16
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2,false,false,I8_TK2,true>;
#else
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2,false,false,I8_TK2,false>;
#endif
#else
using I8C2=I8Cfg<TB2_M,TB2_N,WP2_M,WP2_N,ST2,false,MLP_K2>;
#endif
#ifdef I8_PROJ
// -DI8_PROJ: attention projection (dense INT8 D x D) + bias + residual inside the plugin, replacing the TensorRT f32-output GEMM and its
//   separate cast/bias/residual kernel. x1 is written directly with the same epilogue as fc2 (f16(acc*s) + bias, + residual).
//   The main loop is the same CUTLASS dense loop as the FC2_DENSE2 variant (mma 16x8x32 INT8). Tiles TB3_* WP3_* ST3 (default 128x64, warp 64x32, 2 stages).
#ifndef TB3_M
#define TB3_M 128
#define WP3_M 64
#define TB3_N 64
#define WP3_N 32
#endif
#ifndef ST3
#define ST3 2
#endif
using I8C3=I8Cfg<TB3_M,TB3_N,WP3_M,WP3_N,ST3,false,MLP_K1,true>;
#endif

// LN2 + Q (TRT __myl_CasMeaSubMulMeaAddSqrDivMulCasMulAddCasMulMinMaxRouCas, cap_I8St/m0041):
//   D/8 threads per row, 8 f16 each. sum -> mean -> sum (x-mean)^2 -> var + eps -> r = 1/sqrt (IEEE)
//   -> y = f16((x-mean)*r) -> HFMA2(y, gamma, beta) (f16) -> f32 * (1/s) -> clamp to [-128, 127] -> round -> INT8
//   Q=false writes the f16 z without quantization (y is viewed as __half*, for the f16 output of the next LN1).
template<int D,bool Q=true,bool RMS=false> __global__ void __launch_bounds__(D/8) ln_q(const __half* __restrict__ x,void* __restrict__ yv,const __half* __restrict__ g,const __half* __restrict__ b,float inv,float eps){
  constexpr int T=D/8, NWp=T/32; __shared__ float red[NWp]; __shared__ float bc;
  const int row=blockIdx.x, t=threadIdx.x;
  const uint4 raw=*reinterpret_cast<const uint4*>(x+(size_t)row*D+t*8); const __half2* h2=reinterpret_cast<const __half2*>(&raw);
  float v[8]; for(int e=0;e<4;e++){ float2 f=__half22float2(h2[e]); v[2*e]=f.x; v[2*e+1]=f.y; }
  float s=0.f; for(int e=0;e<8;e++) s=__fadd_rn(s,v[e]);
  for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
  if((t&31)==0) red[t>>5]=s; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=RMS?0.f:a*(1.f/D); } __syncthreads();
  const float mean=bc; float q=0.f;
  for(int e=0;e<8;e++){ v[e]=__fsub_rn(v[e],mean); q=__fmaf_rn(v[e],v[e],q); }
  for(int o=16;o;o>>=1) q+=__shfl_xor_sync(0xffffffff,q,o);
  __syncthreads(); if((t&31)==0) red[t>>5]=q; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=__frcp_rn(__fsqrt_rn(__fadd_rn(a*(1.f/D),eps))); } __syncthreads();
  const float r=bc;
  const uint4 gg=*reinterpret_cast<const uint4*>(g+t*8), bb=*reinterpret_cast<const uint4*>(b+t*8);
  const __half2* g2=reinterpret_cast<const __half2*>(&gg); const __half2* b2=reinterpret_cast<const __half2*>(&bb);
  if constexpr(!Q){
    uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
    for(int e=0;e<4;e++) o2[e]=__hfma2(__floats2half2_rn(__fmul_rn(v[2*e],r),__fmul_rn(v[2*e+1],r)),g2[e],b2[e]);
    *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(yv)+(size_t)row*D+t*8)=o; return;
  }
  int8_t* y=reinterpret_cast<int8_t*>(yv);
  uint32_t w[2]={0,0};
  for(int e=0;e<4;e++){
    const __half2 z=__hfma2(__floats2half2_rn(__fmul_rn(v[2*e],r),__fmul_rn(v[2*e+1],r)),g2[e],b2[e]); const float2 zf=__half22float2(z);
    const float q0=fminf(fmaxf(__fmul_rn(zf.x,inv),-128.f),127.f), q1=fminf(fmaxf(__fmul_rn(zf.y,inv),-128.f),127.f);
    w[e/2]|=(uint32_t(__float2int_rn(q0))&0xff)<<(16*(e%2)); w[e/2]|=(uint32_t(__float2int_rn(q1))&0xff)<<(16*(e%2)+8);
  }
  *reinterpret_cast<uint2*>(y+(size_t)row*D+t*8)=make_uint2(w[0],w[1]);
}

// ln_q_p: for widths where D/8 is not a multiple of 32 (D=384). The thread count is rounded up to a multiple of 32; the extra threads add 0 and do not store. Same arithmetic order as ln_q.
template<int D,bool Q=true,bool RMS=false> __global__ void __launch_bounds__(((D/8+31)/32)*32) ln_q_p(const __half* __restrict__ x,void* __restrict__ yv,const __half* __restrict__ g,const __half* __restrict__ b,float inv,float eps){
  constexpr int T=D/8, NWp=(T+31)/32; __shared__ float red[NWp]; __shared__ float bc;
  const int row=blockIdx.x, t=threadIdx.x; const bool act=t<T;
  const uint4 raw=act? *reinterpret_cast<const uint4*>(x+(size_t)row*D+t*8) : make_uint4(0,0,0,0); const __half2* h2=reinterpret_cast<const __half2*>(&raw);
  float v[8]; for(int e=0;e<4;e++){ float2 f=__half22float2(h2[e]); v[2*e]=f.x; v[2*e+1]=f.y; }
  float s=0.f; for(int e=0;e<8;e++) s=__fadd_rn(s,v[e]);
  for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
  if((t&31)==0) red[t>>5]=s; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=RMS?0.f:a*(1.f/D); } __syncthreads();
  const float mean=bc; float q=0.f;
  for(int e=0;e<8;e++){ v[e]=__fsub_rn(v[e],mean); q=act? __fmaf_rn(v[e],v[e],q) : 0.f; }
  for(int o=16;o;o>>=1) q+=__shfl_xor_sync(0xffffffff,q,o);
  __syncthreads(); if((t&31)==0) red[t>>5]=q; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=__frcp_rn(__fsqrt_rn(__fadd_rn(a*(1.f/D),eps))); } __syncthreads();
  const float r=bc; if(!act) return;
  const uint4 gg=*reinterpret_cast<const uint4*>(g+t*8), bb=*reinterpret_cast<const uint4*>(b+t*8);
  const __half2* g2=reinterpret_cast<const __half2*>(&gg); const __half2* b2=reinterpret_cast<const __half2*>(&bb);
  if constexpr(!Q){
    uint4 o; __half2* o2=reinterpret_cast<__half2*>(&o);
    for(int e=0;e<4;e++) o2[e]=__hfma2(__floats2half2_rn(__fmul_rn(v[2*e],r),__fmul_rn(v[2*e+1],r)),g2[e],b2[e]);
    *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(yv)+(size_t)row*D+t*8)=o; return;
  }
  int8_t* y=reinterpret_cast<int8_t*>(yv);
  uint32_t w[2]={0,0};
  for(int e=0;e<4;e++){
    const __half2 z=__hfma2(__floats2half2_rn(__fmul_rn(v[2*e],r),__fmul_rn(v[2*e+1],r)),g2[e],b2[e]); const float2 zf=__half22float2(z);
    const float q0=fminf(fmaxf(__fmul_rn(zf.x,inv),-128.f),127.f), q1=fminf(fmaxf(__fmul_rn(zf.y,inv),-128.f),127.f);
    w[e/2]|=(uint32_t(__float2int_rn(q0))&0xff)<<(16*(e%2)); w[e/2]|=(uint32_t(__float2int_rn(q1))&0xff)<<(16*(e%2)+8);
  }
  *reinterpret_cast<uint2*>(y+(size_t)row*D+t*8)=make_uint2(w[0],w[1]);
}

#ifdef I8_LNW
// -DI8_LNW: INT8 LN (+Q) with one warp per row (a 128-thread CTA handles 4 rows). No syncthreads or shared memory; gamma/beta are read first.
//   Each lane handles D/128 pieces of 4 f16 (piece c covers columns c*128 + lane*4 .. +3). Same formula as ln_q, but the summation order differs, so mean and var rounding may differ slightly.
template<int D,bool Q=true,bool RMS=false> __global__ void __launch_bounds__(128) ln_q_w(const __half* __restrict__ x,void* __restrict__ yv,const __half* __restrict__ g,const __half* __restrict__ b,float inv,float eps,int N){
  static_assert(D%128==0,"ln_q_w: D must be a multiple of 128");
  constexpr int C=D/128; const int lane=threadIdx.x&31, row=blockIdx.x*4+(threadIdx.x>>5); if(row>=N) return;
  uint2 raw[C], gg[C], bb[C];
#pragma unroll
  for(int c=0;c<C;c++) raw[c]=*reinterpret_cast<const uint2*>(x+(size_t)row*D+c*128+lane*4);
#pragma unroll
  for(int c=0;c<C;c++){ gg[c]=*reinterpret_cast<const uint2*>(g+c*128+lane*4); bb[c]=*reinterpret_cast<const uint2*>(b+c*128+lane*4); }
  float v[4*C];
#pragma unroll
  for(int c=0;c<C;c++){ const __half2* h2=reinterpret_cast<const __half2*>(&raw[c]); for(int e=0;e<2;e++){ float2 f=__half22float2(h2[e]); v[4*c+2*e]=f.x; v[4*c+2*e+1]=f.y; } }
  float s=0.f;
#pragma unroll
  for(int i=0;i<4*C;i++) s=__fadd_rn(s,v[i]);
  for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
  const float mean=RMS?0.f:s*(1.f/D); float q=0.f;
#pragma unroll
  for(int i=0;i<4*C;i++){ v[i]=__fsub_rn(v[i],mean); q=__fmaf_rn(v[i],v[i],q); }
  for(int o=16;o;o>>=1) q+=__shfl_xor_sync(0xffffffff,q,o);
  const float r=__frcp_rn(__fsqrt_rn(__fadd_rn(q*(1.f/D),eps)));
#pragma unroll
  for(int c=0;c<C;c++){
    const __half2* g2=reinterpret_cast<const __half2*>(&gg[c]); const __half2* b2=reinterpret_cast<const __half2*>(&bb[c]);
    if constexpr(!Q){
      uint2 o; __half2* o2=reinterpret_cast<__half2*>(&o);
      for(int e=0;e<2;e++) o2[e]=__hfma2(__floats2half2_rn(__fmul_rn(v[4*c+2*e],r),__fmul_rn(v[4*c+2*e+1],r)),g2[e],b2[e]);
      *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(yv)+(size_t)row*D+c*128+lane*4)=o;
    } else {
      uint32_t w=0;
      for(int e=0;e<2;e++){
        const __half2 z=__hfma2(__floats2half2_rn(__fmul_rn(v[4*c+2*e],r),__fmul_rn(v[4*c+2*e+1],r)),g2[e],b2[e]); const float2 zf=__half22float2(z);
        const float q0=fminf(fmaxf(__fmul_rn(zf.x,inv),-128.f),127.f), q1=fminf(fmaxf(__fmul_rn(zf.y,inv),-128.f),127.f);
        w|=(uint32_t(__float2int_rn(q0))&0xff)<<(16*e); w|=(uint32_t(__float2int_rn(q1))&0xff)<<(16*e+8);
      }
      *reinterpret_cast<uint32_t*>(reinterpret_cast<int8_t*>(yv)+(size_t)row*D+c*128+lane*4)=w;
    }
  }
}
#endif

#ifdef I8_RADD
// -DI8_RADD: the residual add is moved into the LN2 kernel. s = x + p (f16 add, same rounding as TensorRT) is written to sout (used as the fc2 residual),
//   and the same arithmetic as ln_q (same order) is applied to s.
// radd=2: p is f32 (projection GEMM output before bias) and pb (f16 projection bias) is added: s = x + (f16(p) + pb).
template<int D,bool PF=false> __global__ void __launch_bounds__(D/8) ln_q_add(const __half* __restrict__ x,const void* __restrict__ ppv,const __half* __restrict__ pb,__half* __restrict__ sout,int8_t* __restrict__ y,const __half* __restrict__ g,const __half* __restrict__ b,float inv,float eps){
  constexpr int T=D/8, NWp=T/32; __shared__ float red[NWp]; __shared__ float bc;
  const int row=blockIdx.x, t=threadIdx.x;
  const uint4 rx=*reinterpret_cast<const uint4*>(x+(size_t)row*D+t*8);
  const __half2* x2=reinterpret_cast<const __half2*>(&rx);
  uint4 rs; __half2* h2=reinterpret_cast<__half2*>(&rs);
  if constexpr(PF){
    const float* pf=reinterpret_cast<const float*>(ppv)+(size_t)row*D+t*8;
    const float4 f0=*reinterpret_cast<const float4*>(pf), f1=*reinterpret_cast<const float4*>(pf+4);
    const uint4 rb=*reinterpret_cast<const uint4*>(pb+t*8); const __half2* b2p=reinterpret_cast<const __half2*>(&rb);
    const __half2 c[4]={__floats2half2_rn(f0.x,f0.y),__floats2half2_rn(f0.z,f0.w),__floats2half2_rn(f1.x,f1.y),__floats2half2_rn(f1.z,f1.w)};
    for(int e=0;e<4;e++) h2[e]=__hadd2(x2[e],__hadd2(c[e],b2p[e]));
  } else {
    const uint4 rp=*reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(ppv)+(size_t)row*D+t*8); const __half2* p2=reinterpret_cast<const __half2*>(&rp);
    for(int e=0;e<4;e++) h2[e]=__hadd2(x2[e],p2[e]);
  }
  *reinterpret_cast<uint4*>(sout+(size_t)row*D+t*8)=rs;
  float v[8]; for(int e=0;e<4;e++){ float2 f=__half22float2(h2[e]); v[2*e]=f.x; v[2*e+1]=f.y; }
  float s=0.f; for(int e=0;e<8;e++) s=__fadd_rn(s,v[e]);
  for(int o=16;o;o>>=1) s+=__shfl_xor_sync(0xffffffff,s,o);
  if((t&31)==0) red[t>>5]=s; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=a*(1.f/D); } __syncthreads();
  const float mean=bc; float q=0.f;
  for(int e=0;e<8;e++){ v[e]=__fsub_rn(v[e],mean); q=__fmaf_rn(v[e],v[e],q); }
  for(int o=16;o;o>>=1) q+=__shfl_xor_sync(0xffffffff,q,o);
  __syncthreads(); if((t&31)==0) red[t>>5]=q; __syncthreads();
  if(t==0){ float a=0.f; for(int i=0;i<NWp;i++) a+=red[i]; bc=__frcp_rn(__fsqrt_rn(__fadd_rn(a*(1.f/D),eps))); } __syncthreads();
  const float r=bc;
  const uint4 gg=*reinterpret_cast<const uint4*>(g+t*8), bb=*reinterpret_cast<const uint4*>(b+t*8);
  const __half2* g2=reinterpret_cast<const __half2*>(&gg); const __half2* b2=reinterpret_cast<const __half2*>(&bb);
  uint32_t w[2]={0,0};
  for(int e=0;e<4;e++){
    const __half2 z=__hfma2(__floats2half2_rn(__fmul_rn(v[2*e],r),__fmul_rn(v[2*e+1],r)),g2[e],b2[e]); const float2 zf=__half22float2(z);
    const float q0=fminf(fmaxf(__fmul_rn(zf.x,inv),-128.f),127.f), q1=fminf(fmaxf(__fmul_rn(zf.y,inv),-128.f),127.f);
    w[e/2]|=(uint32_t(__float2int_rn(q0))&0xff)<<(16*(e%2)); w[e/2]|=(uint32_t(__float2int_rn(q1))&0xff)<<(16*(e%2)+8);
  }
  *reinterpret_cast<uint2*>(y+(size_t)row*D+t*8)=make_uint2(w[0],w[1]);
}
#endif

template<class C> struct SpW {   // 2:4 packed weights + metadata (packed at run time)
  using EE=typename C::Mma::ElementE; using LE=typename C::Mma::LayoutE;
  cutlass::HostTensor<int8_t,LA> A; cutlass::HostTensor<EE,LE> E; int M=0, K=0;
  int init(const int8_t* W,int M_,int K_){
    M=M_; K=K_; constexpr int kSp=C::K::kSparse, kEpE=C::K::kElementsPerElementE; const int Kc=K/kSp, Ke=K/kSp/kEpE;
    A.reset({M,Kc}); E.reset({M,Ke}); cutlass::HostTensor<EE,LA> Erm({M,Ke}); const int npw=int(sizeof(EE)*2);
    for(int m=0;m<M;m++) for(int g=0;g<K/4;g++){
      const int8_t* w=W+(size_t)m*K+g*4; int id[2], c=0;
      for(int i=0;i<4;i++) if(w[i]){ if(c==2) return -2; id[c++]=i; }
      for(int i=0;i<4&&c<2;i++){ bool u=false; for(int k=0;k<c;k++) u|=id[k]==i; if(!u) id[c++]=i; }
      if(id[0]>id[1]) std::swap(id[0],id[1]);
      A.host_data()[(size_t)m*Kc+g*2]=w[id[0]]; A.host_data()[(size_t)m*Kc+g*2+1]=w[id[1]];
      EE& e=Erm.host_data()[(size_t)m*Ke+g/npw]; if(g%npw==0) e=0;
      e|=EE(id[0]|(id[1]<<2))<<(4*(g%npw));
    }
    cutlass::reorder_meta(E.host_ref(),Erm.host_ref(),{M,0,Ke}); A.sync_device(); E.sync_device();
    const int smem=int(sizeof(typename C::K::SharedStorage));
    if(smem>=(48<<10) && cudaFuncSetAttribute(cutlass::Kernel<typename C::K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -3;
    return 0;
  }
  void run(const int8_t* x,int N,typename C::Epi::FusionCallbacks::Arguments args,cudaStream_t st){
    using KK=typename C::K; cutlass::gemm::GemmCoord prob{M,N,K}; cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1> sw;
    auto gs=sw.get_tiled_shape(prob,{C::TB::kM,C::TB::kN,C::TB::kK},1);
    typename KK::Params p(prob,gs,typename C::Mma::IteratorA::TensorRef(A.device_data(),A.layout()),
                          typename C::Mma::IteratorB::TensorRef(const_cast<int8_t*>(x),cutlass::layout::ColumnMajor(K)),
                          typename C::Mma::IteratorE::TensorRef(E.device_data(),E.layout()),args);
    cutlass::Kernel<KK><<<sw.get_grid_shape(gs),KK::kThreadCount,int(sizeof(typename KK::SharedStorage)),st>>>(p);
  }
};

template<class C> struct DnW {   // dense weights (FC2_DENSE2 control variant): the 2:4 values including zeros
  cutlass::HostTensor<int8_t,LA> A; int M=0, K=0;
  int init(const int8_t* W,int M_,int K_){
    M=M_; K=K_; A.reset({M,K}); memcpy(A.host_data(),W,(size_t)M*K); A.sync_device();
    const int smem=int(sizeof(typename C::K::SharedStorage));
    if(smem>=(48<<10) && cudaFuncSetAttribute(cutlass::Kernel<typename C::K>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return -3;
    return 0;
  }
  void run(const int8_t* x,int N,typename C::Epi::FusionCallbacks::Arguments args,cudaStream_t st){
    using KK=typename C::K; cutlass::gemm::GemmCoord prob{M,N,K}; cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1> sw;
    auto gs=sw.get_tiled_shape(prob,{C::TB::kM,C::TB::kN,C::TB::kK},1);
    typename KK::Params p(prob,gs,typename C::Mma::IteratorA::TensorRef(A.device_data(),A.layout()),
                          typename C::Mma::IteratorB::TensorRef(const_cast<int8_t*>(x),cutlass::layout::ColumnMajor(K)),args);
    cutlass::Kernel<KK><<<sw.get_grid_shape(gs),KK::kThreadCount,int(sizeof(typename KK::SharedStorage)),st>>>(p);
  }
};
struct I8Mlp {
#ifdef FC2_DENSE2
  SpW<I8C1> w1; DnW<I8C2> w2; int D=0, Hd=0;
#else
  SpW<I8C1> w1; SpW<I8C2> w2; int D=0, Hd=0;
#endif
  float *a1=nullptr, *b1=nullptr, *s2=nullptr; __half* b2=nullptr; float qinv=0.f;
  int8_t* H=nullptr; int Hcap=0;
  // W1: int8 [Hd, D], al1: f32 [Hd] (fc1 act_scale*w_scale), bi1: f32 [Hd], qinv: 1/fc2 act_scale, W2: int8 [D, Hd], s2: f32 [D], bi2: f16 [D]
  int init(const int8_t* W1,const float* al1,const float* bi1,float qinv_,const int8_t* W2,const float* sc2,const __half* bi2,int D_,int Hd_){
    D=D_; Hd=Hd_; qinv=qinv_;
#if defined(MLOOP_OPT) && defined(MLOOP_CLD)
    if(D!=MLP_K1 || Hd!=MLP_K2) return -9;   // ld of CLD is a compile-time constant
#endif
#ifdef FC1_DIRECT
    std::vector<int8_t> W1p((size_t)Hd*D);   // stored row l (l = s*8+g inside a group of 64 rows) <- original channel g*8+s
    for(int r=0;r<Hd;r++){ const int b=r/64*64, l=r%64, src=b+(l%8)*8+l/8; memcpy(&W1p[(size_t)r*D],W1+(size_t)src*D,D); }
    if(int r=w1.init(W1p.data(),Hd,D)) return r;
#else
    if(int r=w1.init(W1,I8_R1*Hd,D)) return r;
#endif
#ifdef I8_FC2_DIRECT   // fc2 row permutation (same rule as FC1_DIRECT). 2:4 is along K, so permuting rows keeps it
    { std::vector<int8_t> W2p((size_t)D*Hd);
#if WP2_M==32   // warp M 32: groups of 32 rows (l = s*8+g <-> original g*4+s)
      for(int r=0;r<D;r++){ const int b=r/32*32, l=r%32, src=b+(l%8)*4+l/8; memcpy(&W2p[(size_t)r*Hd],W2+(size_t)src*Hd,Hd); }
#else
      for(int r=0;r<D;r++){ const int b=r/64*64, l=r%64, src=b+(l%8)*8+l/8; memcpy(&W2p[(size_t)r*Hd],W2+(size_t)src*Hd,Hd); }
#endif
      if(int r=w2.init(W2p.data(),D,Hd)) return r; }
#else
    if(int r=w2.init(W2,D,Hd)) return r;
#endif
    cudaMalloc(&a1,I8_R1*Hd*4); cudaMalloc(&b1,I8_R1*Hd*4); cudaMalloc(&s2,D*4); cudaMalloc(&b2,D*2);
    cudaMemcpy(a1,al1,I8_R1*Hd*4,cudaMemcpyHostToDevice); cudaMemcpy(b1,bi1,I8_R1*Hd*4,cudaMemcpyHostToDevice);
    cudaMemcpy(s2,sc2,D*4,cudaMemcpyHostToDevice); cudaMemcpy(b2,bi2,D*2,cudaMemcpyHostToDevice);
    return 0;
  }
#ifdef I8_FC2ONLY
  int run_fc2(const int8_t* h,__half* out,int N,cudaStream_t st){
    typename I8C2::Epi::FusionCallbacks::Arguments g2; g2.out=out; g2.scale=s2; g2.biash=b2; g2.res=nullptr; g2.M=D; g2.N=N;
    w2.run(h,N,g2,st);
    const cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess) fprintf(stderr,"i8mlp fc2 launch: %s\n",cudaGetErrorString(e));
    return e==cudaSuccess? 0 : -1;
  }
#endif
  // x: INT8 [N, D], res, out: f16 [N, D]
  int run(const int8_t* x,const __half* res,__half* out,int N,cudaStream_t st,int8_t* Hext=nullptr){
    int8_t* Hs=Hext;
    if(!Hs && N>Hcap){ if(H) cudaFree(H); Hcap=(N+63)/64*64; if(cudaMalloc(&H,(size_t)Hcap*Hd)!=cudaSuccess) return -1; }
    if(!Hs) Hs=H;
    typename I8C1::Epi::FusionCallbacks::Arguments g1; g1.out=Hs; g1.scale=a1; g1.biasf=b1; g1.qinv=qinv; g1.M=I8_R1*Hd; g1.N=N;
    w1.run(x,N,g1,st);
    typename I8C2::Epi::FusionCallbacks::Arguments g2; g2.out=out; g2.scale=s2; g2.biash=b2; g2.res=res; g2.M=D; g2.N=N;
    w2.run(Hs,N,g2,st);
    const cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess) fprintf(stderr,"i8mlp launch: %s\n",cudaGetErrorString(e));
    return e==cudaSuccess? 0 : -1;
  }
  // Including LN2: x1 (f16 [N, D], also the residual) -> out = x1 + MLP(LN2(x1)). ws = N*D (INT8 X) + N*H (INT8 H)
  __half *lg=nullptr, *lb=nullptr; float linv=0.f, leps=1e-6f;
  int init_ln(const __half* g,const __half* b,float inv,float eps){ linv=inv; leps=eps; cudaMalloc(&lg,D*2); cudaMalloc(&lb,D*2);
    cudaMemcpy(lg,g,D*2,cudaMemcpyHostToDevice); cudaMemcpy(lb,b,D*2,cudaMemcpyHostToDevice); return (D==1024||D==768||D==2048||(MLP_K1==384&&D==384)||(MLP_K1==1280&&D==1280))? 0 : -5; }
  int run_ln(const __half* x1,__half* out,int N,cudaStream_t st,int8_t* ws,void* z=nullptr,bool zq=true){   // z: next LN1 output (zq: INT8 quantized, otherwise f16)
    const size_t n1=(size_t)(N+TB1_N-1)/TB1_N*TB1_N;   // B predicates skipped: fc1 reads X8 and fc2 reads H up to a tile multiple of rows
    int8_t* X8=ws; int8_t* Hs=ws+((n1*D+255)/256)*256;
#ifdef I8_LNW
    ln_q_w<MLP_K1,true,I8_RMS_B><<<(N+3)/4,128,0,st>>>(x1,X8,lg,lb,linv,leps,N);
#else
    if constexpr(MLP_K1==384){ ln_q_p<384,true,I8_RMS_B><<<N,64,0,st>>>(x1,X8,lg,lb,linv,leps); } else if constexpr(MLP_K1==1280){ ln_q<1280,true,I8_RMS_B><<<N,160,0,st>>>(x1,X8,lg,lb,linv,leps); } else   // widths 384 and 1280 are instantiated only in their own builds
    if constexpr(MLP_K1==2048){ ln_q<2048,true,I8_RMS_B><<<N,256,0,st>>>(x1,X8,lg,lb,linv,leps); } else   // width 2048 (Gemma) is instantiated only in its own build
    if(D==1024) ln_q<1024,true,I8_RMS_B><<<N,128,0,st>>>(x1,X8,lg,lb,linv,leps); else ln_q<768,true,I8_RMS_B><<<N,96,0,st>>>(x1,X8,lg,lb,linv,leps);
#endif
    const int r=run(X8,x1,out,N,st,Hs); if(r||!z) return r;
    // Next block LN1 (+ quantization of the QKV input). Same place as MLP_LN1 in the FP16 path: the MLP output out is read back and normalized once more.
#ifdef I8_LNW
    if(zq) ln_q_w<MLP_K1,true><<<(N+3)/4,128,0,st>>>(out,z,l1g,l1b,l1inv,l1eps,N); else ln_q_w<MLP_K1,false><<<(N+3)/4,128,0,st>>>(out,z,l1g,l1b,l1inv,l1eps,N);
#else
    if constexpr(MLP_K1==384){ if(zq) ln_q_p<384,true><<<N,64,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); else ln_q_p<384,false><<<N,64,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); } else
    if constexpr(MLP_K1==1280){ if(zq) ln_q<1280,true><<<N,160,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); else ln_q<1280,false><<<N,160,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); } else
    if(D==1024){ if(zq) ln_q<1024,true><<<N,128,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); else ln_q<1024,false><<<N,128,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); }
    else       { if(zq) ln_q<768,true><<<N,96,0,st>>>(out,z,l1g,l1b,l1inv,l1eps);  else ln_q<768,false><<<N,96,0,st>>>(out,z,l1g,l1b,l1inv,l1eps); }
#endif
    return cudaGetLastError()==cudaSuccess? 0 : -1; }
#ifdef I8_RADD
  // x (residual) + p (attention projection output) -> s written to out (fc2 reads the same out as the residual and writes in place: per element the same thread reads, then writes)
  int run_ln_add(const __half* x,const __half* p,__half* out,int N,cudaStream_t st,int8_t* ws){
    const size_t n1=(size_t)(N+TB1_N-1)/TB1_N*TB1_N; int8_t* X8=ws; int8_t* Hs=ws+((n1*D+255)/256)*256;
    if(D==1024) ln_q_add<1024><<<N,128,0,st>>>(x,p,nullptr,out,X8,lg,lb,linv,leps); else if(D==768) ln_q_add<768><<<N,96,0,st>>>(x,p,nullptr,out,X8,lg,lb,linv,leps); else return -5;
    return run(X8,out,out,N,st,Hs); }
  __half* pb=nullptr;   // radd=2: proj bias (f16 [D])
  int init_pbias(const __half* b){ cudaMalloc(&pb,D*2); cudaMemcpy(pb,b,D*2,cudaMemcpyHostToDevice); return 0; }
  int run_ln_addf(const __half* x,const float* p,__half* out,int N,cudaStream_t st,int8_t* ws){
    const size_t n1=(size_t)(N+TB1_N-1)/TB1_N*TB1_N; int8_t* X8=ws; int8_t* Hs=ws+((n1*D+255)/256)*256;
    if(D==1024) ln_q_add<1024,true><<<N,128,0,st>>>(x,p,pb,out,X8,lg,lb,linv,leps); else if(D==768) ln_q_add<768,true><<<N,96,0,st>>>(x,p,pb,out,X8,lg,lb,linv,leps); else return -5;
    return run(X8,out,out,N,st,Hs); }
#endif
  // next LN1: gamma, beta (f16), inv = 1/QKV act_scale (used only when zq=1)
  __half *l1g=nullptr, *l1b=nullptr; float l1inv=0.f, l1eps=1e-6f;
  int init_ln1(const __half* g,const __half* b,float inv,float eps){ l1inv=inv; l1eps=eps; cudaMalloc(&l1g,D*2); cudaMalloc(&l1b,D*2);
    cudaMemcpy(l1g,g,D*2,cudaMemcpyHostToDevice); cudaMemcpy(l1b,b,D*2,cudaMemcpyHostToDevice); return 0; }
#ifdef I8_PROJ
  DnW<I8C3> w3; float* s3=nullptr; __half* b3=nullptr;
  // W3: int8 [D, D] (out x in), sc3: f32 [D] (proj act_scale * w_scale), bi3: f16 [D]
  int init_proj(const int8_t* W3,const float* sc3,const __half* bi3){ if(int r=w3.init(W3,D,D)) return r;
    cudaMalloc(&s3,D*4); cudaMalloc(&b3,D*2); cudaMemcpy(s3,sc3,D*4,cudaMemcpyHostToDevice); cudaMemcpy(b3,bi3,D*2,cudaMemcpyHostToDevice); return 0; }
  // x: block input (residual, f16 [N, D]), a8: projection input (INT8 [N, D]) -> out = x1 = x + proj(a8), then LN2 through the residual on that out (fc2 in place)
  int run_proj(const __half* x,const int8_t* a8,__half* out,int N,cudaStream_t st,int8_t* ws){
    typename I8C3::Epi::FusionCallbacks::Arguments g3; g3.out=out; g3.scale=s3; g3.biash=b3; g3.res=x; g3.M=D; g3.N=N;
    w3.run(a8,N,g3,st); return run_ln(out,out,N,st,ws); }
#endif
  ~I8Mlp(){ if(lg) cudaFree(lg); if(lb) cudaFree(lb); if(l1g) cudaFree(l1g); if(l1b) cudaFree(l1b); for(void* p:{(void*)a1,(void*)b1,(void*)s2,(void*)b2,(void*)H}) if(p) cudaFree(p); }
};
#ifdef I8_TEST
#include <random>
#include <algorithm>
#include <cmath>
// Standalone test: compares with a host reference (same arithmetic order; tanh is std::tanh, which differs from the MUFU.TANH approximation, so fc1 INT8 may differ by +-1) and times the MLP (24 instances in rotation)
int main(int argc, char** argv) {
  const int D = atoi(argv[1]), Hd = atoi(argv[2]), N = atoi(argv[3]), NW = 24;
  std::mt19937 rng(3); std::uniform_int_distribution<int> u(-60, 60);
  auto mk = [&](int M, int K) { std::vector<int8_t> W((size_t)M * K, 0);
    for (int m = 0; m < M; m++) for (int g = 0; g < K / 4; g++) { int a = rng() % 4, b = rng() % 4; while (b == a) b = rng() % 4;
      W[(size_t)m * K + g * 4 + a] = int8_t(u(rng)); W[(size_t)m * K + g * 4 + b] = int8_t(u(rng)); } return W; };
  std::vector<float> al1(Hd), bi1(Hd), sc2(D); std::vector<__half> bi2(D);
  for (int m = 0; m < Hd; m++) { al1[m] = 2e-4f * (1 + m % 5); bi1[m] = 0.02f * (m % 11) - 0.1f; }
  for (int m = 0; m < D; m++) { sc2[m] = 1e-4f * (1 + m % 7); bi2[m] = __float2half(0.01f * (m % 13) - 0.05f); }
  const float qinv = 1.f / 0.02f;
  std::vector<I8Mlp> ops(NW); std::vector<int8_t> W1, W2;
  for (int w = 0; w < NW; w++) { auto a = mk(Hd, D), b = mk(D, Hd);
    if (int r = ops[w].init(a.data(), al1.data(), bi1.data(), qinv, b.data(), sc2.data(), bi2.data(), D, Hd)) { printf("init failed %d\n", r); return 1; }
    if (!w) { W1 = a; W2 = b; } }
  std::vector<int8_t> x((size_t)N * D); for (auto& v : x) v = int8_t(u(rng));
  std::vector<__half> r((size_t)N * D); for (auto& v : r) v = __float2half(float(u(rng)) / 16);
  int8_t* dx; __half *dr, *dy; cudaMalloc(&dx, x.size() + (size_t)128 * D); cudaMemset(dx, 0, x.size() + (size_t)128 * D); /* without B predicates, rows are read up to a tile multiple */ cudaMalloc(&dr, r.size() * 2); cudaMalloc(&dy, r.size() * 2);
  cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice); cudaMemcpy(dr, r.data(), r.size() * 2, cudaMemcpyHostToDevice);
  if (ops[0].run(dx, dr, dy, N, 0) || cudaDeviceSynchronize() != cudaSuccess) { printf("run error %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  std::vector<int8_t> h((size_t)N * Hd); cudaMemcpy(h.data(), ops[0].H, h.size(), cudaMemcpyDeviceToHost);
  std::vector<__half> y(r.size()); cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost);
  long d1 = 0, d1big = 0, d2 = 0;
  for (int n = 0; n < N; n++) for (int m = 0; m < Hd; m++) {   // fc1: reference (exact tanh)
    long acc = 0; for (int k = 0; k < D; k++) acc += long(W1[(size_t)m * D + k]) * x[(size_t)n * D + k];
    float xx = float(acc) * al1[m] + bi1[m]; float uu = (xx * 0.035677425563335418701f * xx + 0.79788500070571899414f) * xx;
    float g = (std::tanh(uu) * xx + xx) * 0.5f * qinv; int q = int(std::nearbyint(g)); q = std::max(-128, std::min(127, q));
    int dd = std::abs(q - h[(size_t)n * Hd + m]); d1 += dd != 0; d1big += dd > 1; }
  auto hadd = [](__half p, __half q) { return __float2half_rn(__half2float(p) + __half2float(q)); };
  for (int n = 0; n < N; n++) for (int m = 0; m < D; m++) {   // fc2: bit comparison with the GPU H as input
    long acc = 0; for (int k = 0; k < Hd; k++) acc += long(W2[(size_t)m * Hd + k]) * h[(size_t)n * Hd + k];
    __half o = hadd(r[(size_t)n * D + m], hadd(__float2half_rn(float(acc) * sc2[m]), bi2[m]));
    d2 += __half2float(o) != __half2float(y[(size_t)n * D + m]); }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); std::vector<float> v;
  for (int i = 0; i < 48; i++) ops[i % NW].run(dx, dr, dy, N, 0);
  for (int rep = 0; rep < 5; rep++) { cudaEventRecord(a); for (int i = 0; i < NW * 20; i++) ops[i % NW].run(dx, dr, dy, N, 0);
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms * 1000.f / (NW * 20)); }
  std::sort(v.begin(), v.end());
  printf("D %d H %d N %d | fc1 %dx%d s%d, fc2 %dx%d s%d | fc1 INT8 diff %ld (|d|>1: %ld) / %ld, fc2 bit diff %ld | MLP %.2f us\n", D, Hd, N,
         TB1_M, TB1_N, ST1, TB2_M, TB2_N, ST2, d1, d1big, (long)N * Hd, d2, v[2]);
  return 0;
}
#else
extern "C" I8Mlp* i8mlp_create(const int8_t* W1, const float* a1, const float* b1, float qinv, const int8_t* W2, const float* s2, const __half* b2, int D, int Hd) {
  auto* o = new I8Mlp; int r = o->init(W1, a1, b1, qinv, W2, s2, b2, D, Hd); if (r) { fprintf(stderr, "i8mlp init failed %d\n", r); delete o; return nullptr; } return o; }
extern "C" int i8mlp_run(I8Mlp* o, const int8_t* x, const __half* res, __half* out, int N, cudaStream_t st, void* ws) { return o->run(x, res, out, N, st, (int8_t*)ws); }
extern "C" void i8mlp_destroy(I8Mlp* o) { delete o; }
#ifdef I8_FC2ONLY
// fc2 only (h = INT8 [N, H] = output of the TensorRT fc1+GELU+Q, out = f16 [N, D] = f16(acc*s2) + b2)
extern "C" int i8mlp_run_fc2(I8Mlp* o, const int8_t* h, __half* out, int N, cudaStream_t st) { return o->run_fc2(h, out, N, st); }
#endif
extern "C" int i8mlp_init_ln(I8Mlp* o, const __half* g, const __half* b, float inv, float eps) { return o->init_ln(g, b, inv, eps); }
extern "C" int i8mlp_init_ln1(I8Mlp* o,const __half* g,const __half* b,float inv,float eps){ return o->init_ln1(g,b,inv,eps); }
extern "C" int i8mlp_run_ln1(I8Mlp* o,const __half* x1,__half* out,void* z,int zq,int N,cudaStream_t st,void* ws){ return o->run_ln(x1,out,N,st,(int8_t*)ws,z,zq!=0); }
extern "C" int i8mlp_run_ln(I8Mlp* o, const __half* x1, __half* out, int N, cudaStream_t st, void* ws) { return o->run_ln(x1, out, N, st, (int8_t*)ws); }
#ifdef I8_PROJ
extern "C" int i8mlp_init_proj(I8Mlp* o, const int8_t* W3, const float* s3, const __half* b3) { return o->init_proj(W3, s3, b3); }
extern "C" int i8mlp_run_proj(I8Mlp* o, const __half* x, const int8_t* a8, __half* out, int N, cudaStream_t st, void* ws) { return o->run_proj(x, a8, out, N, st, (int8_t*)ws); }
#endif
#ifdef I8_RADD
extern "C" int i8mlp_run_ln_add(I8Mlp* o, const __half* x, const __half* p, __half* out, int N, cudaStream_t st, void* ws) { return o->run_ln_add(x, p, out, N, st, (int8_t*)ws); }
extern "C" int i8mlp_init_pbias(I8Mlp* o, const __half* b) { return o->init_pbias(b); }
extern "C" int i8mlp_run_ln_addf(I8Mlp* o, const __half* x, const float* p, __half* out, int N, cudaStream_t st, void* ws) { return o->run_ln_addf(x, p, out, N, st, (int8_t*)ws); }
#endif
#endif
#endif   // MLP_INT8
