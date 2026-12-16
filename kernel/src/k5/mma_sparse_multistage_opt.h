/***************************************************************************************************
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Template for a double-buffered threadblock-scoped GEMM kernel.
*/

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/threadblock/mma_sparse_base.h"
#include "cutlass/gemm/threadblock/mma_sparse_multistage.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace gemm {
namespace threadblock {

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Structure to compute the matrix product targeting CUDA cores and SIMT math
/// instructions.
template <
    /// Size of the Gemm problem - concept: gemm::GemmShape<>
    typename Shape_,
    /// Iterates over tiles of A operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorA_,
    /// Iterates over tiles of A operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorA_,
    /// Cache operation for operand A
    cutlass::arch::CacheOperation::Kind CacheOpA,
    /// Iterates over tiles of B operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorB_,
    /// Iterates over tiles of B operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorB_,
    /// Cache operation for operand B
    cutlass::arch::CacheOperation::Kind CacheOpB,
    /// Data type of accumulator matrix
    typename ElementC_,
    /// Data type of accumulator matrix
    typename LayoutC_,
    /// Iterates over tiles of E operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorE_,
    /// Iterates over tiles of E operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorE_,
    /// Cache operation for operand E
    cutlass::arch::CacheOperation::Kind CacheOpE,
    /// Policy describing tuning details (concept: MmaPolicy)
    typename Policy_,
    /// Number of stages,
    int Stages,
    /// Used for partial specialization
    typename Enable = bool,
    int kLdA = 0,   // > 0 if the leading dimension of A (compressed weights, RowMajor) is a compile-time constant
    int kLdB = 0,   // leading dimension of B (activations, ColumnMajor)
    bool kBNoPred = false>  // skip the B predicate (fc2: the H buffer is allocated to at least a tile multiple; checked by the caller)
class SparseMmaMultistageOpt : 
  public SparseMmaBase<Shape_, Policy_, Stages> {
public:
  ///< Base class
  using Base = SparseMmaBase<Shape_, Policy_, Stages>;
  ///< Size of the Gemm problem - concept: gemm::GemmShape<>
  using Shape = Shape_;
  ///< Iterates over tiles of A operand in global memory
  using IteratorA = IteratorA_;
  ///< Iterates over tiles of B operand in global memory
  using IteratorB = IteratorB_;
  ///< Iterates over tiles of E operand in global memory
  using IteratorE = IteratorE_;
  ///< Data type of accumulator matrix
  using ElementC = ElementC_;
  ///< Layout of accumulator matrix
  using LayoutC = LayoutC_;
  ///< Policy describing tuning details
  using Policy = Policy_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;
  using SmemIteratorE = SmemIteratorE_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;
  static cutlass::arch::CacheOperation::Kind const kCacheOpE = CacheOpE;

  static int const kSparse = Policy::Operator::kSparse;
  static int const kMetaSizeInBits = Policy::Operator::kMetaSizeInBits;
  static int const kMaxID2 = Policy::Operator::kMaxID2;
  static int const kElementsPerElementE =
      Policy::Operator::kElementsPerElementE;

  //
  // Dependent types
  //

  /// Fragment of accumulator tile
  using FragmentC = typename Policy::Operator::FragmentC;

  /// Warp-level Mma
  using Operator = typename Policy::Operator;

  /// ElementE
  using ElementE = typename IteratorE::Element;

  /// LayoutE
  using LayoutE = typename IteratorE::Layout; 

  /// Minimum architecture is Sm80 to support cp.async
  using ArchTag = arch::Sm80;
  
  /// Complex transform on A operand
  static ComplexTransform const kTransformA = Operator::kTransformA;

  /// Complex transform on B operand
  static ComplexTransform const kTransformB = Operator::kTransformB;

  /// Internal structure exposed for introspection.
  struct Detail {

    /// Number of async copies to load one stage of operand A
    static int const TBLoadIterationsA =
        IteratorA::ThreadMap::Iterations::kCount;

    /// Number of async copies to load one stage of operand B
    static int const TBLoadIterationsB =
        IteratorB::ThreadMap::Iterations::kCount;

    /// Number of async copies to load one stage of operand E
    static int const TBLoadIterationsE =
        IteratorE::ThreadMap::Iterations::kCount;

    /// Number of stages
    static int const kStages = Stages;

    /// Number of async copies to load one group of operand A
    static int const kAccessesPerGroupA =
        (TBLoadIterationsA + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

    /// Number of async copies to load one group of operand B
    static int const kAccessesPerGroupB =
        (TBLoadIterationsB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

    /// Number of async copies to load one group of operand E
    static int const kAccessesPerGroupE =
        (TBLoadIterationsE + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

    /// E operand is tiny.  For the most of time, not all the warps are needed
    /// to load it from the global memory.
    static int const kValidWarps = (IteratorE::ThreadMap::kThreads + 31) / 32;

    /// B operand is twice as big as A which brings very high register pressure.
    /// We have to sacrifice the double buffer when the warp tile size is big.
    static int const kBBufferSize =
        ((sizeof(typename Operator::ElementC) == 4) &&
         ((platform::is_same<typename Operator::Policy::Operator::ElementA,
                             typename Operator::ElementA>::value &&
           platform::is_same<typename Operator::Policy::Operator::ElementB,
                             typename Operator::ElementB>::value)) &&
         (Operator::Shape::kM >= 64 && Operator::Shape::kN >= 64))
            ? 1
            : 2;
  };

 private:

  using WarpLoadedFragmentA = typename Operator::FragmentA;
  using WarpLoadedFragmentB = typename Operator::FragmentB;
  using WarpTransformedFragmentA = typename Operator::TransformedFragmentA;
  using WarpTransformedFragmentB = typename Operator::TransformedFragmentB;
  using WarpFragmentE = typename Operator::FragmentE;

 private:

  //
  // Data members
  //

  /// Iterator to write threadblock-scoped tile of A operand to shared memory
  SmemIteratorA smem_iterator_A_;

  /// Iterator to write threadblock-scoped tile of B operand to shared memory
  SmemIteratorB smem_iterator_B_;

  /// Iterator to write threadblock-scoped tile of E operand to shared memory
  SmemIteratorE smem_iterator_E_;

  /// Warp id
  bool is_warp_valid_;

public:

  /// Construct from tensor references
  CUTLASS_DEVICE
  SparseMmaMultistageOpt(
      ///< Shared storage needed for internal use by threadblock-scoped GEMM
      typename Base::SharedStorage &shared_storage,
      ///< ID within the threadblock
      int thread_idx,
      ///< ID of warp
      int warp_idx,
      ///< ID of each thread within a warp
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx),
      smem_iterator_E_(shared_storage.operand_E_ref(), thread_idx)
  {
    is_warp_valid_ = thread_idx < IteratorE::ThreadMap::kThreads;

    // Compute warp location within threadblock tile by mapping the warp_id to
    // three coordinates:
    //   _m: the warp's position within the threadblock along the M dimension
    //   _n: the warp's position within the threadblock along the N dimension
    //   _k: the warp's position within the threadblock along the K dimension

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    int warp_idx_m = warp_idx_mn % Base::WarpCount::kM;
    int warp_idx_n = warp_idx_mn / Base::WarpCount::kM;

    // Add per-warp offsets in units of warp-level tiles
    this->warp_tile_iterator_A_.add_tile_offset(
        {warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
    this->warp_tile_iterator_E_.add_tile_offset(
        {warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
  }

  CUTLASS_DEVICE
  void copy_tiles_and_advance(IteratorA &iterator_A, IteratorB &iterator_B,
                              IteratorE &iterator_E, int group_start_A = 0,
                              int group_start_B = 0, int group_start_E = 0) {
    iterator_A.set_iteration_index(group_start_A *
                                   IteratorA::kAccessesPerVector);
    this->smem_iterator_A_.set_iteration_index(group_start_A);

    // async copy for operand A
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupA; ++j) {
      if (group_start_A + j < Detail::TBLoadIterationsA) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                this->smem_iterator_A_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess /
                              IteratorA::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_A.get();

          cutlass::arch::cp_async<kSrcBytes, kCacheOpA>(
              dst_ptr + v, gmem_ptr, iterator_A.valid());

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }
    }

    iterator_B.set_iteration_index(group_start_B *
                                   IteratorB::kAccessesPerVector);
    this->smem_iterator_B_.set_iteration_index(group_start_B);

    // async copy for operand B
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupB; ++j) {
      if (group_start_B + j < Detail::TBLoadIterationsB) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                this->smem_iterator_B_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
                              IteratorB::ThreadMap::kElementsPerAccess /
                              IteratorB::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_B.get();

          cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
              dst_ptr + v, gmem_ptr, iterator_B.valid());

          ++iterator_B;
        }
        ++this->smem_iterator_B_;
      }
    }

    iterator_E.set_iteration_index(group_start_E);
    this->smem_iterator_E_.set_iteration_index(group_start_E);

    // async copy for operand E
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupE; ++j) {
      if (group_start_E + j < Detail::TBLoadIterationsE) {
        typename IteratorE::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorE::AccessType *>(
                this->smem_iterator_E_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorE::Element>::value *
                              IteratorE::ThreadMap::kElementsPerAccess / 8;

        auto gmem_ptr = iterator_E.get();

        cutlass::arch::cp_async<kSrcBytes, kCacheOpE>(
            dst_ptr, gmem_ptr, iterator_E.valid() && is_warp_valid_);

        ++iterator_E;
        ++this->smem_iterator_E_;
      }
    }
  }

  /// Perform a threadblock-scoped matrix multiply-accumulate
  // ===== Differences from SparseMmaMultistage (SparseMmaMultistageOpt) =====
  //  MLOOP_NOMASK=1 : no clear_mask in the steady-state iterations (split into a loop with copies and a tail loop without copies).
  //  MLOOP_ROT2=1   : with 2 stages, rotate as "wait for the previous load, then issue the tile after next into the buffer just consumed".
#ifndef MLOOP_NOMASK
#define MLOOP_NOMASK 1
#endif
#ifndef MLOOP_ROT2
#define MLOOP_ROT2 1
#endif
  // MLOOP_ROT2_TAIL=1: the last iteration of the ROT2 tail has no load to wait for, so wait, barrier and the empty fence are skipped.
  //   The fence + wait<0> after the loop is skipped too (the first tail iteration already waited). __syncthreads before the epilogue stays.
#ifndef MLOOP_ROT2_TAIL
#define MLOOP_ROT2_TAIL 0
#endif
  static constexpr bool kRot = (MLOOP_ROT2 != 0) && (Base::kStages == 2);
  // MLOOP_CLD: form the global addresses of A and B as "tile start pointer + compile-time constant offset".
  //   The CUTLASS iterator uses pointer_ + k*inc_strided_ (run-time stride), which costs IMAD.WIDE and LEA.HI.X every iteration.
  //   The predicates (N and M bounds) are taken from the iterator as is (they do not change after the first tile).
  static constexpr bool kCld = (kLdA > 0) && (kLdB > 0) &&
      platform::is_same<typename IteratorA::Layout, layout::RowMajor>::value &&
      platform::is_same<typename IteratorB::Layout, layout::ColumnMajor>::value &&
      IteratorA::kAccessesPerVector == 1 && IteratorB::kAccessesPerVector == 1;
  static constexpr int kElemBytes = sizeof_bits<typename IteratorA::Element>::value / 8;
  // cp.async with a [ptr + constant] address. CUTLASS cp_async takes the address in a register, so ptxas cannot fold the constant (IADD3 + IMAD.X per access).
  template <int kOff, int kBytes, cutlass::arch::CacheOperation::Kind kOp>
  CUTLASS_DEVICE static void cp_async_off(void *smem_ptr, char const *g, bool pred) {
    static_assert(kBytes == 16, "16-byte accesses only");
    unsigned s = cutlass::arch::cutlass_get_smem_pointer(smem_ptr);
    if constexpr (kOp == cutlass::arch::CacheOperation::Global) {
      asm volatile("{\n  .reg .pred p;\n  setp.ne.b32 p, %0, 0;\n"
#if CUTLASS_ENABLE_L2_PREFETCH
                   "  @p cp.async.cg.shared.global.L2::128B [%1], [%2+%3], 16;\n"
#else
                   "  @p cp.async.cg.shared.global [%1], [%2+%3], 16;\n"
#endif
                   "}\n" ::"r"((int)pred), "r"(s), "l"(g), "n"(kOff));
    } else {
      asm volatile("{\n  .reg .pred p;\n  setp.ne.b32 p, %0, 0;\n"
#if CUTLASS_ENABLE_L2_PREFETCH
                   "  @p cp.async.ca.shared.global.L2::128B [%1], [%2+%3], 16;\n"
#else
                   "  @p cp.async.ca.shared.global [%1], [%2+%3], 16;\n"
#endif
                   "}\n" ::"r"((int)pred), "r"(s), "l"(g), "n"(kOff));
    }
  }
  // mask: predicate bit of access j (built once outside the loop). For A it is all ones because M is a tile multiple (checked by the caller).
  template <class It, class SIt, int kLd, int kIters, cutlass::arch::CacheOperation::Kind kOp, int j, int jEnd>
  CUTLASS_DEVICE static void cld_group(SIt &sit, char const *g, uint32_t mask) {
    if constexpr (j < jEnd && j < kIters) {
      using TM = typename It::ThreadMap;
      constexpr int jc = j % TM::Iterations::kContiguous, js = j / TM::Iterations::kContiguous;
      constexpr int kOff = (jc * TM::Delta::kContiguous + js * TM::Delta::kStrided * kLd) * kElemBytes;
      constexpr int kSrcBytes = sizeof_bits<typename It::Element>::value * TM::kElementsPerAccess / 8;
      cp_async_off<kOff, kSrcBytes, kOp>(sit.get(), g, (mask >> j) & 1u);
      ++sit;
      cld_group<It, SIt, kLd, kIters, kOp, j + 1, jEnd>(sit, g, mask);
    }
  }
  template <int G = 0>
  CUTLASS_DEVICE void copy_group_dyn(IteratorA &iterator_A, IteratorB &iterator_B, IteratorE &iterator_E,
                                     char const *gA, char const *gB, int g, uint32_t mB) {
    if constexpr (G < Base::kWarpGemmIterations) {
      if (g == G) copy_group<G>(iterator_A, iterator_B, iterator_E, gA, gB, mB);
      else copy_group_dyn<G + 1>(iterator_A, iterator_B, iterator_E, gA, gB, g, mB);
    }
  }
  template <int G>
  CUTLASS_DEVICE void copy_group(IteratorA &iterator_A, IteratorB &iterator_B, IteratorE &iterator_E,
                                 char const *gA, char const *gB, uint32_t mB) {
    constexpr int g = G;
    if constexpr (kCld) {
      this->smem_iterator_A_.set_iteration_index(g * Detail::kAccessesPerGroupA);
      cld_group<IteratorA, SmemIteratorA, kLdA, Detail::TBLoadIterationsA, kCacheOpA,
                G * Detail::kAccessesPerGroupA, (G + 1) * Detail::kAccessesPerGroupA>(this->smem_iterator_A_, gA, 0xffffffffu);
      this->smem_iterator_B_.set_iteration_index(g * Detail::kAccessesPerGroupB);
      cld_group<IteratorB, SmemIteratorB, kLdB, Detail::TBLoadIterationsB, kCacheOpB,
                G * Detail::kAccessesPerGroupB, (G + 1) * Detail::kAccessesPerGroupB>(this->smem_iterator_B_, gB, mB);
      int const ge = g * Detail::kAccessesPerGroupE;
      iterator_E.set_iteration_index(ge);
      this->smem_iterator_E_.set_iteration_index(ge);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::kAccessesPerGroupE; ++j) {
        if (ge + j < Detail::TBLoadIterationsE) {
          auto *dst_ptr = reinterpret_cast<typename IteratorE::AccessType *>(this->smem_iterator_E_.get());
          int const kSrcBytes = sizeof_bits<typename IteratorE::Element>::value * IteratorE::ThreadMap::kElementsPerAccess / 8;
          cutlass::arch::cp_async<kSrcBytes, kCacheOpE>(dst_ptr, iterator_E.get(), iterator_E.valid() && is_warp_valid_);
          ++iterator_E;
          ++this->smem_iterator_E_;
        }
      }
    } else {
      copy_tiles_and_advance(iterator_A, iterator_B, iterator_E, g * Detail::kAccessesPerGroupA,
                             g * Detail::kAccessesPerGroupB, g * Detail::kAccessesPerGroupE);
    }
  }
  static constexpr int kPro = kRot ? Base::kStages : Base::kStages - 1;
#ifndef MLOOP_PRO1
#define MLOOP_PRO1 0
#endif
  static constexpr int kPre = (kRot && MLOOP_PRO1) ? 1 : kPro;

  CUTLASS_DEVICE
  void operator()(int gemm_k_iterations, FragmentC &accum, IteratorA iterator_A,
                  IteratorB iterator_B, IteratorE iterator_E, FragmentC const &src_accum) {
    // MLOOP_PRO1=1: issue only the first stage, wait (wait<0> + barrier), then issue the remaining stages (ROT2 only).
    auto issue_stage = [&]() {
      iterator_A.clear_mask(gemm_k_iterations == 0);
      iterator_B.clear_mask(gemm_k_iterations == 0);
      iterator_E.clear_mask(gemm_k_iterations == 0);
      iterator_A.set_iteration_index(0);
      this->smem_iterator_A_.set_iteration_index(0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::TBLoadIterationsA; ++j) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(this->smem_iterator_A_.get());
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
              IteratorA::ThreadMap::kElementsPerAccess / IteratorA::kAccessesPerVector / 8;
          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(dst_ptr + v, iterator_A.get(), iterator_A.valid());
          ++iterator_A;
        }
        ++this->smem_iterator_A_;
      }
      iterator_B.set_iteration_index(0);
      this->smem_iterator_B_.set_iteration_index(0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::TBLoadIterationsB; ++j) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(this->smem_iterator_B_.get());
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
              IteratorB::ThreadMap::kElementsPerAccess / IteratorB::kAccessesPerVector / 8;
          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(dst_ptr + v, iterator_B.get(), iterator_B.valid());
          ++iterator_B;
        }
        ++this->smem_iterator_B_;
      }
      iterator_E.set_iteration_index(0);
      this->smem_iterator_E_.set_iteration_index(0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::TBLoadIterationsE; ++j) {
        typename IteratorE::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorE::AccessType *>(this->smem_iterator_E_.get());
        int const kSrcBytes = sizeof_bits<typename IteratorE::Element>::value *
                              IteratorE::ThreadMap::kElementsPerAccess / 8;
        if (is_warp_valid_)
          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpE>(dst_ptr, iterator_E.get(), iterator_E.valid());
        ++iterator_E;
        ++this->smem_iterator_E_;
      }
      iterator_A.add_tile_offset({0, 1});
      iterator_B.add_tile_offset({1, 0});
      iterator_E.add_tile_offset({0, 1});
      this->smem_iterator_A_.add_tile_offset({0, 1});
      this->smem_iterator_B_.add_tile_offset({1, 0});
      this->smem_iterator_E_.add_tile_offset({0, 1});
      cutlass::arch::cp_async_fence();
      --gemm_k_iterations;
    };
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < kPre; ++stage) issue_stage();
    if constexpr (kPre < kPro) {
      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
      CUTLASS_PRAGMA_UNROLL
      for (int stage = kPre; stage < kPro; ++stage) issue_stage();
    }
    if (kRot) {  // all buffers are filled, so reset the write position to 0
      this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
      this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
      this->smem_iterator_E_.add_tile_offset({0, -Base::kStages});
    }

    char const *gA = nullptr, *gB = nullptr; uint32_t mB = 0;
    if constexpr (kCld) {
      static_assert(Detail::TBLoadIterationsB <= 32, "");
      iterator_A.set_iteration_index(0); iterator_B.set_iteration_index(0);
      gA = reinterpret_cast<char const *>(iterator_A.get());
      gB = reinterpret_cast<char const *>(iterator_B.get());
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::TBLoadIterationsB; ++j) {
        iterator_B.set_iteration_index(j);
        mB |= uint32_t(iterator_B.valid()) << j;
      }
      if constexpr (kBNoPred) mB = 0xffffffffu;
    }
    accum = src_accum;
    if constexpr (kPre == kPro) {
      cutlass::arch::cp_async_wait<kPro - 1>();
      __syncthreads();
    }

    WarpLoadedFragmentA warp_loaded_frag_A[2];
    WarpLoadedFragmentB warp_loaded_frag_B[Detail::kBBufferSize];
    WarpTransformedFragmentA warp_transformed_frag_A[2];
    WarpTransformedFragmentB warp_transformed_frag_B[Detail::kBBufferSize];
    WarpFragmentE warp_frag_E[2];
    Operator warp_mma;

    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_E_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(warp_loaded_frag_A[0]);
    this->warp_tile_iterator_B_.load(warp_loaded_frag_B[0]);
    this->warp_tile_iterator_E_.load(warp_frag_E[0]);
    ++this->warp_tile_iterator_A_;
    ++this->warp_tile_iterator_B_;
    ++this->warp_tile_iterator_E_;

#if !MLOOP_NOMASK
    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);
    iterator_E.clear_mask(gemm_k_iterations == 0);
#endif
    int smem_write_stage_idx = kRot ? 0 : Base::kStages - 1;
    int smem_read_stage_idx = 0;

    warp_mma.transform(warp_transformed_frag_A[0], warp_transformed_frag_B[0],
                       warp_loaded_frag_A[0], warp_loaded_frag_B[0]);

    auto body = [&](auto copy_tag, auto mask_tag, auto last_tag) {
      constexpr bool kCopy = decltype(copy_tag)::value;
      constexpr bool kMask = decltype(mask_tag)::value;
      constexpr bool kLast = decltype(last_tag)::value;
      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {
        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_E_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_A_.load(warp_loaded_frag_A[(warp_mma_k + 1) % 2]);
        this->warp_tile_iterator_E_.load(warp_frag_E[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_A_;
        ++this->warp_tile_iterator_E_;
        if (Detail::kBBufferSize == 2) {
          this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
          this->warp_tile_iterator_B_.load(warp_loaded_frag_B[(warp_mma_k + 1) % Detail::kBBufferSize]);
          ++this->warp_tile_iterator_B_;
        }
        if (warp_mma_k > 0)
          warp_mma.transform(warp_transformed_frag_A[warp_mma_k % 2],
                             warp_transformed_frag_B[warp_mma_k % Detail::kBBufferSize],
                             warp_loaded_frag_A[warp_mma_k % 2],
                             warp_loaded_frag_B[warp_mma_k % Detail::kBBufferSize]);
        warp_mma(accum, warp_transformed_frag_A[warp_mma_k % 2],
                 warp_transformed_frag_B[warp_mma_k % Detail::kBBufferSize], accum,
                 warp_frag_E[warp_mma_k % 2]);
        if (Detail::kBBufferSize == 1) {
          this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
          this->warp_tile_iterator_B_.load(warp_loaded_frag_B[0]);
          ++this->warp_tile_iterator_B_;
        }
        if (!kRot && kCopy && warp_mma_k < Base::kWarpGemmIterations - 1)
          copy_group_dyn(iterator_A, iterator_B, iterator_E, gA, gB, warp_mma_k, mB);
        if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
          if (!kRot) {
            if (kCopy)
              copy_group_dyn(iterator_A, iterator_B, iterator_E, gA, gB, warp_mma_k + 1, mB);
            cutlass::arch::cp_async_fence();
            arch::cp_async_wait<Base::kStages - 2>();
            __syncthreads();
          } else {
            // Wait for the tile issued in the previous iteration (the buffer the next iteration reads) and make sure every warp has finished reading the current buffer.
            if (!kLast) {
              arch::cp_async_wait<0>();
              __syncthreads();
            }
            if (kCopy) {
              CUTLASS_PRAGMA_UNROLL
              for (int g = 0; g < Base::kWarpGemmIterations; ++g)
                copy_group_dyn(iterator_A, iterator_B, iterator_E, gA, gB, g, mB);
            }
            if (!kLast) cutlass::arch::cp_async_fence();
          }
          if (kCopy) {
            if constexpr (kCld) {
              gA += IteratorA::Shape::kColumn * kElemBytes;   // one tile along K (contiguous)
              gB += IteratorB::Shape::kRow * kElemBytes;
            } else {
              iterator_A.add_tile_offset({0, 1});
              iterator_B.add_tile_offset({1, 0});
            }
            iterator_E.add_tile_offset({0, 1});
          }
          this->smem_iterator_A_.add_tile_offset({0, 1});
          this->smem_iterator_B_.add_tile_offset({1, 0});
          this->smem_iterator_E_.add_tile_offset({0, 1});
          if (smem_write_stage_idx == (Base::kStages - 1)) {
            this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
            this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
            this->smem_iterator_E_.add_tile_offset({0, -Base::kStages});
            smem_write_stage_idx = 0;
          } else {
            ++smem_write_stage_idx;
          }
          if (smem_read_stage_idx == (Base::kStages - 1)) {
            this->warp_tile_iterator_A_.add_tile_offset(
                {0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
            this->warp_tile_iterator_B_.add_tile_offset(
                {-Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations, 0});
            this->warp_tile_iterator_E_.add_tile_offset(
                {0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
            smem_read_stage_idx = 0;
          } else {
            ++smem_read_stage_idx;
          }
          --gemm_k_iterations;
          if (kMask) {
            iterator_A.clear_mask(gemm_k_iterations == 0);
            iterator_B.clear_mask(gemm_k_iterations == 0);
            iterator_E.clear_mask(gemm_k_iterations == 0);
          }
        }
        if (warp_mma_k + 1 == Base::kWarpGemmIterations)
          warp_mma.transform(warp_transformed_frag_A[(warp_mma_k + 1) % 2],
                             warp_transformed_frag_B[(warp_mma_k + 1) % Detail::kBBufferSize],
                             warp_loaded_frag_A[(warp_mma_k + 1) % 2],
                             warp_loaded_frag_B[(warp_mma_k + 1) % Detail::kBBufferSize]);
      }
    };
    using T_ = platform::integral_constant<bool, true>;
    using F_ = platform::integral_constant<bool, false>;
#if MLOOP_NOMASK
    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > 0;) body(T_{}, F_{}, F_{});
#if MLOOP_ROT2_TAIL
    if constexpr (kRot) {
      CUTLASS_GEMM_LOOP
      for (; gemm_k_iterations > -kPro + 1;) body(F_{}, F_{}, F_{});
      if (gemm_k_iterations > -kPro) body(F_{}, F_{}, T_{});
    } else
#endif
    {
      CUTLASS_GEMM_LOOP
      for (; gemm_k_iterations > -kPro;) body(F_{}, F_{}, F_{});
    }
#else
    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > -kPro;) body(T_{}, T_{}, F_{});
#endif
#if MLOOP_ROT2_TAIL
    if constexpr (!kRot)
#endif
    {
      cutlass::arch::cp_async_fence();
      cutlass::arch::cp_async_wait<0>();
    }
    __syncthreads();
  }
};

// Maps the SparseMmaMultistage chosen by DefaultSparseMma to the Opt version with the same arguments.
template <class M, int LdA = 0, int LdB = 0, bool BNoPred = false> struct ToSparseMmaOpt { using type = M; };
template <typename S, typename IA, typename SIA, cutlass::arch::CacheOperation::Kind CA,
          typename IB, typename SIB, cutlass::arch::CacheOperation::Kind CB, typename EC, typename LC_,
          typename IE, typename SIE, cutlass::arch::CacheOperation::Kind CE, typename P, int St, typename En,
          int LdA, int LdB, bool BNoPred>
struct ToSparseMmaOpt<SparseMmaMultistage<S, IA, SIA, CA, IB, SIB, CB, EC, LC_, IE, SIE, CE, P, St, En>, LdA, LdB, BNoPred> {
  using type = SparseMmaMultistageOpt<S, IA, SIA, CA, IB, SIB, CB, EC, LC_, IE, SIE, CE, P, St, En, LdA, LdB, BNoPred>;
};

}  // namespace threadblock
}  // namespace gemm
}  // namespace cutlass
