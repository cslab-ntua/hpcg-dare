
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file ComputeSPMV.cpp

 HPCG routine
 */

#include "ComputeSPMV.hpp"
#include "VecOpt.hpp"
#if defined(HPCG_FORMAT_SELLC)
#include "ComputeSPMV_ref.hpp"
#include <algorithm>
#endif
#ifndef HPCG_NO_MPI
#include "ExchangeHalo.hpp"
#endif
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

#if defined(HPCG_FORMAT_SELLC)

#ifndef HPCG_NO_OPENMP
static inline size_t BalancedSlotTarget(size_t totalSlots, size_t tid, size_t nthreads) {
  return (totalSlots / nthreads) * tid + ((totalSlots % nthreads) * tid) / nthreads;
}

static inline size_t FindChunkBoundary(const size_t * chunkData, size_t nChunks, size_t targetSlot) {
  return static_cast<size_t>(std::lower_bound(chunkData, chunkData + nChunks, targetSlot) - chunkData);
}
#endif

/**
 * Execute SELL-C SpMV across chunk range [cStart, cEnd). Each chunk processes
 * chunkRows <= VLMAX rows in parallel with one vsetvl, zero horizontal
 * reductions, and a unit-stride store to y.
 */
static void SpmvSellChunks(const SellMatrix & spmv, const double * xv, double * yv,
                           size_t cStart, size_t cEnd) {
  const local_int_t * const chunkFirst = spmv.chunkFirst.data();
  const size_t * const chunkWidth = spmv.chunkWidth.data();
  const size_t * const chunkData = spmv.chunkData.data();
  const double * const vals = spmv.val.data();
  const uint32_t * const offs = spmv.off.data();

  for (size_t c = cStart; c < cEnd; ++c) {
    const local_int_t rowStart = chunkFirst[c];
    const size_t chunkRows = static_cast<size_t>(chunkFirst[c + 1] - rowStart);
    const size_t width = chunkWidth[c];
    const size_t base = chunkData[c];

    const size_t vl = __riscv_vsetvl_e64m1(chunkRows);
    assert(vl == chunkRows);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    const double * vp = vals + base;
    const uint32_t * op = offs + base;
    for (size_t k = 0; k < width; ++k, vp += chunkRows, op += chunkRows) {
      vfloat64m1_t va = __riscv_vle64_v_f64m1(vp, vl);
      vuint32mf2_t voff = __riscv_vle32_v_u32mf2(op, vl);
      vfloat64m1_t vx = __riscv_vluxei32_v_f64m1(xv, voff, vl);
      vacc = __riscv_vfmacc_vv_f64m1(vacc, va, vx, vl);
    }

    __riscv_vse64_v_f64m1(yv + rowStart, vacc, vl);
  }
}

#endif // HPCG_FORMAT_SELLC

/*!
  Routine to compute sparse matrix vector product y = Ax where:
  Precondition: First call exchange_externals to get off-processor values of x

  This routine calls the reference SpMV implementation by default, but
  can be replaced by a custom, optimized routine suited for
  the target system.

  @param[in]  A the known system matrix
  @param[in]  x the known vector
  @param[out] y the On exit contains the result: Ax.

  @return returns 0 upon success and non-zero otherwise

  @see ComputeSPMV_ref
*/
int ComputeSPMV( const SparseMatrix & A, Vector & x, Vector & y) {

  assert(x.localLength >= A.localNumberOfColumns);
  assert(y.localLength >= A.localNumberOfRows);

#if defined(HPCG_FORMAT_SELLC)
  if (A.localNumberOfRows <= 0) {
    A.isSpmvOptimized = true;
    return 0;
  }

  const VecOpt * const opt = static_cast<const VecOpt *>(A.optimizationData);
  const bool useSell =
      (opt != 0 && !opt->spmv.empty() &&
       opt->spmv.chunkFirst.size() == opt->spmv.numChunks() + 1 &&
       opt->spmv.chunkData.size() == opt->spmv.numChunks() + 1);

  if (!useSell) {
    A.isSpmvOptimized = false;
    return ComputeSPMV_ref(A, x, y);
  }

  A.isSpmvOptimized = true;
  #ifndef HPCG_NO_MPI
    ExchangeHalo(A, x);
  #endif

  const double * const xv = x.values;
  double * const yv = y.values;
  const size_t nChunks = opt->spmv.numChunks();

  #ifdef HPCG_NO_OPENMP
    SpmvSellChunks(opt->spmv, xv, yv, 0, nChunks);
  #else
    if (omp_in_parallel() || omp_get_max_threads() <= 1 || nChunks <= 1) {
      SpmvSellChunks(opt->spmv, xv, yv, 0, nChunks);
    } else {
      #pragma omp parallel
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        const size_t nthreads = static_cast<size_t>(omp_get_num_threads());
        const size_t totalSlots = opt->spmv.chunkData[nChunks];
        const size_t cStart = (tid == 0)
            ? 0
            : FindChunkBoundary(opt->spmv.chunkData.data(), nChunks, BalancedSlotTarget(totalSlots, tid, nthreads));
        const size_t cEnd = (tid + 1 == nthreads)
            ? nChunks
            : FindChunkBoundary(opt->spmv.chunkData.data(), nChunks, BalancedSlotTarget(totalSlots, tid + 1, nthreads));
        if (cStart < cEnd) {
          SpmvSellChunks(opt->spmv, xv, yv, cStart, cEnd);
        }
      }
    }
  #endif

  return 0;

#else // HPCG_FORMAT_CSR

  A.isSpmvOptimized = true;

  #ifndef HPCG_NO_MPI
    ExchangeHalo(A, x);
  #endif

  const double * const xv = x.values;
  double * const yv = y.values;
  const local_int_t nrow = A.localNumberOfRows;

  #ifndef HPCG_NO_OPENMP
  #pragma omp parallel for schedule(static)
  #endif
  for (local_int_t i = 0; i < nrow; i++) {
    double sum = 0.0;
    const double *cur_vals = A.matrixValues[i];
    const local_int_t *cur_inds = A.mtxIndL[i];
    const int cur_nnz = A.nonzerosInRow[i];

    for (local_int_t colid = 0; colid < cur_nnz; ) {
      size_t vl = __riscv_vsetvl_e64m1(cur_nnz - colid);

      vfloat64m1_t va = __riscv_vle64_v_f64m1(cur_vals + colid, vl);

      vuint64m1_t idx64;
      if (sizeof(local_int_t) == 8) {
        idx64 = __riscv_vle64_v_u64m1(reinterpret_cast<const uint64_t *>(cur_inds + colid), vl);
      } else {
        vuint32mf2_t idx32 = __riscv_vle32_v_u32mf2(reinterpret_cast<const uint32_t *>(cur_inds + colid), vl);
        idx64 = __riscv_vzext_vf2_u64m1(idx32, vl);
      }

      idx64 = __riscv_vsll_vx_u64m1(idx64, 3, vl);

      vfloat64m1_t vx = __riscv_vluxei64_v_f64m1(xv, idx64, vl);
      vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(va, vx, vl);

      vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, vl);
      // vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vprod, zero, vl);
      vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vprod, zero, vl);

      sum += __riscv_vfmv_f_s_f64m1_f64(red);

      colid += vl;
    }

    yv[i] = sum;
  }

  return 0;
#endif
}
