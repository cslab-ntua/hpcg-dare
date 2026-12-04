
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
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include "VecOpt.hpp"
#if defined(HPCG_FORMAT_SELLC)
#include "ComputeSYMGS_ref.hpp"
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif
#endif
#ifndef HPCG_NO_MPI
#include "ExchangeHalo.hpp"
#endif
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

#if defined(HPCG_FORMAT_SELLC)

/**
 * Relax level-scheduled, diagonal-excluded SELL-C chunks in [cStart, cEnd).
 * Each chunk processes chunkRows <= VLMAX independent rows simultaneously:
 *   x[origRow] = (r[origRow] - sum_{j != origRow} A_{origRow, j} * x[j]) * invDiag[p]
 * with zero horizontal reductions, zero vzext.vf2, zero vsll.vi, and zero division.
 */
static void RelaxSymgsChunks(const VecOpt & opt, const double * rv, double * xv,
                             size_t cStart, size_t cEnd) {
  const SellMatrix & symgs = opt.symgs;
  const local_int_t * const chunkFirst = symgs.chunkFirst.data();
  const size_t * const chunkWidth = symgs.chunkWidth.data();
  const size_t * const chunkData = symgs.chunkData.data();
  const double * const vals = symgs.val.data();
  const uint32_t * const offs = symgs.off.data();
  const uint32_t * const rowOff = opt.symgsRowOff.data();
  const double * const invDiag = opt.symgsInvDiag.data();

  for (size_t c = cStart; c < cEnd; ++c) {
    const size_t pStart = static_cast<size_t>(chunkFirst[c]);
    const size_t chunkRows = static_cast<size_t>(chunkFirst[c + 1]) - pStart;
    const size_t width = chunkWidth[c];
    const size_t base = chunkData[c];

    const size_t vl = __riscv_vsetvl_e64m1(chunkRows);
    assert(vl == chunkRows);

    vuint32mf2_t vrow = __riscv_vle32_v_u32mf2(rowOff + pStart, vl);
    vfloat64m1_t vsum = __riscv_vluxei32_v_f64m1(rv, vrow, vl);

    const double * vp = vals + base;
    const uint32_t * op = offs + base;
    for (size_t k = 0; k < width; ++k, vp += chunkRows, op += chunkRows) {
      vfloat64m1_t va = __riscv_vle64_v_f64m1(vp, vl);
      vuint32mf2_t voff = __riscv_vle32_v_u32mf2(op, vl);
      vfloat64m1_t vx = __riscv_vluxei32_v_f64m1(xv, voff, vl);
      vsum = __riscv_vfnmsac_vv_f64m1(vsum, va, vx, vl);
    }

    vfloat64m1_t vinv = __riscv_vle64_v_f64m1(invDiag + pStart, vl);
    vsum = __riscv_vfmul_vv_f64m1(vsum, vinv, vl);
    __riscv_vsuxei32_v_f64m1(xv, vrow, vsum, vl);
  }
}

static void SymgsSellSerial(const VecOpt & opt, const double * rv, double * xv) {
  const size_t nChunks = opt.symgs.numChunks();
  // Forward sweep: chunks are already stored in ascending level-group order.
  RelaxSymgsChunks(opt, rv, xv, 0, nChunks);

  // Backward sweep: traverse level groups in reverse order.
  const size_t nGroups = opt.symgsGroupChunk.size() - 1;
  const size_t * const groupChunk = opt.symgsGroupChunk.data();
  for (size_t g = nGroups; g-- > 0; ) {
    RelaxSymgsChunks(opt, rv, xv, groupChunk[g], groupChunk[g + 1]);
  }
}

#endif // HPCG_FORMAT_SELLC

/*!
  Routine to compute one step of symmetric Gauss-Seidel:

  Assumption about the structure of matrix A:
  - Each row 'i' of the matrix has nonzero diagonal value whose address is matrixDiagonal[i]
  - Entries in row 'i' are ordered such that:
       - lower triangular terms are stored before the diagonal element.
       - upper triangular terms are stored after the diagonal element.
       - No other assumptions are made about entry ordering.

  Symmetric Gauss-Seidel notes:
  - We use the input vector x as the RHS and start with an initial guess for y of all zeros.
  - We perform one forward sweep.  Since y is initially zero we can ignore the upper triangular terms of A.
  - We then perform one back sweep.
       - For simplicity we include the diagonal contribution in the for-j loop, then correct the sum after

  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On entry, x should contain relevant values, on exit x contains the result of one symmetric GS sweep with r as the RHS.

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/
int ComputeSYMGS( const SparseMatrix & A, const Vector & r, Vector & x) {

  assert(x.localLength==A.localNumberOfColumns); // Make sure x contain space for halo values
  assert(r.localLength>=A.localNumberOfRows);

#if defined(HPCG_FORMAT_SELLC)
  if (A.localNumberOfRows <= 0) {
    return 0;
  }

  const VecOpt * const opt = static_cast<const VecOpt *>(A.optimizationData);
  const size_t nRows = static_cast<size_t>(A.localNumberOfRows);
  const bool useSell =
      (opt != 0 &&
       opt->symgs.numChunks() > 0 &&
       opt->symgsGroupChunk.size() >= 2 &&
       opt->symgs.chunkFirst.size() == opt->symgs.numChunks() + 1 &&
       opt->symgs.chunkData.size() == opt->symgs.numChunks() + 1 &&
       opt->symgsRowOff.size() == nRows &&
       opt->symgsInvDiag.size() == nRows);

  if (!useSell) {
    return ComputeSYMGS_ref(A, r, x);
  }

  #ifndef HPCG_NO_MPI
    ExchangeHalo(A, x);
  #endif

  const double * const rv = r.values;
  double * const xv = x.values;

  #ifdef HPCG_NO_OPENMP
    SymgsSellSerial(*opt, rv, xv);
  #else
    const size_t nChunks = opt->symgs.numChunks();
    const size_t nGroups = opt->symgsGroupChunk.size() - 1;
    const size_t maxThreads = static_cast<size_t>(omp_get_max_threads());

    if (omp_in_parallel() || maxThreads <= 1 ||
        opt->symgsMaxChunksInGroup <= 1 ||
        nChunks < nGroups * maxThreads) {
      SymgsSellSerial(*opt, rv, xv);
    } else {
      const size_t * const groupChunk = opt->symgsGroupChunk.data();
      #pragma omp parallel
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        const size_t nthreads = static_cast<size_t>(omp_get_num_threads());

        // Forward sweep across dependency level groups 0 .. nGroups - 1.
        for (size_t g = 0; g < nGroups; ++g) {
          const size_t gStart = groupChunk[g];
          const size_t gCount = groupChunk[g + 1] - gStart;
          const size_t cStart = gStart + (gCount * tid) / nthreads;
          const size_t cEnd = gStart + (gCount * (tid + 1)) / nthreads;
          if (cStart < cEnd) {
            RelaxSymgsChunks(*opt, rv, xv, cStart, cEnd);
          }
          #pragma omp barrier
        }

        // Backward sweep across dependency level groups nGroups - 1 .. 0.
        for (size_t g = nGroups; g-- > 0; ) {
          const size_t gStart = groupChunk[g];
          const size_t gCount = groupChunk[g + 1] - gStart;
          const size_t cStart = gStart + (gCount * tid) / nthreads;
          const size_t cEnd = gStart + (gCount * (tid + 1)) / nthreads;
          if (cStart < cEnd) {
            RelaxSymgsChunks(*opt, rv, xv, cStart, cEnd);
          }
          if (g > 0) {
            #pragma omp barrier
          }
        }
      }
    }
  #endif

  return 0;

#else // HPCG_FORMAT_CSR

  #ifndef HPCG_NO_MPI
    ExchangeHalo(A, x);
  #endif

  const local_int_t nrow = A.localNumberOfRows;
  double ** matrixDiagonal = A.matrixDiagonal;  // An array of pointers to the diagonal entries A.matrixValues
  const double * const rv = r.values;
  double * const xv = x.values;

  for (local_int_t i=0; i< nrow; i++) {
    const double * const currentValues = A.matrixValues[i];
    const local_int_t * const currentColIndices = A.mtxIndL[i];
    const int currentNumberOfNonzeros = A.nonzerosInRow[i];
    const double  currentDiagonal = matrixDiagonal[i][0]; // Current diagonal value
    double sum = rv[i]; // RHS value

    for (local_int_t j = 0; j < currentNumberOfNonzeros; ) {
      size_t vl = __riscv_vsetvl_e64m1(currentNumberOfNonzeros - j);
      vfloat64m1_t va =__riscv_vle64_v_f64m1(currentValues + j, vl);
      vuint64m1_t idx64;
      if (sizeof(local_int_t) == 8) {
        idx64 = __riscv_vle64_v_u64m1((const uint64_t *)(currentColIndices + j), vl);
      } else {
        vuint32mf2_t idx32 =__riscv_vle32_v_u32mf2((const uint32_t *)(currentColIndices + j), vl);
        idx64 = __riscv_vzext_vf2_u64m1(idx32, vl);
      }
      idx64 = __riscv_vsll_vx_u64m1(idx64, 3, vl);
      vfloat64m1_t vx =__riscv_vluxei64_v_f64m1(xv, idx64, vl);
      vfloat64m1_t vprod =__riscv_vfmul_vv_f64m1(va, vx, vl);
      vfloat64m1_t zero =__riscv_vfmv_v_f_f64m1(0.0, vl);
      vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vprod, zero, vl);
      sum -= __riscv_vfmv_f_s_f64m1_f64(red);
      j += vl;
    }
    xv[i] = (sum+(xv[i]*currentDiagonal))/currentDiagonal;
  }

  // Now the back sweep.
  for (local_int_t i = nrow; i-- > 0; ) {
    const double * const currentValues = A.matrixValues[i];
    const local_int_t * const currentColIndices = A.mtxIndL[i];
    const int currentNumberOfNonzeros = A.nonzerosInRow[i];
    const double  currentDiagonal = matrixDiagonal[i][0]; // Current diagonal value
    double sum = rv[i]; // RHS value
    for (local_int_t j = 0; j < currentNumberOfNonzeros; ) {
        size_t vl = __riscv_vsetvl_e64m1(currentNumberOfNonzeros - j);
        vfloat64m1_t va =__riscv_vle64_v_f64m1(currentValues + j, vl);
        vuint64m1_t idx64;
        if (sizeof(local_int_t) == 8) {
            idx64 = __riscv_vle64_v_u64m1((const uint64_t *)(currentColIndices + j), vl);
        } else {
            vuint32mf2_t idx32 =__riscv_vle32_v_u32mf2((const uint32_t *)(currentColIndices + j), vl);
            idx64 = __riscv_vzext_vf2_u64m1(idx32, vl);
        }
        idx64 = __riscv_vsll_vx_u64m1(idx64, 3, vl);
        vfloat64m1_t vx =__riscv_vluxei64_v_f64m1(xv, idx64, vl);
        vfloat64m1_t vprod =__riscv_vfmul_vv_f64m1(va, vx, vl);
        vfloat64m1_t zero =__riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vprod, zero, vl);
        sum -= __riscv_vfmv_f_s_f64m1_f64(red);
        j += vl;
    }
    xv[i] = (sum+(xv[i]*currentDiagonal))/currentDiagonal;
  }

  return 0;
#endif
}
