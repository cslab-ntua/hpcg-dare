#include "VecOpt.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
#include "SparseMatrix.hpp"

namespace {

bool FitsUint32ByteOffsets(const SparseMatrix & level) {
  const uint64_t maxByteCols = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / sizeof(double);
  return level.localNumberOfColumns > 0 && static_cast<uint64_t>(level.localNumberOfColumns) <= maxByteCols;
}

/**
 * Populate precomputed 32-bit fine-grid byte offsets for one MG level when
 * local column byte offsets fit safely inside uint32_t.
 */
void InitLevelF2COffsets(const SparseMatrix & level, VecOpt & opt) {
  if (level.mgData == 0 || level.mgData->rc == 0 || level.mgData->f2cOperator == 0) {
    return;
  }
  const local_int_t nc = level.mgData->rc->localLength;
  if (nc <= 0 || !FitsUint32ByteOffsets(level)) {
    // Leave f2cOff empty on huge local subdomains so kernels fall back to 64-bit offsets.
    return;
  }

  const local_int_t * const f2c = level.mgData->f2cOperator;
  opt.f2cOff.resize(static_cast<size_t>(nc));
  for (local_int_t i = 0; i < nc; ++i) {
    assert(f2c[i] >= 0 && f2c[i] < level.localNumberOfColumns);
    opt.f2cOff[static_cast<size_t>(i)] = static_cast<uint32_t>(f2c[i]) * static_cast<uint32_t>(sizeof(double));
  }
}

#if defined(HPCG_FORMAT_SELLC)

size_t QuerySellChunkHeight() {
#if defined(__riscv_vector)
  return __riscv_vsetvl_e64m1(static_cast<size_t>(-1));
#else
  return 4;
#endif
}

/**
 * Pack rows of `level` in natural row order into column-major SELL-C slices of
 * height `chunkHeight`. Padding slots reuse each row's last valid byte offset
 * (avoiding cold x[0] fetches).
 */
void PackSellMatrixRows(const SparseMatrix & level,
                        size_t chunkHeight,
                        SellMatrix & sell,
                        std::vector<size_t> & spmvDiag) {
  const local_int_t nrow = level.localNumberOfRows;
  if (nrow <= 0 || chunkHeight == 0 || !FitsUint32ByteOffsets(level)) {
    return;
  }

  const size_t nRows = static_cast<size_t>(nrow);
  const size_t nChunks = (nRows + chunkHeight - 1) / chunkHeight;

  sell.chunkHeight = chunkHeight;
  sell.chunkFirst.resize(nChunks + 1);
  sell.chunkWidth.resize(nChunks);
  sell.chunkData.resize(nChunks + 1);

  size_t totalSlots = 0;
  for (size_t c = 0; c < nChunks; ++c) {
    const size_t first = c * chunkHeight;
    const size_t end = std::min(first + chunkHeight, nRows);
    const size_t chunkRows = end - first;
    sell.chunkFirst[c] = static_cast<local_int_t>(first);
    sell.chunkData[c] = totalSlots;

    size_t maxWidth = 0;
    for (size_t r = first; r < end; ++r) {
      const int nnzRow = static_cast<int>(level.nonzerosInRow[r]);
      assert(nnzRow >= 0);
      if (static_cast<size_t>(nnzRow) > maxWidth) {
        maxWidth = static_cast<size_t>(nnzRow);
      }
    }
    sell.chunkWidth[c] = maxWidth;
    totalSlots += maxWidth * chunkRows;
  }
  sell.chunkFirst[nChunks] = nrow;
  sell.chunkData[nChunks] = totalSlots;

  sell.val.assign(totalSlots, 0.0);
  sell.off.assign(totalSlots, 0u);
  spmvDiag.assign(nRows, kVecOptNoDiag);

  for (size_t c = 0; c < nChunks; ++c) {
    const size_t first = static_cast<size_t>(sell.chunkFirst[c]);
    const size_t chunkRows = static_cast<size_t>(sell.chunkFirst[c + 1]) - first;
    const size_t width = sell.chunkWidth[c];
    const size_t base = sell.chunkData[c];

    for (size_t lane = 0; lane < chunkRows; ++lane) {
      const local_int_t row = static_cast<local_int_t>(first + lane);
      const int nnzRow = static_cast<int>(level.nonzerosInRow[row]);
      const double * const vals = level.matrixValues[row];
      const local_int_t * const cols = level.mtxIndL[row];
      const double * const diagPtr = (level.matrixDiagonal != 0) ? level.matrixDiagonal[row] : 0;

      uint32_t lastOff = 0u;
      size_t diagSlot = kVecOptNoDiag;
      for (int k = 0; k < nnzRow; ++k) {
        const size_t slot = base + static_cast<size_t>(k) * chunkRows + lane;
        assert(cols[k] >= 0 && cols[k] < level.localNumberOfColumns);
        lastOff = static_cast<uint32_t>(cols[k]) * static_cast<uint32_t>(sizeof(double));
        sell.val[slot] = vals[k];
        sell.off[slot] = lastOff;
        if (diagPtr != 0 && (vals + k) == diagPtr) {
          diagSlot = slot;
        }
      }
      if (diagSlot == kVecOptNoDiag) {
        for (int k = 0; k < nnzRow; ++k) {
          if (cols[k] == row) {
            diagSlot = base + static_cast<size_t>(k) * chunkRows + lane;
            break;
          }
        }
      }
      if (diagPtr != 0) {
        assert(diagSlot != kVecOptNoDiag);
      }
      spmvDiag[static_cast<size_t>(row)] = diagSlot;

      for (size_t k = static_cast<size_t>(nnzRow); k < width; ++k) {
        const size_t slot = base + k * chunkRows + lane;
        sell.val[slot] = 0.0;
        sell.off[slot] = lastOff;
      }
    }
  }
}

void InitLevelSellSpmv(const SparseMatrix & level, VecOpt & opt) {
  PackSellMatrixRows(level, QuerySellChunkHeight(), opt.spmv, opt.spmvDiag);
}

#endif // HPCG_FORMAT_SELLC

size_t ComputeLevelAllocBytes(const VecOpt & opt) {
  size_t bytes = sizeof(VecOpt) + opt.f2cOff.capacity() * sizeof(uint32_t);
#if defined(HPCG_FORMAT_SELLC)
  bytes += opt.spmv.chunkFirst.capacity() * sizeof(local_int_t);
  bytes += opt.spmv.chunkWidth.capacity() * sizeof(size_t);
  bytes += opt.spmv.chunkData.capacity() * sizeof(size_t);
  bytes += opt.spmv.val.capacity() * sizeof(double);
  bytes += opt.spmv.off.capacity() * sizeof(uint32_t);
  bytes += opt.spmvDiag.capacity() * sizeof(size_t);
#endif
  return bytes;
}

void BuildVecOptLevel(SparseMatrix & level) {
  if (level.optimizationData != 0) {
    FreeVecOpt(level.optimizationData);
    level.optimizationData = 0;
  }

  VecOpt * opt = new VecOpt();
  InitLevelF2COffsets(level, *opt);
#if defined(HPCG_FORMAT_SELLC)
  InitLevelSellSpmv(level, *opt);
#endif
  opt->allocBytes = ComputeLevelAllocBytes(*opt);
  level.optimizationData = opt;
}

} // namespace

void BuildVecOpt(SparseMatrix & A) {
  for (SparseMatrix * level = &A; level != 0; level = level->Ac) {
    BuildVecOptLevel(*level);
  }
}

void RefreshVecOptDiagonal(SparseMatrix & A) {
#if defined(HPCG_FORMAT_SELLC)
  if (A.optimizationData == 0 || A.matrixDiagonal == 0) {
    return;
  }
  VecOpt * opt = static_cast<VecOpt *>(A.optimizationData);
  if (opt->spmv.empty() || opt->spmvDiag.size() != static_cast<size_t>(A.localNumberOfRows)) {
    return;
  }
  for (local_int_t r = 0; r < A.localNumberOfRows; ++r) {
    const size_t slot = opt->spmvDiag[static_cast<size_t>(r)];
    if (slot != kVecOptNoDiag) {
      opt->spmv.val[slot] = *(A.matrixDiagonal[r]);
    }
  }
#else
  (void)A;
#endif
}

void FreeVecOpt(void * opt) {
  delete static_cast<VecOpt *>(opt);
}

double VecOptMemoryBytes(const SparseMatrix & A) {
  double totalBytes = 0.0;
  for (const SparseMatrix * level = &A; level != 0; level = level->Ac) {
    if (level->optimizationData != 0) {
      const VecOpt * opt = static_cast<const VecOpt *>(level->optimizationData);
      totalBytes += static_cast<double>(opt->allocBytes);
    }
  }
  return totalBytes;
}

