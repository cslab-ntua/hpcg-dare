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

struct DescOffDiagDegree {
  const std::vector<size_t> * deg;
  bool operator()(local_int_t a, local_int_t b) const {
    return (*deg)[static_cast<size_t>(a)] > (*deg)[static_cast<size_t>(b)];
  }
};

/**
 * Build level-scheduled, diagonal-excluded SELL-C storage for ComputeSYMGS.
 * Each local row r receives dependency group:
 *   group[r] = max(0, max_{c < r, A_{rc} != 0} (group[c] + 1))
 * Rows within each independent group are stable-sorted by descending
 * off-diagonal degree and sliced into SELL-C chunks of height <= VLMAX(e64m1).
 */
void InitLevelSellSymgs(const SparseMatrix & level, VecOpt & opt) {
  const local_int_t nrow = level.localNumberOfRows;
  const size_t chunkHeight = QuerySellChunkHeight();
  if (nrow <= 0 || chunkHeight == 0 || level.matrixDiagonal == 0 || !FitsUint32ByteOffsets(level)) {
    return;
  }

  const size_t nRows = static_cast<size_t>(nrow);
  std::vector<size_t> group(nRows, 0);
  std::vector<size_t> offDiagNnz(nRows, 0);
  std::vector<int> diagPos(nRows, -1);
  size_t nGroups = 0;

  for (local_int_t r = 0; r < nrow; ++r) {
    const int nnzRow = static_cast<int>(level.nonzerosInRow[r]);
    assert(nnzRow >= 0);
    const double * const vals = level.matrixValues[r];
    const local_int_t * const cols = level.mtxIndL[r];
    const double * const diagPtr = level.matrixDiagonal[r];

    size_t g = 0;
    int dPos = -1;
    for (int k = 0; k < nnzRow; ++k) {
      const local_int_t c = cols[k];
      assert(c >= 0 && c < level.localNumberOfColumns);
      if (diagPtr != 0 && (vals + k) == diagPtr) {
        dPos = k;
      }
      if (c >= 0 && c < r) {
        const size_t dep = group[static_cast<size_t>(c)] + 1;
        if (dep > g) {
          g = dep;
        }
      }
    }
    if (dPos < 0) {
      for (int k = 0; k < nnzRow; ++k) {
        if (cols[k] == r) {
          dPos = k;
          break;
        }
      }
    }
    if (diagPtr == 0 || dPos < 0 || *diagPtr == 0.0) {
      // Missing or zero diagonal: leave opt.symgs empty so ComputeSYMGS falls back cleanly.
      return;
    }

    group[static_cast<size_t>(r)] = g;
    diagPos[static_cast<size_t>(r)] = dPos;
    offDiagNnz[static_cast<size_t>(r)] = static_cast<size_t>(nnzRow - 1);
    if (g + 1 > nGroups) {
      nGroups = g + 1;
    }
  }

  std::vector<size_t> groupRowOffset(nGroups + 1, 0);
  for (size_t r = 0; r < nRows; ++r) {
    ++groupRowOffset[group[r] + 1];
  }
  for (size_t g = 0; g < nGroups; ++g) {
    groupRowOffset[g + 1] += groupRowOffset[g];
  }

  opt.symgsPerm.resize(nRows);
  std::vector<size_t> writePos(groupRowOffset.begin(), groupRowOffset.begin() + static_cast<std::ptrdiff_t>(nGroups));
  for (local_int_t r = 0; r < nrow; ++r) {
    const size_t g = group[static_cast<size_t>(r)];
    opt.symgsPerm[writePos[g]++] = r;
  }

  const DescOffDiagDegree descDeg = { &offDiagNnz };
  opt.symgsGroupChunk.resize(nGroups + 1);
  size_t totalChunks = 0;
  size_t maxChunksInGroup = 0;
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t gBegin = groupRowOffset[g];
    const size_t gEnd = groupRowOffset[g + 1];
    std::stable_sort(opt.symgsPerm.begin() + static_cast<std::ptrdiff_t>(gBegin),
                     opt.symgsPerm.begin() + static_cast<std::ptrdiff_t>(gEnd),
                     descDeg);

    opt.symgsGroupChunk[g] = totalChunks;
    const size_t gRows = gEnd - gBegin;
    const size_t gChunks = (gRows + chunkHeight - 1) / chunkHeight;
    totalChunks += gChunks;
    if (gChunks > maxChunksInGroup) {
      maxChunksInGroup = gChunks;
    }
  }
  opt.symgsGroupChunk[nGroups] = totalChunks;
  opt.symgsMaxChunksInGroup = maxChunksInGroup;

  SellMatrix & sell = opt.symgs;
  sell.chunkHeight = chunkHeight;
  sell.chunkFirst.resize(totalChunks + 1);
  sell.chunkWidth.resize(totalChunks);
  sell.chunkData.resize(totalChunks + 1);

  size_t totalSlots = 0;
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t gRowStart = groupRowOffset[g];
    const size_t gRowEnd = groupRowOffset[g + 1];
    const size_t cBegin = opt.symgsGroupChunk[g];
    const size_t cEnd = opt.symgsGroupChunk[g + 1];

    for (size_t c = cBegin; c < cEnd; ++c) {
      const size_t first = gRowStart + (c - cBegin) * chunkHeight;
      const size_t end = std::min(first + chunkHeight, gRowEnd);
      const size_t chunkRows = end - first;
      sell.chunkFirst[c] = static_cast<local_int_t>(first);
      sell.chunkData[c] = totalSlots;

      size_t maxWidth = 0;
      for (size_t p = first; p < end; ++p) {
        const size_t w = offDiagNnz[static_cast<size_t>(opt.symgsPerm[p])];
        if (w > maxWidth) {
          maxWidth = w;
        }
      }
      sell.chunkWidth[c] = maxWidth;
      totalSlots += maxWidth * chunkRows;
    }
  }
  sell.chunkFirst[totalChunks] = nrow;
  sell.chunkData[totalChunks] = totalSlots;

  sell.val.assign(totalSlots, 0.0);
  sell.off.assign(totalSlots, 0u);
  opt.symgsRowOff.resize(nRows);
  opt.symgsInvDiag.resize(nRows);

  for (size_t c = 0; c < totalChunks; ++c) {
    const size_t first = static_cast<size_t>(sell.chunkFirst[c]);
    const size_t chunkRows = static_cast<size_t>(sell.chunkFirst[c + 1]) - first;
    const size_t width = sell.chunkWidth[c];
    const size_t base = sell.chunkData[c];

    for (size_t lane = 0; lane < chunkRows; ++lane) {
      const size_t p = first + lane;
      const local_int_t row = opt.symgsPerm[p];
      const int nnzRow = static_cast<int>(level.nonzerosInRow[row]);
      const int dPos = diagPos[static_cast<size_t>(row)];
      const double * const vals = level.matrixValues[row];
      const local_int_t * const cols = level.mtxIndL[row];

      opt.symgsRowOff[p] = static_cast<uint32_t>(row) * static_cast<uint32_t>(sizeof(double));
      opt.symgsInvDiag[p] = 1.0 / *(level.matrixDiagonal[row]);

      uint32_t lastOff = 0u;
      size_t outK = 0;
      for (int k = 0; k < nnzRow; ++k) {
        if (k == dPos) {
          continue;
        }
        const size_t slot = base + outK * chunkRows + lane;
        lastOff = static_cast<uint32_t>(cols[k]) * static_cast<uint32_t>(sizeof(double));
        sell.val[slot] = vals[k];
        sell.off[slot] = lastOff;
        ++outK;
      }
      assert(outK == offDiagNnz[static_cast<size_t>(row)]);

      for (size_t k = outK; k < width; ++k) {
        const size_t slot = base + k * chunkRows + lane;
        sell.val[slot] = 0.0;
        sell.off[slot] = lastOff;
      }
    }
  }
}

size_t SellMatrixAllocBytes(const SellMatrix & m) {
  size_t bytes = 0;
  bytes += m.chunkFirst.capacity() * sizeof(local_int_t);
  bytes += m.chunkWidth.capacity() * sizeof(size_t);
  bytes += m.chunkData.capacity() * sizeof(size_t);
  bytes += m.val.capacity() * sizeof(double);
  bytes += m.off.capacity() * sizeof(uint32_t);
  return bytes;
}

#endif // HPCG_FORMAT_SELLC

size_t ComputeLevelAllocBytes(const VecOpt & opt) {
  size_t bytes = sizeof(VecOpt) + opt.f2cOff.capacity() * sizeof(uint32_t);
#if defined(HPCG_FORMAT_SELLC)
  bytes += SellMatrixAllocBytes(opt.spmv);
  bytes += opt.spmvDiag.capacity() * sizeof(size_t);
  bytes += SellMatrixAllocBytes(opt.symgs);
  bytes += opt.symgsGroupChunk.capacity() * sizeof(size_t);
  bytes += opt.symgsPerm.capacity() * sizeof(local_int_t);
  bytes += opt.symgsRowOff.capacity() * sizeof(uint32_t);
  bytes += opt.symgsInvDiag.capacity() * sizeof(double);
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
  InitLevelSellSymgs(level, *opt);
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
  if (A.optimizationData == 0 || A.matrixDiagonal == 0 || A.localNumberOfRows <= 0) {
    return;
  }
  VecOpt * opt = static_cast<VecOpt *>(A.optimizationData);
  const size_t nRows = static_cast<size_t>(A.localNumberOfRows);
  if (!opt->spmv.empty() && opt->spmvDiag.size() == nRows) {
    for (local_int_t r = 0; r < A.localNumberOfRows; ++r) {
      const size_t slot = opt->spmvDiag[static_cast<size_t>(r)];
      if (slot != kVecOptNoDiag) {
        opt->spmv.val[slot] = *(A.matrixDiagonal[r]);
      }
    }
  }
  if (opt->symgsPerm.size() == nRows && opt->symgsInvDiag.size() == nRows) {
    for (size_t p = 0; p < nRows; ++p) {
      const local_int_t r = opt->symgsPerm[p];
      assert(A.matrixDiagonal[r] != 0 && *(A.matrixDiagonal[r]) != 0.0);
      opt->symgsInvDiag[p] = 1.0 / *(A.matrixDiagonal[r]);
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

