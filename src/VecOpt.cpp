#include "VecOpt.hpp"
#include <cassert>
#include <limits>
#include "SparseMatrix.hpp"

namespace {

/**
 * Populate precomputed 32-bit fine-grid byte offsets for one MG level when
 * local column byte offsets fit safely inside uint32_t.
 */
void InitLevelF2COffsets(const SparseMatrix & level, VecOpt & opt) {
  if (level.mgData == 0 || level.mgData->rc == 0 || level.mgData->f2cOperator == 0) {
    return;
  }
  const local_int_t nc = level.mgData->rc->localLength;
  if (nc <= 0) {
    return;
  }
  const uint64_t maxByteCols =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / sizeof(double);
  if (level.localNumberOfColumns <= 0 || static_cast<uint64_t>(level.localNumberOfColumns) > maxByteCols) {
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

void BuildVecOptLevel(SparseMatrix & level) {
  if (level.optimizationData != 0) {
    FreeVecOpt(level.optimizationData);
    level.optimizationData = 0;
  }

  VecOpt * opt = new VecOpt();
  InitLevelF2COffsets(level, *opt);
  opt->allocBytes = sizeof(VecOpt) + opt->f2cOff.capacity() * sizeof(uint32_t);
  level.optimizationData = opt;
}

} // namespace

void BuildVecOpt(SparseMatrix & A) {
  for (SparseMatrix * level = &A; level != 0; level = level->Ac) {
    BuildVecOptLevel(*level);
  }
}

void RefreshVecOptDiagonal(SparseMatrix & A) {
  // Phase 1 caches only f2cOff; Phases 2-3 will refresh SELL-C diagonals here.
  (void)A;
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

