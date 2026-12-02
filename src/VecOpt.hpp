#ifndef VECOPT_HPP
#define VECOPT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>
#include "Geometry.hpp"

struct SparseMatrix_STRUCT;
typedef struct SparseMatrix_STRUCT SparseMatrix;

/*!
  Per-level RVV optimization state owned exclusively by SparseMatrix::optimizationData.
  (MGData::optimizationData remains untouched so ownership never aliases.)
 */
struct VecOpt {
  std::vector<uint32_t> f2cOff; //!< Precomputed byte offsets f2cOperator[i] * sizeof(double).
  size_t allocBytes;            //!< Total bytes retained for this level's VecOpt state.

  VecOpt() : allocBytes(0) {}
};

//! Allocate and populate per-level VecOpt state across the MG hierarchy rooted at A.
void BuildVecOpt(SparseMatrix & A);

//! Refresh cached diagonal entries inside A.optimizationData after ReplaceMatrixDiagonal.
void RefreshVecOptDiagonal(SparseMatrix & A);

//! Release a VecOpt object allocated by BuildVecOpt (no-op when opt is null).
void FreeVecOpt(void * opt);

//! Return local bytes allocated across A and all coarse levels in A->Ac.
double VecOptMemoryBytes(const SparseMatrix & A);

#endif // VECOPT_HPP
