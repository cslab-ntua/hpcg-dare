#ifndef VECOPT_HPP
#define VECOPT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>
#include "Geometry.hpp"

#if !defined(HPCG_FORMAT_CSR) && !defined(HPCG_FORMAT_SELLC)
#define HPCG_FORMAT_SELLC
#endif

#if (defined(HPCG_FORMAT_CSR) + defined(HPCG_FORMAT_SELLC)) != 1
#error "Define exactly one of HPCG_FORMAT_CSR or HPCG_FORMAT_SELLC"
#endif

struct SparseMatrix_STRUCT;
typedef struct SparseMatrix_STRUCT SparseMatrix;

static const size_t kVecOptNoDiag = static_cast<size_t>(-1);

inline const char * VecOptFormatName() {
#if defined(HPCG_FORMAT_SELLC)
  return "SELLC";
#else
  return "CSR";
#endif
}

/*!
  Column-major SELL-C slice storage with dynamic runtime chunk height C = VLMAX(e64m1).
  Each chunk c covers rows [chunkFirst[c], chunkFirst[c + 1]) with chunkWidth[c] column slots.
 */
struct SellMatrix {
  size_t chunkHeight;                  //!< Runtime SELL-C slice height C (= VLMAX(e64m1)).
  std::vector<local_int_t> chunkFirst; //!< Row boundaries [chunkFirst[c], chunkFirst[c + 1]) (size nChunks + 1).
  std::vector<size_t> chunkWidth;      //!< Max nonzeros per row in chunk c (size nChunks).
  std::vector<size_t> chunkData;       //!< Prefix sum of entry offsets in val/off (size nChunks + 1; sentinel = val.size()).
  std::vector<double> val;             //!< Column-major zero-padded nonzero values.
  std::vector<uint32_t> off;           //!< Precomputed byte offsets col * sizeof(double) (padded with last valid offset).

  SellMatrix() : chunkHeight(0) {}
  size_t numChunks() const { return chunkWidth.size(); }
  bool empty() const { return val.empty(); }
};

/*!
  Per-level RVV optimization state owned exclusively by SparseMatrix::optimizationData.
  (MGData::optimizationData remains untouched so ownership never aliases.)
 */
struct VecOpt {
  std::vector<uint32_t> f2cOff;        //!< Precomputed byte offsets f2cOperator[i] * sizeof(double).
#if defined(HPCG_FORMAT_SELLC)
  SellMatrix spmv;                     //!< Natural-order SELL-C SpMV matrix.
  std::vector<size_t> spmvDiag;        //!< Slot index inside spmv.val for each row's diagonal entry.
  SellMatrix symgs;                    //!< Level-scheduled, diagonal-excluded SELL-C SYMGS matrix.
  std::vector<size_t> symgsGroupChunk; //!< Chunk boundaries [symgsGroupChunk[g], symgsGroupChunk[g + 1]) per level group.
  std::vector<local_int_t> symgsPerm;  //!< Original row index for each permuted position p in [0, nrow).
  std::vector<uint32_t> symgsRowOff;   //!< Precomputed byte offsets symgsPerm[p] * sizeof(double) for r gather / x scatter.
  std::vector<double> symgsInvDiag;    //!< Precomputed 1.0 / diag[symgsPerm[p]] in permuted order.
  size_t symgsMaxChunksInGroup;        //!< Maximum number of SELL-C chunks in any single level group.
#endif
  size_t allocBytes;                   //!< Total bytes retained for this level's VecOpt state.

#if defined(HPCG_FORMAT_SELLC)
  VecOpt() : symgsMaxChunksInGroup(0), allocBytes(0) {}
#else
  VecOpt() : allocBytes(0) {}
#endif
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
