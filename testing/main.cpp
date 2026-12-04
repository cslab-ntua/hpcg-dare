// Run from testing/: make -j && make run
// Single-process numerical check: reference calls, RVV calls, comparisons.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif
#ifdef SDV_TRACING
  #include "sdv_tracing.h"
#endif
#include "hpcg.hpp"
#include "CGData.hpp"
#include "GenerateGeometry.hpp"
#include "GenerateProblem_ref.hpp"
#include "SetupHalo_ref.hpp"
#include "GenerateCoarseProblem.hpp"
#include "OptimizeProblem.hpp"
#include "VecOpt.hpp"
#include "ComputeDotProduct.hpp"
#include "ComputeDotProduct_ref.hpp"
#include "ComputeWAXPBY.hpp"
#include "ComputeWAXPBY_ref.hpp"
#include "ComputeSPMV.hpp"
#include "ComputeSPMV_ref.hpp"
#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"
#include "ComputeRestriction.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeProlongation.hpp"
#include "ComputeProlongation_ref.hpp"
#include "ComputeMG.hpp"
#include "ComputeMG_ref.hpp"

// Required by the existing HPCG sources linked by the Makefile.
std::ofstream HPCG_fout;

// Save a copy, because later MG calls overwrite the multigrid work vectors.
std::vector<double> snapshot(const Vector &v) {
  return std::vector<double>(v.values, v.values + v.localLength);
}

static int g_comparisons = 0;

// Non-finite results fail. Small floating-point rounding differences are allowed.
bool compare(const char *name, const std::vector<double> &ref,
             const std::vector<double> &vec, int ref_status, int vec_status) {
  ++g_comparisons;
  const double atol = 1e-12, rtol = 1e-10;
  bool pass = ref_status == 0 && vec_status == 0 && ref.size() == vec.size();
  double max_error = 0.0;
  for (size_t i = 0; i < std::min(ref.size(), vec.size()); ++i) {
    if (!std::isfinite(ref[i]) || !std::isfinite(vec[i])) {
      pass = false;
      max_error = std::numeric_limits<double>::infinity();
    } else {
      double error = std::abs(vec[i] - ref[i]);
      max_error = std::max(max_error, error);
      if (error > atol + rtol * std::abs(ref[i])) pass = false;
    }
  }
  std::cout << (pass ? "PASS " : "FAIL ") << name
            << " max_abs_error=" << max_error << '\n';
  return pass;
}

static bool VerifyVecOptSetup(SparseMatrix &A, CGData &cgdata,
                              Vector &b, Vector &initial, Vector &exact) {
  ++g_comparisons;
  int opt_status = OptimizeProblem(A, cgdata, b, initial, exact);
  double opt_mem = OptimizeProblemMemoryUse(A);
  bool ok = (opt_status == 0) && (opt_mem > 0.0);
  size_t mismatches = 0;

  for (const SparseMatrix *level = &A; level != 0; level = level->Ac) {
    if (level->optimizationData == 0) {
      ok = false;
      ++mismatches;
      continue;
    }
    const VecOpt *opt = static_cast<const VecOpt *>(level->optimizationData);
    if (level->mgData != 0) {
      const local_int_t nc = level->mgData->rc->localLength;
      if (opt->f2cOff.size() != static_cast<size_t>(nc)) {
        ok = false;
        ++mismatches;
      } else {
        const local_int_t *const f2c = level->mgData->f2cOperator;
        for (local_int_t i = 0; i < nc; ++i) {
          const uint32_t expected =
              static_cast<uint32_t>(f2c[i]) * static_cast<uint32_t>(sizeof(double));
          if (opt->f2cOff[static_cast<size_t>(i)] != expected) {
            ok = false;
            ++mismatches;
          }
        }
      }
    }
#if defined(HPCG_FORMAT_SELLC)
    const size_t nRows = static_cast<size_t>(level->localNumberOfRows);
    const size_t nChunks = opt->spmv.numChunks();
    if (nRows > 0) {
      if (opt->spmv.empty() ||
          opt->spmv.chunkFirst.size() != nChunks + 1 ||
          opt->spmv.chunkData.size() != nChunks + 1 ||
          opt->spmv.chunkFirst.front() != 0 ||
          opt->spmv.chunkFirst.back() != level->localNumberOfRows ||
          opt->spmv.chunkData.front() != 0 ||
          opt->spmv.chunkData.back() != opt->spmv.val.size() ||
          opt->spmv.off.size() != opt->spmv.val.size() ||
          opt->spmvDiag.size() != nRows) {
        ok = false;
        ++mismatches;
      } else {
        for (size_t r = 0; r < nRows; ++r) {
          const size_t slot = opt->spmvDiag[r];
          if (slot >= opt->spmv.val.size() ||
              opt->spmv.val[slot] != *(level->matrixDiagonal[r])) {
            ok = false;
            ++mismatches;
            break;
          }
        }
      }

      const size_t nSymgsChunks = opt->symgs.numChunks();
      if (nSymgsChunks == 0 ||
          opt->symgs.chunkHeight == 0 ||
          opt->symgsGroupChunk.size() < 2 ||
          opt->symgsGroupChunk.front() != 0 ||
          opt->symgsGroupChunk.back() != nSymgsChunks ||
          opt->symgs.chunkFirst.size() != nSymgsChunks + 1 ||
          opt->symgs.chunkFirst.front() != 0 ||
          opt->symgs.chunkFirst.back() != level->localNumberOfRows ||
          opt->symgs.chunkData.size() != nSymgsChunks + 1 ||
          opt->symgs.chunkData.front() != 0 ||
          opt->symgs.chunkData.back() != opt->symgs.val.size() ||
          opt->symgs.off.size() != opt->symgs.val.size() ||
          opt->symgsPerm.size() != nRows ||
          opt->symgsRowOff.size() != nRows ||
          opt->symgsInvDiag.size() != nRows) {
        ok = false;
        ++mismatches;
      } else {
        const size_t nGroups = opt->symgsGroupChunk.size() - 1;
        std::vector<char> seen(nRows, 0);
        std::vector<size_t> rowGroup(nRows, 0);
        size_t maxChunks = 0;
        bool symgsOk = true;

        for (size_t g = 0; g < nGroups && symgsOk; ++g) {
          const size_t cBegin = opt->symgsGroupChunk[g];
          const size_t cEnd = opt->symgsGroupChunk[g + 1];
          if (cBegin >= cEnd || cEnd > nSymgsChunks) {
            symgsOk = false;
            break;
          }
          if (cEnd - cBegin > maxChunks) {
            maxChunks = cEnd - cBegin;
          }
          for (size_t c = cBegin; c < cEnd && symgsOk; ++c) {
            const size_t first = static_cast<size_t>(opt->symgs.chunkFirst[c]);
            const size_t end = static_cast<size_t>(opt->symgs.chunkFirst[c + 1]);
            if (end <= first || end > nRows || (end - first) > opt->symgs.chunkHeight) {
              symgsOk = false;
              break;
            }
            const size_t chunkRows = end - first;
            const size_t width = opt->symgs.chunkWidth[c];
            const size_t base = opt->symgs.chunkData[c];
            if (base + width * chunkRows > opt->symgs.val.size()) {
              symgsOk = false;
              break;
            }
            for (size_t lane = 0; lane < chunkRows; ++lane) {
              const size_t p = first + lane;
              const local_int_t origRow = opt->symgsPerm[p];
              if (origRow < 0 || origRow >= level->localNumberOfRows ||
                  seen[static_cast<size_t>(origRow)]) {
                symgsOk = false;
                break;
              }
              seen[static_cast<size_t>(origRow)] = 1;
              rowGroup[static_cast<size_t>(origRow)] = g;

              const uint32_t expectedRowOff =
                  static_cast<uint32_t>(origRow) * static_cast<uint32_t>(sizeof(double));
              const double expectedInvDiag = 1.0 / *(level->matrixDiagonal[origRow]);
              if (opt->symgsRowOff[p] != expectedRowOff ||
                  std::abs(opt->symgsInvDiag[p] - expectedInvDiag) >
                      1e-15 * std::abs(expectedInvDiag)) {
                symgsOk = false;
                break;
              }
              for (size_t k = 0; k < width; ++k) {
                const size_t slot = base + k * chunkRows + lane;
                if (opt->symgs.val[slot] != 0.0 && opt->symgs.off[slot] == expectedRowOff) {
                  symgsOk = false;
                  break;
                }
              }
              if (!symgsOk) {
                break;
              }
            }
          }
        }

        if (symgsOk && maxChunks != opt->symgsMaxChunksInGroup) {
          symgsOk = false;
        }
        for (size_t r = 0; r < nRows && symgsOk; ++r) {
          if (!seen[r]) {
            symgsOk = false;
            break;
          }
          const int nnzRow = static_cast<int>(level->nonzerosInRow[r]);
          const local_int_t *const cols = level->mtxIndL[r];
          for (int k = 0; k < nnzRow; ++k) {
            if (cols[k] >= 0 && static_cast<size_t>(cols[k]) < r) {
              if (rowGroup[static_cast<size_t>(cols[k])] >= rowGroup[r]) {
                symgsOk = false;
                break;
              }
            }
          }
        }

        if (!symgsOk) {
          ok = false;
          ++mismatches;
        }
      }
    }
#endif
  }

  std::cout << (ok ? "PASS " : "FAIL ")
            << "OptimizeProblem (" << VecOptFormatName() << ") mismatches=" << mismatches
            << " mem_bytes=" << opt_mem << '\n';
  return ok;
}

static int VerifyReplaceDiagonalPair(const char *spmv_label, const char *symgs_label,
                                     SparseMatrix &A, Vector &x, const Vector &b,
                                     Vector &out_ref, Vector &out_vec) {
  int failures = 0;

  ZeroVector(out_ref);
  const int spmv_ref_status = ComputeSPMV_ref(A, x, out_ref);
  const std::vector<double> spmv_ref_vals = snapshot(out_ref);

  ZeroVector(out_vec);
  const int spmv_vec_status = ComputeSPMV(A, x, out_vec);
  const std::vector<double> spmv_vec_vals = snapshot(out_vec);
  failures += !compare(spmv_label, spmv_ref_vals, spmv_vec_vals,
                       spmv_ref_status, spmv_vec_status);

  CopyVector(x, out_ref);
  const int symgs_ref_status = ComputeSYMGS_ref(A, b, out_ref);
  const std::vector<double> symgs_ref_vals = snapshot(out_ref);

  CopyVector(x, out_vec);
  const int symgs_vec_status = ComputeSYMGS(A, b, out_vec);
  const std::vector<double> symgs_vec_vals = snapshot(out_vec);
  failures += !compare(symgs_label, symgs_ref_vals, symgs_vec_vals,
                       symgs_ref_status, symgs_vec_status);

#if defined(HPCG_FORMAT_SELLC)
  if (A.optimizationData != 0) {
    const VecOpt *opt = static_cast<const VecOpt *>(A.optimizationData);
    const size_t nRows = static_cast<size_t>(A.localNumberOfRows);
    if (opt->symgsPerm.size() == nRows && opt->symgsInvDiag.size() == nRows) {
      for (size_t p = 0; p < nRows; ++p) {
        const local_int_t r = opt->symgsPerm[p];
        const double expectedInvDiag = 1.0 / *(A.matrixDiagonal[r]);
        if (std::abs(opt->symgsInvDiag[p] - expectedInvDiag) >
            1e-15 * std::abs(expectedInvDiag)) {
          std::cout << "FAIL " << symgs_label << " invDiag refresh mismatch at row=" << r << '\n';
          ++failures;
          break;
        }
      }
    }
  }
#endif

  return failures;
}

static int VerifyReplaceDiagonalLifecycle(SparseMatrix &A, Vector &x,
                                          const Vector &b, Vector &out_ref,
                                          Vector &out_vec) {
  const local_int_t n = A.localNumberOfRows;
  Vector origDiagA, scaledDiagA;
  InitializeVector(origDiagA, n);
  InitializeVector(scaledDiagA, n);
  CopyMatrixDiagonal(A, origDiagA);
  for (local_int_t i = 0; i < n; ++i) {
    scaledDiagA.values[i] = origDiagA.values[i] * static_cast<double>((i % 7) + 2);
  }

  int failures = 0;
  ReplaceMatrixDiagonal(A, scaledDiagA);
  failures += VerifyReplaceDiagonalPair("SPMV (diag scaled)", "SYMGS (diag scaled)",
                                        A, x, b, out_ref, out_vec);

  ReplaceMatrixDiagonal(A, origDiagA);
  failures += VerifyReplaceDiagonalPair("SPMV (diag restored)", "SYMGS (diag restored)",
                                        A, x, b, out_ref, out_vec);

  DeleteVector(origDiagA);
  DeleteVector(scaledDiagA);
  return failures;
}

int main(int argc, char **argv) {
  #ifdef SDV_TRACING
    // printf("SDV tracing enabled\n");
    trace_init();
    trace_disable(); // Exclude argument parsing, setup, and reference calls.
  #endif
  // Accept the existing Makefile's arguments: nx ny nz threads output_directory.
  // The last argument is accepted for compatibility; outputs are saved in memory.
  int nx = 8, ny = 8, nz = 8, threads = 1;
  if (argc != 1 && argc != 6) {
    std::cerr << "Usage: " << argv[0] << " [nx ny nz threads output_directory]\n";
    return 2;
  }
  if (argc == 6) {
    try {
      for (int i = 1; i <= 4; ++i) {
        size_t used = 0;
        int value = std::stoi(argv[i], &used);
        if (argv[i][used] != '\0' || value <= 0) throw 0;
        if (i == 1) nx = value;
        if (i == 2) ny = value;
        if (i == 3) nz = value;
        if (i == 4) threads = value;
      }
    } catch (...) {
      std::cerr << "Grid dimensions and threads must be positive integers\n";
      return 2;
    }
  }
  // Coarse grids are needed to call restriction/prolongation and MG.
  if (nx % 2 || ny % 2 || nz % 2 ||
      static_cast<long long>(nx) * ny > std::numeric_limits<int>::max() / nz / 27) {
    std::cerr << "Use positive even grid dimensions within the 32-bit index range\n";
    return 2;
  }
#ifndef HPCG_NO_OPENMP
  omp_set_dynamic(0);
  omp_set_num_threads(threads);
#else
  if (threads != 1) {
    std::cerr << "Serial build requires threads=1\n";
    return 2;
  }
#endif

  // 1. SETUP: both sets of calls share the same matrix and original inputs.
  Geometry *geometry = new Geometry;
  GenerateGeometry(1, 0, threads, 0, 0, 0, nx, ny, nz, 1, 1, 1, geometry);
  SparseMatrix A;
  InitializeSparseMatrix(A, geometry);
  Vector b, initial, exact;
  GenerateProblem_ref(A, &b, &initial, &exact);
  SetupHalo_ref(A);
  // Match the 4-level MG hierarchy of full benchmark runs when dimensions allow.
  int numberOfMgLevels = 4;
  SparseMatrix * curLevelMatrix = &A;
  for (int level = 1; level < numberOfMgLevels; ++level) {
    if (curLevelMatrix->geom->nx % 2 || curLevelMatrix->geom->ny % 2 || curLevelMatrix->geom->nz % 2) break;
    GenerateCoarseProblem(*curLevelMatrix);
    curLevelMatrix = curLevelMatrix->Ac;
  }
  const local_int_t n = A.localNumberOfRows;
  const local_int_t ncol = A.localNumberOfColumns;

  CGData cgdata;
  InitializeSparseCGData(A, cgdata);

  Vector x, y, out_ref, out_vec;
  InitializeVector(x, ncol);
  InitializeVector(y, ncol);
  InitializeVector(out_ref, ncol);
  InitializeVector(out_vec, ncol);
  for (local_int_t i = 0; i < ncol; ++i) {
    x.values[i] = std::sin(0.17 * (i + 1));
    y.values[i] = std::cos(0.31 * (i + 1));
  }
  // Standalone restriction/prolongation inputs. These must be restored because
  // MG overwrites A.mgData->Axf, rc, and xc.
  const std::vector<double> axf_input = snapshot(x);
  std::vector<double> xc_input(A.mgData->xc->localLength);
  for (size_t i = 0; i < xc_input.size(); ++i) xc_input[i] = 0.1 * (i + 1);

  // 2. ALL REFERENCE CALLS FIRST. Save each result immediately in memory.
  std::cout << "Reference kernels\n";
  double dot_ref = 0.0, time_ref = 0.0;
  int dot_ref_status = ComputeDotProduct_ref(n, x, y, dot_ref, time_ref);

  double dot_ref_eq = 0.0, time_ref_eq = 0.0;
  int dot_ref_status_eq = ComputeDotProduct_ref(n, x, x, dot_ref_eq, time_ref_eq);

  ZeroVector(out_ref);
  int wax_ref_status = ComputeWAXPBY_ref(n, 0.3, x, -0.8, y, out_ref);
  const std::vector<double> wax_ref = snapshot(out_ref);

  // Additional WAXPBY paths that CG actually uses (see src/CG.cpp):
  // alpha==1 with beta==1, the (1,0) copy, and aliased w==y / w==x.
  ZeroVector(out_ref);
  int wax11_ref_status = ComputeWAXPBY_ref(n, 1.0, x, 1.0, y, out_ref);
  const std::vector<double> wax11_ref = snapshot(out_ref);

  ZeroVector(out_ref);
  int waxcopy_ref_status = ComputeWAXPBY_ref(n, 1.0, x, 0.0, y, out_ref);
  const std::vector<double> waxcopy_ref = snapshot(out_ref);

  CopyVector(y, out_ref);
  int waxwy_ref_status = ComputeWAXPBY_ref(n, 1.0, x, 0.5, out_ref, out_ref); // w == y
  const std::vector<double> waxwy_ref = snapshot(out_ref);

  CopyVector(x, out_ref);
  int waxwx_ref_status = ComputeWAXPBY_ref(n, 1.0, out_ref, 0.5, y, out_ref); // w == x
  const std::vector<double> waxwx_ref = snapshot(out_ref);

  ZeroVector(out_ref);
  int spmv_ref_status = ComputeSPMV_ref(A, x, out_ref);
  const std::vector<double> spmv_ref = snapshot(out_ref);

  CopyVector(x, out_ref); // SYMGS modifies its initial solution.
  int symgs_ref_status = ComputeSYMGS_ref(A, b, out_ref);
  const std::vector<double> symgs_ref = snapshot(out_ref);

  std::copy(axf_input.begin(), axf_input.end(), A.mgData->Axf->values);
  ZeroVector(*A.mgData->rc);
  int restriction_ref_status = ComputeRestriction_ref(A, b);
  const std::vector<double> restriction_ref = snapshot(*A.mgData->rc);

  std::copy(xc_input.begin(), xc_input.end(), A.mgData->xc->values);
  CopyVector(x, out_ref); // Prolongation adds into the existing fine vector.
  int prolongation_ref_status = ComputeProlongation_ref(A, out_ref);
  const std::vector<double> prolongation_ref = snapshot(out_ref);

  ZeroVector(*A.mgData->rc);
  ZeroVector(*A.mgData->xc);
  ZeroVector(*A.mgData->Axf);
  ZeroVector(out_ref);
  int mg_ref_status = ComputeMG_ref(A, b, out_ref);
  const std::vector<double> mg_ref = snapshot(out_ref);

  // Build VecOpt optimization state before exercising optimized kernels.
  int failures = 0;
  failures += !VerifyVecOptSetup(A, cgdata, b, initial, exact);

  // 3. ALL VECTORISED CALLS SECOND, using the same original inputs.
  std::cout << "Vectorised kernels\n";
  bool optimized = true;
  double dot_vec = 0.0, time_vec = 0.0;
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("DotProduct (x!=y)");
  #endif
  int dot_vec_status = ComputeDotProduct(n, x, y, dot_vec, time_vec, optimized);
  #ifdef SDV_TRACING
    trace_end_region("DotProduct (x!=y)");
    trace_disable();
  #endif

  double dot_vec_eq = 0.0, time_vec_eq = 0.0;
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("DotProduct (x==y)");
  #endif
  int dot_vec_status_eq = ComputeDotProduct(n, x, x, dot_vec_eq, time_vec_eq, optimized);
  #ifdef SDV_TRACING
    trace_end_region("DotProduct (x==y)");
    trace_disable();
  #endif

  ZeroVector(out_vec);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("WAXPBY");
  #endif
  int wax_vec_status = ComputeWAXPBY(n, 0.3, x, -0.8, y, out_vec, optimized);
  #ifdef SDV_TRACING
    trace_end_region("WAXPBY");
    trace_disable();
  #endif
  const std::vector<double> wax_vec = snapshot(out_vec);

  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("WAXPBY paths");
  #endif
  ZeroVector(out_vec);
  int wax11_vec_status = ComputeWAXPBY(n, 1.0, x, 1.0, y, out_vec, optimized);
  const std::vector<double> wax11_vec = snapshot(out_vec);

  ZeroVector(out_vec);
  int waxcopy_vec_status = ComputeWAXPBY(n, 1.0, x, 0.0, y, out_vec, optimized);
  const std::vector<double> waxcopy_vec = snapshot(out_vec);

  CopyVector(y, out_vec);
  int waxwy_vec_status = ComputeWAXPBY(n, 1.0, x, 0.5, out_vec, out_vec, optimized); // w == y
  const std::vector<double> waxwy_vec = snapshot(out_vec);

  CopyVector(x, out_vec);
  int waxwx_vec_status = ComputeWAXPBY(n, 1.0, out_vec, 0.5, y, out_vec, optimized); // w == x
  const std::vector<double> waxwx_vec = snapshot(out_vec);
  #ifdef SDV_TRACING
    trace_end_region("WAXPBY paths");
    trace_disable();
  #endif

  ZeroVector(out_vec);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("SPMV");
  #endif
  int spmv_vec_status = ComputeSPMV(A, x, out_vec);
  #ifdef SDV_TRACING
    trace_end_region("SPMV");
    trace_disable();
  #endif
  const std::vector<double> spmv_vec = snapshot(out_vec);

  CopyVector(x, out_vec);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("SYMGS");
  #endif
  int symgs_vec_status = ComputeSYMGS(A, b, out_vec);
  #ifdef SDV_TRACING
    trace_end_region("SYMGS");
    trace_disable();
  #endif
  const std::vector<double> symgs_vec = snapshot(out_vec);

  std::copy(axf_input.begin(), axf_input.end(), A.mgData->Axf->values);
  ZeroVector(*A.mgData->rc);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("Restriction");
  #endif
  int restriction_vec_status = ComputeRestriction(A, b);
  #ifdef SDV_TRACING
    trace_end_region("Restriction");
    trace_disable();
  #endif
  const std::vector<double> restriction_vec = snapshot(*A.mgData->rc);

  std::copy(xc_input.begin(), xc_input.end(), A.mgData->xc->values);
  CopyVector(x, out_vec);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("Prolongation");
  #endif
  int prolongation_vec_status = ComputeProlongation(A, out_vec);
  #ifdef SDV_TRACING
    trace_end_region("Prolongation");
    trace_disable();
  #endif
  const std::vector<double> prolongation_vec = snapshot(out_vec);

  ZeroVector(*A.mgData->rc);
  ZeroVector(*A.mgData->xc);
  ZeroVector(*A.mgData->Axf);
  ZeroVector(out_vec);
  #ifdef SDV_TRACING
    trace_enable();
    trace_begin_region("MG");
  #endif
  int mg_vec_status = ComputeMG(A, b, out_vec);
  #ifdef SDV_TRACING
    trace_end_region("MG");
    trace_disable();
  #endif
  const std::vector<double> mg_vec = snapshot(out_vec);

  // 4. COMPARE THE SAVED RESULTS.
  failures += !compare("DotProduct (x!=y)", {dot_ref}, {dot_vec}, dot_ref_status, dot_vec_status);
  failures += !compare("DotProduct (x==y)", {dot_ref_eq}, {dot_vec_eq}, dot_ref_status_eq, dot_vec_status_eq);
  failures += !compare("WAXPBY", wax_ref, wax_vec, wax_ref_status, wax_vec_status);
  failures += !compare("WAXPBY (alpha=1,beta=1)", wax11_ref, wax11_vec, wax11_ref_status, wax11_vec_status);
  failures += !compare("WAXPBY (1,0) copy", waxcopy_ref, waxcopy_vec, waxcopy_ref_status, waxcopy_vec_status);
  failures += !compare("WAXPBY (w==y)", waxwy_ref, waxwy_vec, waxwy_ref_status, waxwy_vec_status);
  failures += !compare("WAXPBY (w==x)", waxwx_ref, waxwx_vec, waxwx_ref_status, waxwx_vec_status);
  failures += !compare("SPMV", spmv_ref, spmv_vec, spmv_ref_status, spmv_vec_status);
  failures += !compare("SYMGS", symgs_ref, symgs_vec, symgs_ref_status, symgs_vec_status);
  failures += !compare("Restriction", restriction_ref, restriction_vec, restriction_ref_status, restriction_vec_status);
  failures += !compare("Prolongation", prolongation_ref, prolongation_vec, prolongation_ref_status, prolongation_vec_status);
  failures += !compare("MG", mg_ref, mg_vec, mg_ref_status, mg_vec_status);
  failures += VerifyReplaceDiagonalLifecycle(A, x, b, out_ref, out_vec);
  std::cout << g_comparisons << " comparisons, " << failures << " failures\n";

  DeleteCGData(cgdata);
  DeleteVector(x); DeleteVector(y);
  DeleteVector(out_ref); DeleteVector(out_vec);
  DeleteVector(b); DeleteVector(initial); DeleteVector(exact);
  DeleteMatrix(A);
  return failures ? 1 : 0;
}

