// Build from testing/: make bench (scalar _ref) or make bench REF_AUTOVEC=1 (auto-vec _ref)
// Single-process correctness + performance comparison: _ref vs RVV kernels.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif
#ifdef SDV_TRACING
#include "sdv_tracing.h"
#endif
#include <riscv_vector.h>

#include "hpcg.hpp"
#include "CGData.hpp"
#include "GenerateGeometry.hpp"
#include "GenerateProblem_ref.hpp"
#include "SetupHalo_ref.hpp"
#include "GenerateCoarseProblem.hpp"
#include "OptimizeProblem.hpp"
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

#ifndef BENCH_REF_AUTOVEC
#define BENCH_REF_AUTOVEC 0
#endif

// Required by the existing HPCG sources linked by the Makefile.
std::ofstream HPCG_fout;

namespace {

using Clock = std::chrono::steady_clock;

struct TimingStats {
  double min_ms;
  double median_ms;
  double mean_ms;
  int status;
};

struct BenchRow {
  std::string name;
  TimingStats ref;
  TimingStats opt;
  double flops;
  bool pass;
  double max_abs_error;
};

enum KernelId {
  K_DOT_XY = 0,
  K_DOT_XX,
  K_WAX_GEN,
  K_WAX_11,
  K_WAX_COPY,
  K_WAX_WY,
  K_WAX_WX,
  K_SPMV,
  K_SYMGS,
  K_RESTR,
  K_PROL,
  K_MG,
  K_COUNT
};

std::string ToLowerAscii(const std::string &s) {
  std::string out = s;
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(out[i])));
  }
  return out;
}

bool ParseKernelFilter(const std::string &spec, std::vector<bool> &enabled) {
  enabled.assign(K_COUNT, false);
  std::stringstream ss(spec);
  std::string token;
  bool any = false;
  while (std::getline(ss, token, ',')) {
    const std::string t = ToLowerAscii(token);
    if (t.empty()) return false;
    if (t == "all") {
      std::fill(enabled.begin(), enabled.end(), true);
    } else if (t == "dot" || t == "dotproduct") {
      enabled[K_DOT_XY] = true;
      enabled[K_DOT_XX] = true;
    } else if (t == "dot_xy") {
      enabled[K_DOT_XY] = true;
    } else if (t == "dot_xx") {
      enabled[K_DOT_XX] = true;
    } else if (t == "waxpby") {
      enabled[K_WAX_GEN] = true;
      enabled[K_WAX_11] = true;
      enabled[K_WAX_COPY] = true;
      enabled[K_WAX_WY] = true;
      enabled[K_WAX_WX] = true;
    } else if (t == "waxpby_gen") {
      enabled[K_WAX_GEN] = true;
    } else if (t == "waxpby_11") {
      enabled[K_WAX_11] = true;
    } else if (t == "waxpby_copy") {
      enabled[K_WAX_COPY] = true;
    } else if (t == "waxpby_wy") {
      enabled[K_WAX_WY] = true;
    } else if (t == "waxpby_wx") {
      enabled[K_WAX_WX] = true;
    } else if (t == "spmv") {
      enabled[K_SPMV] = true;
    } else if (t == "symgs") {
      enabled[K_SYMGS] = true;
    } else if (t == "restriction" || t == "restr") {
      enabled[K_RESTR] = true;
    } else if (t == "prolongation" || t == "prol") {
      enabled[K_PROL] = true;
    } else if (t == "mg") {
      enabled[K_MG] = true;
    } else {
      return false;
    }
    any = true;
  }
  return any;
}

void PrintUsage(const char *prog) {
  std::cerr << "Usage: " << prog
            << " [nx ny nz threads [iters [warmup [kernels]]]] [--kernels list]\n"
            << "Valid kernels (comma-separated): all, dot, dot_xy, dot_xx, waxpby,\n"
            << "  waxpby_gen, waxpby_11, waxpby_copy, waxpby_wy, waxpby_wx,\n"
            << "  spmv, symgs, restriction (restr), prolongation (prol), mg\n";
}

std::vector<double> Snapshot(const Vector &v) {
  return std::vector<double>(v.values, v.values + v.localLength);
}

bool ParseIntArg(const char *arg, int min_val, int &out) {
  try {
    size_t used = 0;
    int value = std::stoi(arg, &used);
    if (arg[used] != '\0' || value < min_val) return false;
    out = value;
    return true;
  } catch (...) {
    return false;
  }
}

double ComputeMgFlops(const SparseMatrix &A) {
  double flops = 0.0;
  const SparseMatrix *cur = &A;
  while (cur != 0 && cur->mgData != 0) {
    const double nnz = static_cast<double>(cur->localNumberOfNonzeros);
    flops += (cur->mgData->numberOfPresmootherSteps * 4.0 + 2.0 +
              cur->mgData->numberOfPostsmootherSteps * 4.0) * nnz;
    cur = cur->Ac;
  }
  if (cur != 0) flops += 4.0 * static_cast<double>(cur->localNumberOfNonzeros);
  return flops;
}

bool CompareResults(const std::vector<double> &ref, const std::vector<double> &vec,
                    int ref_status, int vec_status, double &max_error) {
  const double atol = 1e-12, rtol = 1e-10;
  bool pass = ref_status == 0 && vec_status == 0 && ref.size() == vec.size();
  max_error = 0.0;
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
  return pass;
}

TimingStats SummarizeSamples(std::vector<double> &samples, int status) {
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  const double median = (n % 2 == 1)
                            ? samples[n / 2]
                            : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
  return {samples.front(), median, sum / static_cast<double>(n), status};
}

/**
 * Time a kernel over `warmup` + `iters` runs, resetting inputs outside the
 * timed window and recording an optional SDV trace on iteration 0 only.
 */
template <typename ResetFn, typename KernelFn, typename SinkFn>
TimingStats RunTimed(const char *region_name, int iters, int warmup,
                     ResetFn reset_fn, KernelFn kernel_fn, SinkFn sink_fn,
                     volatile double &sink) {
  for (int w = 0; w < warmup; ++w) {
    reset_fn();
    int st = kernel_fn();
    if (st != 0) return {0.0, 0.0, 0.0, st};
    sink += sink_fn();
  }

  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
  int last_status = 0;
  for (int it = 0; it < iters; ++it) {
    reset_fn();
#ifdef SDV_TRACING
    if (it == 0) {
      trace_enable();
      trace_begin_region(region_name);
    }
#else
    (void)region_name;
#endif
    const Clock::time_point t0 = Clock::now();
    last_status = kernel_fn();
    const Clock::time_point t1 = Clock::now();
#ifdef SDV_TRACING
    if (it == 0) {
      trace_end_region(region_name);
      trace_disable();
    }
#endif
    if (last_status != 0) return {0.0, 0.0, 0.0, last_status};
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    sink += sink_fn();
  }
  return SummarizeSamples(samples, last_status);
}

template <typename ResetFn, typename KernelFn>
void RunOutVec(bool run, KernelId id, const char *region_name, int iters, int warmup,
               ResetFn reset_fn, KernelFn kernel_fn, const Vector &out,
               std::vector<TimingStats> &stats,
               std::vector<std::vector<double> > &snaps, volatile double &sink) {
  if (!run) return;
  stats[id] = RunTimed(region_name, iters, warmup, reset_fn, kernel_fn,
                       [&]() { return out.values[0]; }, sink);
  snaps[id] = Snapshot(out);
}

void PrintTable(const std::vector<BenchRow> &rows) {
  std::cout << '\n'
            << std::left << std::setw(26) << "Kernel"
            << std::right << std::setw(11) << "Ref med(ms)"
            << std::setw(11) << "Opt med(ms)"
            << std::setw(11) << "Ref GF/s"
            << std::setw(11) << "Opt GF/s"
            << std::setw(9) << "Speedup"
            << "  " << std::left << "Check\n";
  std::cout << std::string(90, '-') << '\n';

  for (size_t i = 0; i < rows.size(); ++i) {
    const BenchRow &r = rows[i];
    const double speedup = (r.opt.median_ms > 0.0) ? (r.ref.median_ms / r.opt.median_ms) : 0.0;
    std::cout << std::left << std::setw(26) << r.name
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(11) << r.ref.median_ms
              << std::setw(11) << r.opt.median_ms;

    if (r.flops > 0.0) {
      const double ref_gf = (r.ref.median_ms > 0.0) ? (r.flops / (r.ref.median_ms * 1.0e6)) : 0.0;
      const double opt_gf = (r.opt.median_ms > 0.0) ? (r.flops / (r.opt.median_ms * 1.0e6)) : 0.0;
      std::cout << std::setprecision(3) << std::setw(11) << ref_gf
                << std::setw(11) << opt_gf;
    } else {
      std::cout << std::setw(11) << "-" << std::setw(11) << "-";
    }

    std::cout << std::setprecision(2) << std::setw(8) << speedup << "x"
              << "  " << (r.pass ? "PASS" : "FAIL")
              << " (err=" << std::scientific << std::setprecision(2) << r.max_abs_error << ")\n";
  }
  std::cout << std::defaultfloat;
}

}  // namespace

int main(int argc, char **argv) {
#ifdef SDV_TRACING
  trace_init();
  trace_disable();
  int nx = 16, ny = 8, nz = 8, threads = 1, iters = 1, warmup = 0;
#else
  int nx = 32, ny = 32, nz = 32, threads = 1, iters = 20, warmup = 2;
#endif

  std::string kernel_spec = "all";
  std::vector<const char *> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    } else if (arg == "-k" || arg == "--kernel" || arg == "--kernels") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value after " << arg << '\n';
        PrintUsage(argv[0]);
        return 2;
      }
      kernel_spec = argv[++i];
    } else if (arg.compare(0, 10, "--kernels=") == 0) {
      kernel_spec = arg.substr(10);
    } else if (arg.compare(0, 9, "--kernel=") == 0) {
      kernel_spec = arg.substr(9);
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Unknown option: " << arg << '\n';
      PrintUsage(argv[0]);
      return 2;
    } else {
      pos.push_back(argv[i]);
    }
  }

  if (pos.size() != 0 && pos.size() != 4 && pos.size() != 5 &&
      pos.size() != 6 && pos.size() != 7) {
    PrintUsage(argv[0]);
    return 2;
  }
  if (pos.size() >= 4) {
    if (!ParseIntArg(pos[0], 2, nx) || !ParseIntArg(pos[1], 2, ny) ||
        !ParseIntArg(pos[2], 2, nz) || !ParseIntArg(pos[3], 1, threads)) {
      std::cerr << "Grid dimensions (>=2) and threads (>=1) must be positive integers\n";
      return 2;
    }
  }
  if (pos.size() >= 5 && !ParseIntArg(pos[4], 1, iters)) {
    std::cerr << "iters must be a positive integer\n";
    return 2;
  }
  if (pos.size() >= 6 && !ParseIntArg(pos[5], 0, warmup)) {
    std::cerr << "warmup must be a non-negative integer\n";
    return 2;
  }
  if (pos.size() == 7) kernel_spec = pos[6];

  std::vector<bool> enabled;
  if (!ParseKernelFilter(kernel_spec, enabled)) {
    std::cerr << "Invalid kernel specification: '" << kernel_spec << "'\n";
    PrintUsage(argv[0]);
    return 2;
  }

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

  // 1. Setup geometry, matrix, and 4-level MG hierarchy.
  Geometry *geometry = new Geometry;
  GenerateGeometry(1, 0, threads, 0, 0, 0, nx, ny, nz, 1, 1, 1, geometry);
  SparseMatrix A;
  InitializeSparseMatrix(A, geometry);
  Vector b, initial, exact;
  GenerateProblem_ref(A, &b, &initial, &exact);
  SetupHalo_ref(A);

  int mg_levels = 1;
  SparseMatrix *cur = &A;
  for (int level = 1; level < 4; ++level) {
    if (cur->geom->nx % 2 || cur->geom->ny % 2 || cur->geom->nz % 2) break;
    GenerateCoarseProblem(*cur);
    cur = cur->Ac;
    ++mg_levels;
  }

  const local_int_t n = A.localNumberOfRows;
  const local_int_t ncol = A.localNumberOfColumns;
  const local_int_t nc = A.mgData->rc->localLength;

  Vector x, y, out_ref, out_vec;
  InitializeVector(x, ncol);
  InitializeVector(y, ncol);
  InitializeVector(out_ref, ncol);
  InitializeVector(out_vec, ncol);
  for (local_int_t i = 0; i < ncol; ++i) {
    x.values[i] = std::sin(0.17 * (i + 1));
    y.values[i] = std::cos(0.31 * (i + 1));
  }
  const std::vector<double> axf_input = Snapshot(x);
  std::vector<double> xc_input(A.mgData->xc->localLength);
  for (size_t i = 0; i < xc_input.size(); ++i) xc_input[i] = 0.1 * (i + 1);

  CGData cgdata;
  InitializeSparseCGData(A, cgdata);

  const size_t vlmax = __riscv_vsetvl_e64m1(static_cast<size_t>(-1));

  std::cout << "HPCG Kernel Benchmark"
            << " | grid=" << nx << "x" << ny << "x" << nz
            << " (nrow=" << n << ", nnz=" << A.localNumberOfNonzeros << ", mg_levels=" << mg_levels << ")"
            << " | format=" << VecOptFormatName()
            << " | threads=" << threads
            << " | iters=" << iters << " warmup=" << warmup
            << " | ref_mode=" << (BENCH_REF_AUTOVEC ? "autovec" : "scalar")
            << " | kernels=" << kernel_spec
            << " | VLMAX(e64m1)=" << vlmax << " (" << (vlmax * 64) << "-bit)\n";

  volatile double sink = 0.0;
  auto noop = []() {};
  double dot_ref_xy = 0.0, dot_ref_xx = 0.0, time_ref = 0.0;
  double dot_opt_xy = 0.0, dot_opt_xx = 0.0, time_opt = 0.0;
  std::vector<TimingStats> ref_stats(K_COUNT);
  std::vector<TimingStats> opt_stats(K_COUNT);
  std::vector<std::vector<double> > ref_snaps(K_COUNT);
  std::vector<std::vector<double> > opt_snaps(K_COUNT);

  // 2. Benchmark selected reference kernels before OptimizeProblem runs.
  if (enabled[K_DOT_XY]) {
    ref_stats[K_DOT_XY] = RunTimed(
        "Ref DotProduct (x!=y)", iters, warmup, noop,
        [&]() { return ComputeDotProduct_ref(n, x, y, dot_ref_xy, time_ref); },
        [&]() { return dot_ref_xy; }, sink);
    ref_snaps[K_DOT_XY] = {dot_ref_xy};
  }
  if (enabled[K_DOT_XX]) {
    ref_stats[K_DOT_XX] = RunTimed(
        "Ref DotProduct (x==y)", iters, warmup, noop,
        [&]() { return ComputeDotProduct_ref(n, x, x, dot_ref_xx, time_ref); },
        [&]() { return dot_ref_xx; }, sink);
    ref_snaps[K_DOT_XX] = {dot_ref_xx};
  }
  RunOutVec(enabled[K_WAX_GEN], K_WAX_GEN, "Ref WAXPBY", iters, warmup, noop,
            [&]() { return ComputeWAXPBY_ref(n, 0.3, x, -0.8, y, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_WAX_11], K_WAX_11, "Ref WAXPBY (1,1)", iters, warmup, noop,
            [&]() { return ComputeWAXPBY_ref(n, 1.0, x, 1.0, y, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_WAX_COPY], K_WAX_COPY, "Ref WAXPBY (1,0) copy", iters, warmup, noop,
            [&]() { return ComputeWAXPBY_ref(n, 1.0, x, 0.0, y, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_WAX_WY], K_WAX_WY, "Ref WAXPBY (w==y)", iters, warmup,
            [&]() { CopyVector(y, out_ref); },
            [&]() { return ComputeWAXPBY_ref(n, 1.0, x, 0.5, out_ref, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_WAX_WX], K_WAX_WX, "Ref WAXPBY (w==x)", iters, warmup,
            [&]() { CopyVector(x, out_ref); },
            [&]() { return ComputeWAXPBY_ref(n, 1.0, out_ref, 0.5, y, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_SPMV], K_SPMV, "Ref SPMV", iters, warmup, noop,
            [&]() { return ComputeSPMV_ref(A, x, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  RunOutVec(enabled[K_SYMGS], K_SYMGS, "Ref SYMGS", iters, warmup,
            [&]() { CopyVector(x, out_ref); },
            [&]() { return ComputeSYMGS_ref(A, b, out_ref); },
            out_ref, ref_stats, ref_snaps, sink);
  if (enabled[K_RESTR]) {
    std::copy(axf_input.begin(), axf_input.end(), A.mgData->Axf->values);
    ZeroVector(*A.mgData->rc);
    RunOutVec(true, K_RESTR, "Ref Restriction", iters, warmup, noop,
              [&]() { return ComputeRestriction_ref(A, b); },
              *A.mgData->rc, ref_stats, ref_snaps, sink);
  }
  if (enabled[K_PROL]) {
    std::copy(xc_input.begin(), xc_input.end(), A.mgData->xc->values);
    RunOutVec(true, K_PROL, "Ref Prolongation", iters, warmup,
              [&]() { CopyVector(x, out_ref); },
              [&]() { return ComputeProlongation_ref(A, out_ref); },
              out_ref, ref_stats, ref_snaps, sink);
  }
  if (enabled[K_MG]) {
    ZeroVector(*A.mgData->rc);
    ZeroVector(*A.mgData->xc);
    ZeroVector(*A.mgData->Axf);
    ZeroVector(out_ref);
    RunOutVec(true, K_MG, "Ref MG", iters, warmup, noop,
              [&]() { return ComputeMG_ref(A, b, out_ref); },
              out_ref, ref_stats, ref_snaps, sink);
  }

  // 3. Run OptimizeProblem once, then benchmark selected RVV kernels.
  const Clock::time_point opt_t0 = Clock::now();
  OptimizeProblem(A, cgdata, b, initial, exact);
  const Clock::time_point opt_t1 = Clock::now();
  const double opt_setup_ms = std::chrono::duration<double, std::milli>(opt_t1 - opt_t0).count();
  std::cout << "OptimizeProblem setup: " << std::fixed << std::setprecision(4)
            << opt_setup_ms << " ms | mem: " << std::setprecision(0)
            << OptimizeProblemMemoryUse(A) << " B" << std::defaultfloat << "\n";

  bool optimized = true;
  if (enabled[K_DOT_XY]) {
    opt_stats[K_DOT_XY] = RunTimed(
        "Opt DotProduct (x!=y)", iters, warmup, noop,
        [&]() { return ComputeDotProduct(n, x, y, dot_opt_xy, time_opt, optimized); },
        [&]() { return dot_opt_xy; }, sink);
    opt_snaps[K_DOT_XY] = {dot_opt_xy};
  }
  if (enabled[K_DOT_XX]) {
    opt_stats[K_DOT_XX] = RunTimed(
        "Opt DotProduct (x==y)", iters, warmup, noop,
        [&]() { return ComputeDotProduct(n, x, x, dot_opt_xx, time_opt, optimized); },
        [&]() { return dot_opt_xx; }, sink);
    opt_snaps[K_DOT_XX] = {dot_opt_xx};
  }
  RunOutVec(enabled[K_WAX_GEN], K_WAX_GEN, "Opt WAXPBY", iters, warmup, noop,
            [&]() { return ComputeWAXPBY(n, 0.3, x, -0.8, y, out_vec, optimized); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_WAX_11], K_WAX_11, "Opt WAXPBY (1,1)", iters, warmup, noop,
            [&]() { return ComputeWAXPBY(n, 1.0, x, 1.0, y, out_vec, optimized); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_WAX_COPY], K_WAX_COPY, "Opt WAXPBY (1,0) copy", iters, warmup, noop,
            [&]() { return ComputeWAXPBY(n, 1.0, x, 0.0, y, out_vec, optimized); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_WAX_WY], K_WAX_WY, "Opt WAXPBY (w==y)", iters, warmup,
            [&]() { CopyVector(y, out_vec); },
            [&]() { return ComputeWAXPBY(n, 1.0, x, 0.5, out_vec, out_vec, optimized); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_WAX_WX], K_WAX_WX, "Opt WAXPBY (w==x)", iters, warmup,
            [&]() { CopyVector(x, out_vec); },
            [&]() { return ComputeWAXPBY(n, 1.0, out_vec, 0.5, y, out_vec, optimized); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_SPMV], K_SPMV, "Opt SPMV", iters, warmup, noop,
            [&]() { return ComputeSPMV(A, x, out_vec); },
            out_vec, opt_stats, opt_snaps, sink);
  RunOutVec(enabled[K_SYMGS], K_SYMGS, "Opt SYMGS", iters, warmup,
            [&]() { CopyVector(x, out_vec); },
            [&]() { return ComputeSYMGS(A, b, out_vec); },
            out_vec, opt_stats, opt_snaps, sink);
  if (enabled[K_RESTR]) {
    std::copy(axf_input.begin(), axf_input.end(), A.mgData->Axf->values);
    ZeroVector(*A.mgData->rc);
    RunOutVec(true, K_RESTR, "Opt Restriction", iters, warmup, noop,
              [&]() { return ComputeRestriction(A, b); },
              *A.mgData->rc, opt_stats, opt_snaps, sink);
  }
  if (enabled[K_PROL]) {
    std::copy(xc_input.begin(), xc_input.end(), A.mgData->xc->values);
    RunOutVec(true, K_PROL, "Opt Prolongation", iters, warmup,
              [&]() { CopyVector(x, out_vec); },
              [&]() { return ComputeProlongation(A, out_vec); },
              out_vec, opt_stats, opt_snaps, sink);
  }
  if (enabled[K_MG]) {
    ZeroVector(*A.mgData->rc);
    ZeroVector(*A.mgData->xc);
    ZeroVector(*A.mgData->Axf);
    ZeroVector(out_vec);
    RunOutVec(true, K_MG, "Opt MG", iters, warmup, noop,
              [&]() { return ComputeMG(A, b, out_vec); },
              out_vec, opt_stats, opt_snaps, sink);
  }

  (void)sink;

  // 4. Verify numerical equivalence and print summary table.
  const double nnz_f = static_cast<double>(A.localNumberOfNonzeros);
  const double n_f = static_cast<double>(n);
  const double nc_f = static_cast<double>(nc);
  const double mg_flops = ComputeMgFlops(A);

  struct KernelRowMeta {
    KernelId id;
    const char *name;
    double flops;
  };
  const KernelRowMeta meta[K_COUNT] = {
      {K_DOT_XY, "DotProduct (x!=y)", 2.0 * n_f},
      {K_DOT_XX, "DotProduct (x==y)", 2.0 * n_f},
      {K_WAX_GEN, "WAXPBY (a=0.3,b=-0.8)", 2.0 * n_f},
      {K_WAX_11, "WAXPBY (a=1,b=1)", 2.0 * n_f},
      {K_WAX_COPY, "WAXPBY (1,0) copy", 0.0},
      {K_WAX_WY, "WAXPBY (w==y)", 2.0 * n_f},
      {K_WAX_WX, "WAXPBY (w==x)", 2.0 * n_f},
      {K_SPMV, "SPMV", 2.0 * nnz_f},
      {K_SYMGS, "SYMGS", 4.0 * nnz_f},
      {K_RESTR, "Restriction", nc_f},
      {K_PROL, "Prolongation", nc_f},
      {K_MG, "MG", mg_flops},
  };

  std::vector<BenchRow> rows;
  for (int i = 0; i < K_COUNT; ++i) {
    const KernelId id = meta[i].id;
    if (!enabled[id]) continue;
    double err = 0.0;
    const bool ok = CompareResults(ref_snaps[id], opt_snaps[id],
                                   ref_stats[id].status, opt_stats[id].status, err);
    rows.push_back({meta[i].name, ref_stats[id], opt_stats[id], meta[i].flops, ok, err});
  }

  PrintTable(rows);

  int failures = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!rows[i].pass) ++failures;
  }
  std::cout << '\n' << rows.size() << " comparisons, " << failures << " failures\n";

  DeleteCGData(cgdata);
  DeleteVector(x);
  DeleteVector(y);
  DeleteVector(out_ref);
  DeleteVector(out_vec);
  DeleteVector(b);
  DeleteVector(initial);
  DeleteVector(exact);
  DeleteMatrix(A);
  return failures ? 1 : 0;
}
