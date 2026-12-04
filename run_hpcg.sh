#!/bin/bash
# --- Execution / Emulation & Build Options (override via env vars) ---
# Examples:
#   ./run_hpcg.sh                                          # RAVE, NO_OMP (CLANG_NO_OMP), bin/hpcg.dat (32^3)
#   OPENMP=1 ./run_hpcg.sh                                 # RAVE, OMP (CLANG_OMP)
#   MODE=banana OPENMP=1 DEBUG=0 MATRIX_FORMAT=SELLC THREADS="1 8" HPCG_DAT=hpcg64.dat ./run_hpcg.sh
MODE="${MODE:-rave}"                  # "qemu", "rave", "banana"
OPENMP="${OPENMP:-0}"                 # "0" (NO_OMP) or "1" (OpenMP)
DEBUG="${DEBUG:-1}"                   # "1" (-DHPCG_DEBUG) or "0" (release/timing build)
MATRIX_FORMAT="${MATRIX_FORMAT:-SELLC}" # "SELLC" or "CSR"
HPCG_DAT="${HPCG_DAT:-hpcg.dat}"      # filename inside bin/, e.g. hpcg.dat, hpcg32.dat, hpcg64.dat

# Define the absolute path to the main HPCG directory
HPCG_ROOT="$(cd "$(dirname "$0")" && pwd)"

# --- QEMU Emulation Settings ---
QEMU_BIN="${QEMU_BIN:-${HPCG_ROOT}/../../vec_sdv1/build/qemu-riscv64}"
if [ ! -f "$QEMU_BIN" ] && [ -f "/workspace/vec_sdv1/build/qemu-riscv64" ]; then
    QEMU_BIN="/workspace/vec_sdv1/build/qemu-riscv64"
fi
QEMU_LD_PREFIX="${QEMU_LD_PREFIX:-/usr/riscv64-linux-gnu}"
QEMU_CPU="${QEMU_CPU:-max,vlen=1024}"

if [ "$OPENMP" != "0" ] && [ "$OPENMP" != "1" ]; then
    echo "ERROR: Unknown OPENMP='$OPENMP'. Expected '0' or '1'."
    exit 1
fi

if [ "$DEBUG" != "0" ] && [ "$DEBUG" != "1" ]; then
    echo "ERROR: Unknown DEBUG='$DEBUG'. Expected '0' or '1'."
    exit 1
fi

if [ "$MATRIX_FORMAT" != "SELLC" ] && [ "$MATRIX_FORMAT" != "CSR" ]; then
    echo "ERROR: Unknown MATRIX_FORMAT='$MATRIX_FORMAT'. Expected 'SELLC' or 'CSR'."
    exit 1
fi

# --- Environment & Configuration Setup ---
if [ "$MODE" = "qemu" ]; then
    if [ -z "${BUILD_CONFIG:-}" ]; then
        if [ "$OPENMP" = "1" ]; then BUILD_CONFIG="QEMU_GCC_OMP"; else BUILD_CONFIG="QEMU_GCC_NO_OMP"; fi
    fi
elif [ "$MODE" = "rave" ]; then
    module purge || true
    module load llvm/cross/EPI-development
    module load rave/development/EPI
    module load sdv_trace/development
    if [ -z "${BUILD_CONFIG:-}" ]; then
        if [ "$OPENMP" = "1" ]; then BUILD_CONFIG="CLANG_OMP"; else BUILD_CONFIG="CLANG_NO_OMP"; fi
    fi
elif [ "$MODE" = "banana" ]; then
    module purge || true
    module load llvm/EPI-development
    if [ -z "${BUILD_CONFIG:-}" ]; then
        if [ "$OPENMP" = "1" ]; then BUILD_CONFIG="CLANG_OMP"; else BUILD_CONFIG="CLANG_NO_OMP"; fi
    fi
else
    echo "ERROR: Unknown MODE='$MODE'. Expected 'rave', 'qemu', or 'banana'."
    exit 1
fi

# Override thread list via env THREADS="1 8" or THREADS=8
if [ -n "${THREADS:-}" ]; then
    read -r -a THREADS_TO_TEST <<< "$THREADS"
else
    # THREADS_TO_TEST=(1 2 4 8)
    THREADS_TO_TEST=(1)
fi
MAX_THREADS=8 # Used for GOMP_CPU_AFFINITY

echo "========================================="
echo "  Starting HPCG Build and Test Script"
echo "  Mode: $MODE | OPENMP: $OPENMP | DEBUG: $DEBUG | FORMAT: $MATRIX_FORMAT | BUILD_CONFIG: $BUILD_CONFIG | Input: $HPCG_DAT"
echo "  Root Directory: $HPCG_ROOT"
echo "========================================="

# 1. Reset and Build
# We execute these commands from the project root directory
cd "$HPCG_ROOT" || { echo "Error: Could not enter HPCG_ROOT."; exit 1; }

if [ ! -f "bin/$HPCG_DAT" ]; then
    echo "ERROR: Input file 'bin/$HPCG_DAT' not found."
    exit 1
fi

echo "--- 1. Cleaning and Configuring ---"
rm -rf build
mkdir -p build
cd build || { echo "Error: Could not enter 'build' directory."; exit 1; }

echo "Running configure with $BUILD_CONFIG..."
../configure "$BUILD_CONFIG" || exit 1

cp -f "../bin/$HPCG_DAT" bin/hpcg.dat || exit 1
echo "Using bin/hpcg.dat: $(tr '\n' ' ' < bin/hpcg.dat)"

echo "--- 2. Building Project (make -j) ---"
# Using the number of available cores for parallel compilation
# You can set a fixed number like 'make -j8' if preferred
# In rave mode, build with SDV tracing regions enabled (needs sdv_trace module)
MAKE_ARGS="DEBUG=$DEBUG MATRIX_FORMAT=$MATRIX_FORMAT"
if [ "$MODE" = "rave" ]; then
    MAKE_ARGS="$MAKE_ARGS RAVE_EMULATION=1"
fi
make -j $MAKE_ARGS || exit 1

# Check if the executable was successfully created
if [ ! -f bin/xhpcg ]; then
    echo "ERROR: HPCG executable 'bin/xhpcg' was not found after building."
    exit 1
fi

echo "Build successful."

# 3. Running Benchmarks
cd bin || { echo "Error: Could not enter 'bin' directory."; exit 1; }

echo "--- 3. Running Benchmarks (OPENMP=$OPENMP, THREADS_TO_TEST=${THREADS_TO_TEST[*]}) ---"

if [ "$OPENMP" = "1" ]; then
    # Set the CPU affinity to cover the maximum threads we will use (0-7 for 8 threads)
    export GOMP_CPU_AFFINITY="0-$(($MAX_THREADS - 1))"
    echo "GOMP_CPU_AFFINITY set to: $GOMP_CPU_AFFINITY"
fi

# Loop through the desired thread counts
for threads in "${THREADS_TO_TEST[@]}"; do
    if [ "$OPENMP" = "0" ] && [ "$threads" != "1" ]; then
        echo "Skipping multi-thread case (threads=$threads) for OPENMP=0"
        continue
    fi

    echo "----------------------------------------"
    echo "  Running xhpcg | BUILD_CONFIG=$BUILD_CONFIG | FORMAT=$MATRIX_FORMAT | threads=$threads"

    LOG_FILE="hpcg_run_${MATRIX_FORMAT}_omp${OPENMP}_${threads}_threads.log"

    # Run the benchmark
    if [ "$MODE" = "qemu" ]; then
        { time OMP_NUM_THREADS="$threads" "$QEMU_BIN" -L "$QEMU_LD_PREFIX" -cpu "$QEMU_CPU" ./xhpcg ; } 2>&1 | tee "$LOG_FILE"
    elif [ "$MODE" = "rave" ]; then
        { time OMP_NUM_THREADS="$threads" RAVE_MAX_THREADS="$threads" trace_rave_1_0 ./xhpcg ; } 2>&1 | tee "$LOG_FILE"
    else
        { time OMP_NUM_THREADS="$threads" ./xhpcg ; } 2>&1 | tee "$LOG_FILE"
    fi

    echo "  Completed run with $threads thread(s)."
done

grep "^GFLOP/s Summary" HPCG-Benchmark*.txt hpcg*.txt 2>/dev/null || true

echo "========================================="
echo "  Script finished. Results are in build/bin."
echo "========================================="
