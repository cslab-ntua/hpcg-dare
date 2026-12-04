#!/bin/bash

# Configuration options (override via env vars, e.g. MODE=banana OPENMP=1 MATRIX_FORMAT=SELLC ./run_testing.sh)
# MODE="${MODE:-qemu}" # "qemu", "rave", "banana"
MODE="${MODE:-rave}"
OPENMP="${OPENMP:-1}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
DEBUG="${DEBUG:-1}"
MATRIX_FORMAT="${MATRIX_FORMAT:-SELLC}" # "SELLC" or "CSR"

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
FORMAT_TAG="$(echo "$MATRIX_FORMAT" | tr '[:upper:]' '[:lower:]')"

# Define root
TESTING_ROOT="$(cd "$(dirname "$0")" && pwd)"

QEMU_BIN="${QEMU_BIN:-${TESTING_ROOT}/../../../vec_sdv1/build/qemu-riscv64}"
if [ ! -f "$QEMU_BIN" ] && [ -f "/workspace/vec_sdv1/build/qemu-riscv64" ]; then
    QEMU_BIN="/workspace/vec_sdv1/build/qemu-riscv64"
fi
QEMU_LD_PREFIX="${QEMU_LD_PREFIX:-/usr/riscv64-linux-gnu}"
QEMU_CPU="${QEMU_CPU:-max,vlen=1024}"

echo "========================================="
echo "  Starting Testing Build and Run Script"
echo "  Mode: $MODE | OPENMP: $OPENMP | DEBUG: $DEBUG | FORMAT: $MATRIX_FORMAT"
echo "========================================="

# 1. Load modules if needed
if [ "$MODE" = "rave" ]; then
    module purge || true
    echo "Loading modules for RAVE Emulation..."
    module load llvm/cross/EPI-development
    module load rave/development/EPI
    module load sdv_trace/development
elif [ "$MODE" = "banana" ]; then
    module purge || true
    echo "Loading standard RISC-V toolchain (Banana)..."
    module load llvm/EPI-development
    export GOMP_CPU_AFFINITY="${GOMP_CPU_AFFINITY:-0-7}"
elif [ "$MODE" != "qemu" ]; then
    echo "ERROR: Unknown MODE='$MODE'. Expected 'rave', 'qemu', or 'banana'."
    exit 1
fi

cd "$TESTING_ROOT" || { echo "Error: Could not enter TESTING_ROOT."; exit 1; }

# 2. Build
echo "--- 1. Building ---"
make clean OPENMP="$OPENMP" MATRIX_FORMAT="$MATRIX_FORMAT" || exit 1

if [ "$MODE" = "qemu" ]; then
    make -j all \
        OCT_QEMU_EMULATION=1 \
        CXX=riscv64-linux-gnu-g++ \
        RAVE_EMULATION=0 \
        SDV_TRACING=0 \
        DEBUG="$DEBUG" \
        MATRIX_FORMAT="$MATRIX_FORMAT" \
        OPENMP="$OPENMP" || exit 1
elif [ "$MODE" = "rave" ]; then
    make -j all \
        OCT_QEMU_EMULATION=0 \
        CXX=clang++ \
        SCALAR_FLAGS='-fno-vectorize -fno-slp-vectorize' \
        RAVE_EMULATION=1 \
        SDV_TRACING=1 \
        DEBUG="$DEBUG" \
        MATRIX_FORMAT="$MATRIX_FORMAT" \
        OPENMP="$OPENMP" || exit 1
else
    make -j all \
        OCT_QEMU_EMULATION=0 \
        CXX=clang++ \
        SCALAR_FLAGS='-fno-vectorize -fno-slp-vectorize' \
        RAVE_EMULATION=0 \
        SDV_TRACING=0 \
        DEBUG="$DEBUG" \
        MATRIX_FORMAT="$MATRIX_FORMAT" \
        OPENMP="$OPENMP" || exit 1
fi

# 3. Run
echo "--- 2. Running ---"
# Set target executable path
TARGET="build_make_omp${OPENMP}_${FORMAT_TAG}/verify_kernels"

if [ ! -f "$TARGET" ]; then
    echo "ERROR: Executable '$TARGET' not found."
    exit 1
fi

# Define test sizes: "nx ny nz [threads]". Threads default to OMP_NUM_THREADS.
# The non-multiple-of-256 sizes (6 6 6, 10 10 10) exercise tail handling in the
# dot product; the multi-thread runs exercise per-thread partial strips.
SIZES=(
    "16 8 8 1"
    # "10 10 10 1"
    # "6 6 6 1"
    # "10 10 10 3"
    # "8 8 8 4"
    # "8 8 8"
    # "16 16 16"
    # "32 32 32"
    # "16 8 24"
    # "64 64 64"
)

for size in "${SIZES[@]}"; do
    read -r nx ny nz threads <<< "$size"
    threads=${threads:-$OMP_NUM_THREADS}

    if [ "$OPENMP" = "0" ] && [ "$threads" != "1" ]; then
        echo "Skipping multi-thread case ($nx x $ny x $nz, threads=$threads) for OPENMP=0"
        continue
    fi

    out_dir="results_test_${nx}_${ny}_${nz}_t${threads}"
    echo "----------------------------------------"
    echo "  Running size: $nx x $ny x $nz, threads: $threads"
    echo "----------------------------------------"

    if [ "$MODE" = "qemu" ]; then
        echo "Running under QEMU emulation..."
        OMP_NUM_THREADS="$threads" "$QEMU_BIN" -L "$QEMU_LD_PREFIX" -cpu "$QEMU_CPU" "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$out_dir"
    elif [ "$MODE" = "rave" ]; then
        echo "Running with rave..."
        # OMP_NUM_THREADS="$threads" RAVE_MAX_THREADS="$threads" rave "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$out_dir"
        OMP_NUM_THREADS="$threads" RAVE_MAX_THREADS="$threads" trace_rave_1_0 "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$out_dir"
        mkdir -p results
        if [ -f "verify_kernels_rave.csv" ]; then
            cp -f "verify_kernels_rave.csv" "results/verify_kernels_rave_${nx}x${ny}x${nz}_${FORMAT_TAG}_omp${OPENMP}_t${threads}.csv"
        fi
    else
        echo "Running natively..."
        OMP_NUM_THREADS="$threads" "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$out_dir"
    fi
done

echo "========================================="
echo "  Script finished."
echo "========================================="
