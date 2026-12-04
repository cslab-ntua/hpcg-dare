#!/bin/bash

# Configuration options (override via env vars, e.g. MODE=banana MATRIX_FORMAT=SELLC REF_AUTOVEC=both ./run_bench.sh)
MODE="${MODE:-rave}"          # "qemu", "rave", "banana"
# MODE="banana"
REF_AUTOVEC="${REF_AUTOVEC:-0}" # "0" (scalar _ref), "1" (auto-vec _ref), or "both"
# REF_AUTOVEC="1"
KERNELS="${KERNELS:-all}" # "all", "spmv", "symgs", "dot", "waxpby", "restriction", "prolongation", "mg", or comma list
# KERNELS="spmv,symgs,mg"
DEBUG="${DEBUG:-1}"             # "1" (-DHPCG_DEBUG) or "0" (release/timing build)
MATRIX_FORMAT="${MATRIX_FORMAT:-SELLC}" # "SELLC" or "CSR"
if [ "$MODE" = "rave" ]; then
    OPENMP="${OPENMP:-0}"               # default NO_OMP on RAVE to avoid 1-thread libomp overhead
else
    OPENMP="${OPENMP:-1}"
fi
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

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

TESTING_ROOT="$(cd "$(dirname "$0")" && pwd)"

QEMU_BIN="${QEMU_BIN:-${TESTING_ROOT}/../../../vec_sdv1/build/qemu-riscv64}"
if [ ! -f "$QEMU_BIN" ] && [ -f "/workspace/vec_sdv1/build/qemu-riscv64" ]; then
    QEMU_BIN="/workspace/vec_sdv1/build/qemu-riscv64"
fi
QEMU_LD_PREFIX="${QEMU_LD_PREFIX:-/usr/riscv64-linux-gnu}"
QEMU_CPU="${QEMU_CPU:-max,vlen=1024}"

echo "========================================="
echo "  Starting Benchmark Build and Run Script"
echo "  Mode: $MODE | FORMAT: $MATRIX_FORMAT | REF_AUTOVEC: $REF_AUTOVEC | KERNELS: $KERNELS | OPENMP: $OPENMP | DEBUG: $DEBUG"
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

if [ "$REF_AUTOVEC" = "both" ]; then
    REF_MODES=(0 1)
elif [ "$REF_AUTOVEC" = "0" ] || [ "$REF_AUTOVEC" = "1" ]; then
    REF_MODES=("$REF_AUTOVEC")
else
    echo "ERROR: Unknown REF_AUTOVEC='$REF_AUTOVEC'. Expected '0', '1', or 'both'."
    exit 1
fi

# 2. Define benchmark configurations: "nx ny nz threads iters warmup"
if [ "$MODE" = "rave" ]; then
    BENCH_CASES=(
        # "16 8 8 1 1 0"
        "32 32 32 1 1 0"
    )
elif [ "$MODE" = "qemu" ]; then
    BENCH_CASES=(
        "16 8 8 1 3 1"
        "16 8 8 4 3 1"
        # "32 32 32 1 3 1"
    )
else
    # Banana Pi real hardware: cache-resident (32^3) and memory-bound (64^3), 1 and 8 threads
    BENCH_CASES=(
        "32 32 32 1 20 2"
        "32 32 32 8 20 2"
        "64 64 64 1 10 2"
        "64 64 64 8 10 2"
    )
fi

# 3. Clean once, then build & run each requested REF_AUTOVEC mode
echo "--- 1. Cleaning ---"
make clean OPENMP="$OPENMP" MATRIX_FORMAT="$MATRIX_FORMAT" REF_AUTOVEC=0 || exit 1

for ref_mode in "${REF_MODES[@]}"; do
    echo "--- 2. Building (FORMAT=$MATRIX_FORMAT, REF_AUTOVEC=$ref_mode) ---"
    if [ "$MODE" = "qemu" ]; then
        make -j bench \
            OCT_QEMU_EMULATION=1 \
            CXX=riscv64-linux-gnu-g++ \
            RAVE_EMULATION=0 \
            SDV_TRACING=0 \
            DEBUG="$DEBUG" \
            MATRIX_FORMAT="$MATRIX_FORMAT" \
            OPENMP="$OPENMP" \
            REF_AUTOVEC="$ref_mode" || exit 1
    elif [ "$MODE" = "rave" ]; then
        make -j bench \
            OCT_QEMU_EMULATION=0 \
            CXX=clang++ \
            SCALAR_FLAGS='-fno-vectorize -fno-slp-vectorize' \
            RAVE_EMULATION=1 \
            SDV_TRACING=1 \
            DEBUG="$DEBUG" \
            MATRIX_FORMAT="$MATRIX_FORMAT" \
            OPENMP="$OPENMP" \
            REF_AUTOVEC="$ref_mode" || exit 1
    else
        make -j bench \
            OCT_QEMU_EMULATION=0 \
            CXX=clang++ \
            SCALAR_FLAGS='-fno-vectorize -fno-slp-vectorize' \
            RAVE_EMULATION=0 \
            SDV_TRACING=0 \
            DEBUG="$DEBUG" \
            MATRIX_FORMAT="$MATRIX_FORMAT" \
            OPENMP="$OPENMP" \
            REF_AUTOVEC="$ref_mode" || exit 1
    fi

    if [ "$ref_mode" = "1" ]; then
        TARGET="build_bench_autovec_omp${OPENMP}_${FORMAT_TAG}/bench_kernels"
    else
        TARGET="build_bench_scalar_omp${OPENMP}_${FORMAT_TAG}/bench_kernels"
    fi

    if [ ! -f "$TARGET" ]; then
        echo "ERROR: Executable '$TARGET' not found."
        exit 1
    fi

    echo "--- 3. Running $TARGET ---"
    for spec in "${BENCH_CASES[@]}"; do
        read -r nx ny nz threads iters warmup <<< "$spec"
        threads=${threads:-$OMP_NUM_THREADS}

        if [ "$OPENMP" = "0" ] && [ "$threads" != "1" ]; then
            echo "Skipping multi-thread case ($nx x $ny x $nz, threads=$threads) for OPENMP=0"
            continue
        fi

        echo "----------------------------------------"
        echo "  Grid: ${nx}x${ny}x${nz} | threads=$threads | iters=$iters | warmup=$warmup | FORMAT=$MATRIX_FORMAT | REF_AUTOVEC=$ref_mode | KERNELS=$KERNELS"
        echo "----------------------------------------"

        if [ "$MODE" = "qemu" ]; then
            OMP_NUM_THREADS="$threads" "$QEMU_BIN" -L "$QEMU_LD_PREFIX" -cpu "$QEMU_CPU" "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$iters" "$warmup" --kernels "$KERNELS"
        elif [ "$MODE" = "rave" ]; then
            OMP_NUM_THREADS="$threads" RAVE_MAX_THREADS="$threads" rave "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$iters" "$warmup" --kernels "$KERNELS"
            # OMP_NUM_THREADS="$threads" RAVE_MAX_THREADS="$threads" trace_rave_1_0 "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$iters" "$warmup" --kernels "$KERNELS"
            mkdir -p results
            if [ -f "bench_kernels_rave.csv" ]; then
                cp -f "bench_kernels_rave.csv" "results/bench_kernels_rave_${nx}x${ny}x${nz}_${FORMAT_TAG}_omp${OPENMP}_t${threads}_ref${ref_mode}.csv"
            fi
        else
            OMP_NUM_THREADS="$threads" "./$TARGET" "$nx" "$ny" "$nz" "$threads" "$iters" "$warmup" --kernels "$KERNELS"
        fi
    done
done

echo "========================================="
echo "  Benchmark script finished."
echo "========================================="
