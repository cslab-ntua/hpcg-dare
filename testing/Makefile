# Run from testing/: make -j; make run
# Real RVV kernels: build/run on a compatible RISC-V machine.
OCT_QEMU_EMULATION ?= 1

ifeq ($(OCT_QEMU_EMULATION), 1)
    CXX ?= riscv64-linux-gnu-g++
    RVV_FLAGS ?= -march=rv64gcv -mabi=lp64d
    SCALAR_FLAGS ?= -fno-tree-vectorize -fno-tree-slp-vectorize
    COMMON_FLAGS = $(RVV_FLAGS) -std=c++11 $(OMP_FLAGS) -ffast-math -fno-lto -flax-vector-conversions -fno-tree-slp-vectorize
    LDFLAGS += -L/usr/riscv64-linux-gnu/lib
else
    CXX ?= clang++
    RVV_FLAGS ?= -mcpu=avispado -mepi
    SCALAR_FLAGS ?= -fno-vectorize -fno-slp-vectorize
    EPI_WORKAROUNDS = -fno-lto -fmacro-backtrace-limit=0 -flax-vector-conversions \
                      -Wno-vla-cxx-extension -Xclang -target-feature -Xclang +does-not-implement-vszext \
                      -Xclang -target-feature -Xclang +does-not-implement-tu
    COMMON_FLAGS = $(RVV_FLAGS) -std=c++11 $(OMP_FLAGS) -ffast-math -fno-slp-vectorize $(EPI_WORKAROUNDS)
endif

CXXFLAGS ?= -O3
OPENMP ?= 1
ifeq ($(OPENMP),1)
OMP_FLAGS := -fopenmp
THREADS ?= 4
else ifeq ($(OPENMP),0)
OMP_DEFS := -DHPCG_NO_OPENMP
THREADS ?= 1
else
$(error OPENMP must be 0 or 1)
endif
MATRIX_FORMAT ?= SELLC
ifeq ($(MATRIX_FORMAT),SELLC)
FORMAT_DEFS := -DHPCG_FORMAT_SELLC
FORMAT_TAG := sellc
else ifeq ($(MATRIX_FORMAT),CSR)
FORMAT_DEFS := -DHPCG_FORMAT_CSR
FORMAT_TAG := csr
else ifneq ($(MAKECMDGOALS),clean)
$(error MATRIX_FORMAT must be SELLC or CSR)
endif
BUILD_DIR := build_make_omp$(OPENMP)_$(FORMAT_TAG)
TARGET := $(BUILD_DIR)/verify_kernels
REF_AUTOVEC ?= 0
ifeq ($(REF_AUTOVEC),1)
BENCH_BUILD_DIR := build_bench_autovec_omp$(OPENMP)_$(FORMAT_TAG)
BENCH_REF_FLAGS :=
else ifeq ($(REF_AUTOVEC),0)
BENCH_BUILD_DIR := build_bench_scalar_omp$(OPENMP)_$(FORMAT_TAG)
BENCH_REF_FLAGS := $(SCALAR_FLAGS)
else ifneq ($(MAKECMDGOALS),clean)
$(error REF_AUTOVEC must be 0 or 1)
endif
BENCH_TARGET := $(BENCH_BUILD_DIR)/bench_kernels
ifeq ($(RAVE_EMULATION)-$(SDV_TRACING),1-1)
BENCH_ITERS ?= 1
BENCH_WARMUP ?= 0
else
BENCH_ITERS ?= 20
BENCH_WARMUP ?= 2
endif
BENCH_KERNELS ?= all
OUTPUT_DIR ?= results
NX ?= 8
NY ?= 8
NZ ?= 8

SOURCES := ComputeDotProduct ComputeDotProduct_ref ComputeWAXPBY ComputeWAXPBY_ref \
 ComputeSPMV ComputeSPMV_ref ComputeSYMGS ComputeSYMGS_ref \
 ComputeRestriction ComputeRestriction_ref ComputeProlongation \
 ComputeProlongation_ref ComputeMG ComputeMG_ref CG CG_ref \
 GenerateGeometry GenerateProblem GenerateProblem_ref SetupHalo SetupHalo_ref \
 GenerateCoarseProblem ComputeOptimalShapeXYZ MixedBaseCounter OptimizeProblem VecOpt mytimer
OBJECTS := $(BUILD_DIR)/main.o $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(SOURCES)))
BENCH_SOURCES := $(SOURCES)
BENCH_OBJECTS := $(BENCH_BUILD_DIR)/bench.o $(addprefix $(BENCH_BUILD_DIR)/,$(addsuffix .o,$(BENCH_SOURCES)))
REFERENCE_NAMES := ComputeDotProduct_ref ComputeWAXPBY_ref ComputeSPMV_ref \
 ComputeSYMGS_ref ComputeRestriction_ref ComputeProlongation_ref ComputeMG_ref CG_ref
REFERENCE_OBJECTS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(REFERENCE_NAMES)))
BENCH_REFERENCE_OBJECTS := $(addprefix $(BENCH_BUILD_DIR)/,$(addsuffix .o,$(REFERENCE_NAMES)))

DEBUG ?= 1
# INCLUDE_FLAGS = -I../src -DHPCG_NO_MPI $(OMP_DEFS)
INCLUDE_FLAGS = -I../src -DHPCG_NO_MPI -DHPCG_CONTIGUOUS_ARRAYS $(OMP_DEFS) $(FORMAT_DEFS)
ifeq ($(DEBUG),1)
INCLUDE_FLAGS += -DHPCG_DEBUG
else ifneq ($(DEBUG),0)
$(error DEBUG must be 0 or 1)
endif

ifeq ($(RAVE_EMULATION), 1)
ifeq ($(SDV_TRACING), 1)
COMMON_FLAGS += -DSDV_TRACING $(SDV_TRACE_INCL)
LDFLAGS += $(SDV_TRACE_C_LINK)
endif
endif

.PHONY: all run test bench bench-both run-bench clean
all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $@

$(BENCH_BUILD_DIR):
	mkdir -p $@

# Disable automatic vectorization in the reference oracle, so the _ref kernels
# stay strictly scalar and remain a valid baseline for the RVV kernels.
$(REFERENCE_OBJECTS): EXTRA_FLAGS = $(SCALAR_FLAGS)
$(BENCH_REFERENCE_OBJECTS): EXTRA_FLAGS = $(BENCH_REF_FLAGS)

$(BUILD_DIR)/main.o: main.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(INCLUDE_FLAGS) $(CXXFLAGS) $(COMMON_FLAGS) $(SCALAR_FLAGS)  -fno-fast-math -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: ../src/%.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(INCLUDE_FLAGS) $(CXXFLAGS) $(COMMON_FLAGS) $(EXTRA_FLAGS) -MMD -MP -c $< -o $@

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(COMMON_FLAGS) $(LDFLAGS) $(OBJECTS) $(LDLIBS) -o $@

$(BENCH_BUILD_DIR)/bench.o: bench.cpp Makefile | $(BENCH_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(INCLUDE_FLAGS) -DBENCH_REF_AUTOVEC=$(REF_AUTOVEC) $(CXXFLAGS) $(COMMON_FLAGS) $(SCALAR_FLAGS) -fno-fast-math -MMD -MP -c $< -o $@

$(BENCH_BUILD_DIR)/%.o: ../src/%.cpp Makefile | $(BENCH_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(INCLUDE_FLAGS) $(CXXFLAGS) $(COMMON_FLAGS) $(EXTRA_FLAGS) -MMD -MP -c $< -o $@

$(BENCH_TARGET): $(BENCH_OBJECTS)
	$(CXX) $(CXXFLAGS) $(COMMON_FLAGS) $(LDFLAGS) $(BENCH_OBJECTS) $(LDLIBS) -o $@

bench: $(BENCH_TARGET)

bench-both:
	$(MAKE) bench REF_AUTOVEC=0 MATRIX_FORMAT=$(MATRIX_FORMAT)
	$(MAKE) bench REF_AUTOVEC=1 MATRIX_FORMAT=$(MATRIX_FORMAT)

run: $(TARGET)
	./$(TARGET) $(NX) $(NY) $(NZ) $(THREADS) $(OUTPUT_DIR)

run-bench: $(BENCH_TARGET)
	./$(BENCH_TARGET) $(NX) $(NY) $(NZ) $(THREADS) $(BENCH_ITERS) $(BENCH_WARMUP) --kernels $(BENCH_KERNELS)

test: $(TARGET)
	./$(TARGET) 8 8 8 1 results_make_threads1
ifeq ($(OPENMP),1)
	./$(TARGET) 8 8 8 4 results_make_threads4
	./$(TARGET) 16 8 24 3 results_make_rectangular
endif

clean:
	$(RM) $(OBJECTS) $(OBJECTS:.o=.d) $(TARGET)
	$(RM) -r build_bench_scalar_omp$(OPENMP)_$(FORMAT_TAG) build_bench_autovec_omp$(OPENMP)_$(FORMAT_TAG)

-include $(OBJECTS:.o=.d) $(BENCH_OBJECTS:.o=.d)

