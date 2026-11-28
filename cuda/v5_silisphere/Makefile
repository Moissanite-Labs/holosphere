# SPDX-License-Identifier: Apache-2.0
SHELL      := /bin/bash
.SHELLFLAGS := -euo pipefail -c

NVCC   ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
CXX    ?= g++
PYTHON ?= python3
ARCH   ?= sm_86
BUILD_DIR := /tmp/holosphere_v5_build

BENCH_BIN    := $(BUILD_DIR)/silisphere_v5_bench
KERNEL_SO    := $(BUILD_DIR)/libsilisphere_v5.so
KERNEL_OBJ   := $(BUILD_DIR)/silisphere_v5_kernels_sm86.o
CPU_TEST_BIN := $(BUILD_DIR)/silisphere_v5_cpu_test

HOST_WARN_FLAGS := -Wall -Wextra -Werror
NVCC_WARN_FLAGS := --Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror

CXXFLAGS     := -O3 -std=c++20 $(HOST_WARN_FLAGS)
NVCCFLAGS    := -O3 -std=c++20 -arch=$(ARCH) $(NVCC_WARN_FLAGS) -Xptxas -v -ldl -lpthread
SO_NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror --Werror all-warnings -Xptxas -v -DSILISPHERE_BUILD_SHARED_SO

.PHONY: all cpu kernel-so kernel-obj bench-build test-cpu verify-v5 audit-sass clean

all: test-cpu verify-v5

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

cpu: $(BUILD_DIR) silisphere_v5_arena.hpp silisphere_v5_cpu_selftest.cpp
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -I. silisphere_v5_cpu_selftest.cpp -o "$(CPU_TEST_BIN)"

bench-build: $(BUILD_DIR) silisphere_v5_arena.hpp silisphere_v5_kernels_sm86.cu silisphere_v5_bench_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCCFLAGS) -I. silisphere_v5_bench_sm86.cu -o "$(BENCH_BIN)" 2>&1 | tee "$(BUILD_DIR)/ptxas_bench.log"

kernel-obj: $(BUILD_DIR) silisphere_v5_arena.hpp silisphere_v5_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCCFLAGS) -I. -c silisphere_v5_kernels_sm86.cu -o "$(KERNEL_OBJ)" 2>&1 | tee "$(BUILD_DIR)/ptxas_obj.log"

kernel-so: $(BUILD_DIR) silisphere_v5_arena.hpp silisphere_v5_kernels_sm86.cu
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(SO_NVCCFLAGS) -I. silisphere_v5_kernels_sm86.cu -o "$(KERNEL_SO)" 2>&1 | tee "$(BUILD_DIR)/ptxas_so.log"

test-cpu: cpu
	CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(CPU_TEST_BIN)"
	@if command -v "$(NVCC)" >/dev/null 2>&1; then \
		$(MAKE) bench-build; \
		CUDA_VISIBLE_DEVICES="" timeout -k 5 60 "$(BENCH_BIN)" --cpu-selftest; \
	fi

verify-v5:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B verify_silisphere_v5.py --check --json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B train_and_verify_silisphere_v5.py --ast-mock-dryrun
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B train_and_verify_silisphere_v5.py --check --allow-fail-gate

audit-sass: bench-build kernel-obj kernel-so
	@echo "=== Checking sm_86 register cap (<=48), 0 stack, 0 spill, 0 LDL/STL across bench, .o, AND .so ==="
	@cuobjdump -res-usage "$(BENCH_BIN)" > "$(BUILD_DIR)/res_usage.txt"
	@cuobjdump -sass "$(BENCH_BIN)" > "$(BUILD_DIR)/sass.txt"
	@cuobjdump -res-usage "$(KERNEL_OBJ)" > "$(BUILD_DIR)/obj_res_usage.txt"
	@cuobjdump -sass "$(KERNEL_OBJ)" > "$(BUILD_DIR)/obj_sass.txt"
	@cuobjdump -res-usage "$(KERNEL_SO)" > "$(BUILD_DIR)/so_res_usage.txt"
	@cuobjdump -sass "$(KERNEL_SO)" > "$(BUILD_DIR)/so_sass.txt"
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B verify_silisphere_v5.py --audit-sass-dir "$(BUILD_DIR)" --json

clean:
	rm -f /tmp/holosphere_v5_build/silisphere_v5_bench /tmp/holosphere_v5_build/libsilisphere_v5.so /tmp/holosphere_v5_build/silisphere_v5_kernels_sm86.o /tmp/holosphere_v5_build/silisphere_v5_cpu_test /tmp/holosphere_v5_build/res_usage.txt /tmp/holosphere_v5_build/sass.txt /tmp/holosphere_v5_build/obj_res_usage.txt /tmp/holosphere_v5_build/obj_sass.txt /tmp/holosphere_v5_build/so_res_usage.txt /tmp/holosphere_v5_build/so_sass.txt /tmp/holosphere_v5_build/ptxas_bench.log /tmp/holosphere_v5_build/ptxas_obj.log /tmp/holosphere_v5_build/ptxas_so.log
	@if [ -d "/tmp/holosphere_v5_build" ]; then rmdir "/tmp/holosphere_v5_build" 2>/dev/null || true; fi
