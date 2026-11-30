# SPDX-License-Identifier: Apache-2.0
SHELL       := /bin/bash
.SHELLFLAGS := -euo pipefail -c
CXX         ?= g++
NVCC        ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
ARCH        ?= sm_86
CACHE_ROOT  ?= $(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache)
BUILD_DIR   := $(CACHE_ROOT)/holosphere_v6_build

BENCH_BIN   := $(BUILD_DIR)/silisphere_v2_bench_sm86
KERNEL_OBJ  := $(BUILD_DIR)/silisphere_v2_kernels_sm86.o
KERNEL_SO   := $(BUILD_DIR)/libsilisphere_v2_kernels.so
TRAIN_SO    := $(BUILD_DIR)/libsilisphere_v2_train_ext.so
CPU_TEST    := $(BUILD_DIR)/silisphere_v2_cpu_arena_ref

CXXFLAGS    := -O3 -std=c++17 -Wall -Wextra -Werror
SANFLAGS    := -O1 -g -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
NVCCFLAGS   := -arch=$(ARCH) -O3 -std=c++17 --ptxas-options=-v --Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror -ldl -lpthread
OBJ_FLAGS   := -arch=$(ARCH) -O3 -std=c++17 --ptxas-options=-v --Werror all-warnings -Xcompiler -fPIC,-Wall,-Wextra,-Werror -DSILISPHERE2_BUILD_OBJ -c
SO_NVCCFLAGS:= -arch=$(ARCH) -O3 -std=c++17 --ptxas-options=-v --Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror -DSILISPHERE2_BUILD_SHARED_SO

.PHONY: all compile-cuda kernel-obj kernel-so train-ext audit-sass test-cpu verify-v6 clean

all: test-cpu verify-v6

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

compile-cuda: $(BENCH_BIN)

$(BENCH_BIN): silisphere_v2_bench_sm86.cu silisphere_v2_kernels_sm86.cu silisphere_v2_arena.hpp | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(NVCCFLAGS) -I. silisphere_v2_bench_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_bench.log"

kernel-obj: $(KERNEL_OBJ)

$(KERNEL_OBJ): silisphere_v2_kernels_sm86.cu silisphere_v2_arena.hpp | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(OBJ_FLAGS) -I. silisphere_v2_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_obj.log"

kernel-so: $(KERNEL_SO)

$(KERNEL_SO): silisphere_v2_kernels_sm86.cu silisphere_v2_arena.hpp | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(SO_NVCCFLAGS) -I. silisphere_v2_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_so.log"

train-ext: $(TRAIN_SO)

$(TRAIN_SO): silisphere_v2_train_ext.cu | $(BUILD_DIR)
	CUDA_VISIBLE_DEVICES="" $(NVCC) $(SO_NVCCFLAGS) -I. silisphere_v2_train_ext.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_train.log"

audit-sass: compile-cuda kernel-obj kernel-so train-ext
	cuobjdump --dump-sass "$(BENCH_BIN)" > "$(BUILD_DIR)/bench.sass"
	cuobjdump -res-usage "$(BENCH_BIN)" > "$(BUILD_DIR)/bench_res.txt"
	cuobjdump --dump-sass "$(KERNEL_OBJ)" > "$(BUILD_DIR)/obj.sass"
	cuobjdump -res-usage "$(KERNEL_OBJ)" > "$(BUILD_DIR)/obj_res.txt"
	cuobjdump --dump-sass "$(KERNEL_SO)" > "$(BUILD_DIR)/so.sass"
	cuobjdump -res-usage "$(KERNEL_SO)" > "$(BUILD_DIR)/so_res.txt"
	cuobjdump --dump-sass "$(TRAIN_SO)" > "$(BUILD_DIR)/train.sass"
	cuobjdump -res-usage "$(TRAIN_SO)" > "$(BUILD_DIR)/train_res.txt"
	@python3 -I -B verify_silisphere_v2.py --audit-sass-dir "$(BUILD_DIR)" --json
	@echo "ZERO_SPILL_SASS_AUDIT_PASS=1"

test-cpu: $(BUILD_DIR)
	printf '#include "silisphere_v2_arena.hpp"\nint main() { return silisphere_v2::run_arena_cpu_selftest(); }\n' | CUDA_VISIBLE_DEVICES="" $(CXX) $(SANFLAGS) -I. -x c++ - -lm -ldl -lpthread -o "$(CPU_TEST)"
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 CUDA_VISIBLE_DEVICES="" "$(CPU_TEST)" 2> "$(BUILD_DIR)/cpu_test.stderr"
	@test ! -s "$(BUILD_DIR)/cpu_test.stderr"
	@if command -v "$(NVCC)" >/dev/null 2>&1; then \
		$(MAKE) compile-cuda; \
		CUDA_VISIBLE_DEVICES="" "$(BENCH_BIN)" --cpu-selftest; \
	fi

verify-v6:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B verify_silisphere_v2.py --check --json

clean:
	@test -n "$(BUILD_DIR)"
	BUILD_DIR="$(BUILD_DIR)" && rm -f \
	  "$${BUILD_DIR:?}/silisphere_v2_cpu_arena_ref" \
	  "$${BUILD_DIR:?}/cpu_test.stderr" \
	  "$${BUILD_DIR:?}/silisphere_v2_bench_sm86" \
	  "$${BUILD_DIR:?}/silisphere_v2_kernels_sm86.o" \
	  "$${BUILD_DIR:?}/libsilisphere_v2_kernels.so" \
	  "$${BUILD_DIR:?}/libsilisphere_v2_train_ext.so" \
	  "$${BUILD_DIR:?}/ptxas_bench.log" "$${BUILD_DIR:?}/ptxas_obj.log" "$${BUILD_DIR:?}/ptxas_so.log" "$${BUILD_DIR:?}/ptxas_train.log" \
	  "$${BUILD_DIR:?}/bench.sass" "$${BUILD_DIR:?}/obj.sass" "$${BUILD_DIR:?}/so.sass" "$${BUILD_DIR:?}/train.sass" \
	  "$${BUILD_DIR:?}/bench_res.txt" "$${BUILD_DIR:?}/obj_res.txt" "$${BUILD_DIR:?}/so_res.txt" "$${BUILD_DIR:?}/train_res.txt" \
	  "$${BUILD_DIR:?}/sass_audit.json"
	@if [ -d "$(BUILD_DIR)" ]; then rmdir --ignore-fail-on-non-empty "$(BUILD_DIR)" 2>/dev/null || true; fi
