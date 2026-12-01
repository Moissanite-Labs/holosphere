PYTHON ?= python3
NVCC ?= nvcc
CUDA_ARCH ?= sm_86

.PHONY: help test test-3mode bench-cpu lean-verify lean-test cuda-build check-zero-spill cuda-build-all cuda-verify-ptxas cuda-verify-e2e verify-v4-monarch2 verify-loopcd-strang verify-fourier-mux verify-v5 test-v5 cuda-audit-sass-v5 verify-v6 test-v6 cuda-audit-sass-v6 audit-hygiene clean

help:
	@echo "HoloSphere targets:"
	@echo "  make test              Run CPU unit test suite (CUDA_VISIBLE_DEVICES='')"
	@echo "  make test-3mode        Run 3-mode isolated -I parity (-I -B, -I -O -B, -I -B -W error)"
	@echo "  make bench-cpu         Run PREREG-S114 CPU preflight parity & gradcheck benchmark"
	@echo "  make lean-verify       Verify pure-Init Lean 4.36.0 suite (5 modules, 51 theorems, 0 sorryAx)"
	@echo "  make lean-test         Run 3-mode isolated -I Lean R5 verification test suite"
	@echo "  make cuda-build        Compile all bare-metal sm_86 CUDA kernels (printing ptxas stats)"
	@echo "  make check-zero-spill  Verify sm_86 ptxas zero-spill receipts and cu_sha256 source bindings"
	@echo "  make cuda-build-all    Compile all 40/40 core/S117/V3 sm_86 kernels offline via local nvcc (0 B spills enforced)"
	@echo "  make cuda-verify-ptxas Verify 13 pinned nvcc 13.4.92 ptxas receipts (S117 11/11 + V3 2/2) + 27-kernel SU(2) source SHA"
	@echo "  make cuda-verify-e2e   Verify 16/16 zero-spill E2E engine ptxas + Zone-B live receipts & stdlib ABI"
	@echo "  make verify-v4-monarch2 Verify HoloSphere-V4 Monarch-2 receipts and 3x -I negative controls"
	@echo "  make verify-loopcd-strang Verify 38-theorem LoopCDStrang pure-Init Lean 4.36.0 & pure-Q suite"
	@echo "  make verify-fourier-mux Verify 18-theorem Fourier-Mux & SU(2) loop study (pure-Q + Lean 4.36.0)"
	@echo "  make verify-v5         Verify SiliSphere (HoloSphere-V5 15M) receipts, pure-Q gates & 3x -I parity"
	@echo "  make test-v5           Run SiliSphere V5 C++20 reference & CPU unit suite"
	@echo "  make cuda-audit-sass-v5 Compile all 14/14 V5 sm_86 kernels (.o/.so/bench) & audit <=48 regs, 0 spill, 0 LDL/STL"
	@echo "  make verify-v6         Verify SiliSphere-2.0 (HoloSphere-V6 15M) receipts, pure-Q provers & 3x -I parity"
	@echo "  make test-v6           Run SiliSphere-2.0 V6 C++17 reference & CPU unit suite"
	@echo "  make cuda-audit-sass-v6 Compile all 17/17 V6 inference + 4/4 train_ext sm_86 kernels & audit 0 spill, 0 LDL/STL"
	@echo "  make audit-hygiene     Verify 0 bare asserts, 0 /home/ leaks, 0 weights, 0 __pycache__"
	@echo "  make clean             Remove build artifacts and bytecode"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B -m unittest discover -s tests -p "test_*.py" -v

test-3mode:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		echo "=== [$$flags] ==="; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags tests/run_all.py; \
	done

bench-cpu:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B holosphere/benchmarks/prereg_s114_suite.py --cpu-preflight --json

lean-verify:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B lean/verify_holosphere_lean.py --check --json
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B lean/verify_holosphere_lean.py --verify-all-lean --json

lean-test:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		echo "=== [lean $$flags] ==="; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags lean/test_holosphere_lean_r5.py; \
	done

cuda-build:
	@set -e; \
	for pair in \
		"su2_holonomy_scan_sm86.cu:libsu2_holonomy_sm86.so" \
		"holosphere_h256_chunk32_sm86.cu:libholosphere_h256_chunk32_sm86.so" \
		"holosphere_v3_frontier_sm86.cu:libholosphere_v3_frontier_sm86.so"; do \
		cu="holosphere/kernels/csrc/$${pair%%:*}"; \
		so="holosphere/kernels/csrc/$${pair##*:}"; \
		if [ -f "$$cu" ]; then \
			$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v -Iinclude -Xcompiler -fPIC -shared "$$cu" -o "$$so"; \
		fi; \
	done

check-zero-spill:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c "import hashlib, json, pathlib, sys; root = pathlib.Path('holosphere/kernels/csrc'); [sys.exit(f'FAIL {r}') if (d := json.loads((root / r).read_text('utf-8')))['nonzero_spill_kernels'] != 0 or hashlib.sha256((root / d['cu_filename']).read_bytes()).hexdigest() != d['cu_sha256'] else print('OK', r, d['total_kernels'], 'kernels') for r in ('ptxas_s117_zero_spill_receipt.json', 'ptxas_v3_frontier_zero_spill_receipt.json')]"

cuda-verify-e2e:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B holosphere/e2e_engine.py --verify-receipt --self-test --json

verify-v4-monarch2:
	$(MAKE) -f cuda/v4_monarch2/holosphere_v4_monarch2.mk PYTHON="$(PYTHON)" verify-v4-monarch2

verify-loopcd-strang:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags lean/loopcd_strang/verify_loopcd_strang.py --check >/dev/null; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags tests/test_loopcd_strang_r5.py >/dev/null; \
	done
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B lean/loopcd_strang/verify_loopcd_strang.py --check --live-lean

verify-fourier-mux:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags studies/fourier-mux-holosphere-v5/verify_s164_fourier_mux_loop.py --check --json >/dev/null; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags studies/fourier-mux-holosphere-v5/test_s164_fourier_mux_loop_r5.py >/dev/null; \
	done
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B studies/fourier-mux-holosphere-v5/verify_s164_fourier_mux_loop.py --check --json --live-lean

verify-v5:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags cuda/v5_silisphere/verify_silisphere_v5.py --check --json >/dev/null; \
	done
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B cuda/v5_silisphere/train_and_verify_silisphere_v5.py --ast-mock-dryrun
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B cuda/v5_silisphere/train_and_verify_silisphere_v5.py --check --allow-fail-gate

test-v5:
	$(MAKE) -C cuda/v5_silisphere test-cpu verify-v5 clean
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silisphere_v5_cpu.py -v

cuda-audit-sass-v5:
	$(MAKE) -C cuda/v5_silisphere audit-sass clean

verify-v6:
	@set -e; \
	for flags in "-I -B" "-I -O -B" "-I -B -W error"; do \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) $$flags cuda/v6_silisphere/verify_silisphere_v2.py --check --json >/dev/null; \
	done

test-v6:
	$(MAKE) -C cuda/v6_silisphere test-cpu verify-v6 clean
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silisphere_v6_cpu.py -v

cuda-audit-sass-v6:
	$(MAKE) -C cuda/v6_silisphere audit-sass clean

audit-hygiene:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_repo_hygiene.py -v

clean:
	$(MAKE) -C cuda/v5_silisphere clean
	$(MAKE) -C cuda/v6_silisphere clean
	rm -f holosphere/kernels/csrc/libsu2_holonomy_sm86.so
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c 'import pathlib, shutil; root = pathlib.Path("."); [shutil.rmtree(p) for p in root.rglob("__pycache__") if ".git" not in p.parts and p.is_dir()]; [p.unlink() for p in root.rglob("*.pyc") if ".git" not in p.parts and p.is_file()]; [shutil.rmtree(root / d) for d in ("build", "dist") if (root / d).is_dir() and not (root / d).is_symlink()]; [shutil.rmtree(p) for p in root.glob("*.egg-info") if p.is_dir() and not p.is_symlink()]'

# Local offline nvcc compile of all 40/40 core/S117/V3 sm_86 kernels (27 + 11 + 2, 0 B spills enforced)
cuda-build-all:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B holosphere/kernels/ptxas_check.py \
		--nvcc "$(NVCC)" --arch "$(CUDA_ARCH)" --compile --json

# CPU receipt check: verifies 13 committed nvcc 13.4.92 receipts (S117 11/11 + V3 2/2) + 27-kernel SU(2) source presence/SHA
cuda-verify-ptxas:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B holosphere/kernels/ptxas_check.py \
		--verify-receipts --json
