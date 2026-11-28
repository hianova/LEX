CC        ?= clang
FLOW_DIR  ?= ../FLOW
FLOW      ?= $(FLOW_DIR)/build/flow
RUST_LLD  ?= $(shell rustc --print sysroot)/lib/rustlib/$(shell rustc -vV | awk '/host:/{print $$2}')/bin/rust-lld
Z3        ?= z3
NODE      ?= node
LEAN      ?= $(shell command -v lean || echo $(HOME)/.elan/bin/lean)
LEANCHECKER ?= $(shell command -v leanchecker || echo $(HOME)/.elan/bin/leanchecker)
CARGO     ?= cargo

GPR_FLAGS := -std=c17 -O2 -ffreestanding -fno-builtin -fno-stack-protector -mgeneral-regs-only -fno-jump-tables -mstack-probe-size=65536 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk
WASM_FLAGS:= --target=wasm32 -O3 -std=c17 -ffreestanding -nostdlib -fno-builtin -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk

C_CORE    := csrc/lex_geom_ring0.c csrc/lex_sound_ring0.c csrc/lex_ppm.c csrc/lex_time.c csrc/lex_bopomofo.c csrc/lex_viterbi.c csrc/lex_core.c
WASM_SRCS := wasm_geom:lex_geom_ring0 wasm_sound:lex_sound_ring0 lex_ppm:lex_ppm lex_time:lex_time lex_bopomofo:lex_bopomofo lex_viterbi:lex_viterbi lex_core:lex_core lex_wasm:lex_wasm

.PHONY: all flow-gen release wasm pure-gpr z3 lean rust-test wasm-test test bench bench-real evolve disambig layout clean

all: flow-gen pure-gpr release wasm

flow-gen:
	@mkdir -p include proofs build
	$(FLOW) schema check spec/lex_arena.fspec
	$(FLOW) schema emit c17 spec/lex_arena.fspec include/lex_flow_arena.h
	$(FLOW) schema emit smt2 spec/lex_arena.fspec proofs/lex_arena_schema.smt2
	@{ echo "/* Generated from include/lex_flow_arena.h by Makefile flow-gen (zero flow.h dependency) */"; \
	   echo "#ifndef LEX_SCHEMA_HASH_H"; \
	   echo "#define LEX_SCHEMA_HASH_H"; \
	   echo "#include <stdint.h>"; \
	   grep '^#define LEX_FLOW_ARENA_SCHEMA_HASH' include/lex_flow_arena.h; \
	   echo "#endif"; } > include/lex_schema_hash.h
	$(FLOW) fir asm spec/lex_slip_kernel_a.fasm build/lex_slip_a.fir
	$(FLOW) fir asm spec/lex_slip_kernel_b.fasm build/lex_slip_b.fir
	$(FLOW) fir pack build/lex_slip_a.fir build/lex_slip.fir2
	$(FLOW) fir unpack build/lex_slip.fir2 build/lex_slip_rt.fir
	$(FLOW) fir equiv build/lex_slip_a.fir build/lex_slip_b.fir proofs/lex_slip_equiv.smt2
	$(FLOW) fir emit c17 build/lex_slip_a.fir include/lex_flow_slip.h --name lex_flow_slip_eval
	$(FLOW) fir emit smt2 build/lex_slip_a.fir proofs/lex_slip_kernel.smt2 --name lex_flow_slip_eval
	$(FLOW) fir asm spec/lex_sound_b4_a.fasm build/lex_sound_b4_a.fir
	$(FLOW) fir asm spec/lex_sound_b4_b.fasm build/lex_sound_b4_b.fir
	$(FLOW) fir equiv build/lex_sound_b4_a.fir build/lex_sound_b4_b.fir proofs/lex_sound_b4_equiv.smt2
	$(FLOW) fir emit c17 build/lex_sound_b4_a.fir include/lex_flow_sound_b4.h --name lex_flow_sound_b4_eval
	$(FLOW) fir emit smt2 build/lex_sound_b4_a.fir proofs/lex_sound_b4_kernel.smt2 --name lex_flow_sound_b4_eval

release: flow-gen
	FLOW_DIR=$(FLOW_DIR) $(CARGO) build --release

build/lex_core.wasm: flow-gen $(C_CORE) csrc/lex_wasm.c include/*.h
	@mkdir -p build/wasm_obj
	@for pair in $(WASM_SRCS); do \
		obj=$${pair%%:*}; src=$${pair##*:}; \
		$(CC) $(WASM_FLAGS) -c csrc/$${src}.c -o build/wasm_obj/$${obj}.o; \
	done
	"$(RUST_LLD)" -flavor wasm --no-entry --export-all -z stack-size=65536 build/wasm_obj/*.o -o build/lex_core.wasm

wasm: build/lex_core.wasm

pure-gpr: flow-gen
	@mkdir -p build
	$(CC) $(GPR_FLAGS) -c csrc/lex_geom_ring0.c -o build/lex_geom_ring0.o
	$(CC) $(GPR_FLAGS) -c csrc/lex_sound_ring0.c -o build/lex_sound_ring0.o
	$(CC) $(GPR_FLAGS) -c csrc/lex_ppm.c -o build/lex_ppm_gpr.o
	@if [ -n "$$(nm -u build/lex_geom_ring0.o build/lex_sound_ring0.o build/lex_ppm_gpr.o | grep -vE '^($$|build/|/)' || true)" ]; then \
		echo "PURE_GPR_UNDEF_FAIL:"; nm -u build/lex_geom_ring0.o build/lex_sound_ring0.o build/lex_ppm_gpr.o; exit 1; \
	fi
	@if objdump -d build/lex_geom_ring0.o build/lex_sound_ring0.o build/lex_ppm_gpr.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -qE '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; then \
		echo "PURE_GPR_FAIL:"; objdump -d build/lex_geom_ring0.o build/lex_sound_ring0.o build/lex_ppm_gpr.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -E '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; exit 1; \
	fi
	@echo "PURE_GPR_PASS (0 undef + 0 FPU/SIMD/div/indirect-branch across lex_geom_ring0 + lex_sound_ring0 + lex_ppm)"

z3: flow-gen
	@test "$$($(Z3) proofs/lex_arena_schema.smt2)" = "unsat"
	@test "$$($(Z3) proofs/lex_slip_equiv.smt2)" = "unsat"
	@test "$$($(Z3) proofs/lex_sound_b4_equiv.smt2)" = "unsat"
	@test "$$($(Z3) proofs/lex_invariants.smt2 | tr '\n' ' ')" = "sat unsat unsat unsat unsat unsat unsat "
	@echo "Z3_ALL_PROOFS_PASS (schema unsat + slip_equiv unsat + sound_b4_equiv unsat + 7 QF_LIA invariants)"

lean:
	@mkdir -p build/lean/Lex
	$(LEAN) -DwarningAsError=true -o build/lean/Lex/LexSoundness.olean theory/lean/Lex/LexSoundness.lean
	LEAN_PATH=build/lean $(LEANCHECKER) Lex.LexSoundness
	@echo "LEAN_PROOFS_PASS (Lex.LexSoundness: 0 sorry, 0 axiom, leanchecker verified)"

rust-test: flow-gen
	FLOW_DIR=$(FLOW_DIR) $(CARGO) clippy --all-targets -- -D warnings
	FLOW_DIR=$(FLOW_DIR) $(CARGO) test

wasm-test: build/lex_core.wasm
	$(NODE) --check web/app.js
	$(NODE) web/verify_lex_wasm.mjs

test: pure-gpr z3 lean rust-test wasm-test
	./target/release/lex selftest
	./target/release/lex evolve
	./target/release/lex disambig
	./target/release/lex bench

bench: release
	./target/release/lex bench

bench-real: release
	./target/release/lex bench-real

evolve: release
	./target/release/lex evolve

disambig: release
	./target/release/lex disambig

layout: release
	./target/release/lex layout --iters 15000

clean:
	rm -rf build target
