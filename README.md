# LEX v2.1 — `SOUND × Time` Evolutionary Offline Language & Keyboard Engine on `FLOW`

Zero hardcoded phrase dictionaries and zero hardcoded word-aspect labels on content words: language is modeled orthogonally across **synchronic semantic topology ([`SOUND`](https://github.com/hianova/SOUND))** and **built-in diachronic causal phase evolution (`csrc/lex_time.c`)** on top of the freestanding **[`FLOW`](https://github.com/hianova/FLOW)** substrate.

## Architecture

1. **`FLOW` Substrate (Single Source of Truth + Formal Equivalence)**:
   - [`spec/lex_arena.fspec`](spec/lex_arena.fspec) -> `2,733`-cell `64B`-aligned Arena (`SCHEMA_HASH`, Z3 `QF_LIA` proof, `"FLWA"` wire persistence of PPM-D + crystallized Time Scars).
   - [`spec/lex_slip_kernel_{a,b}.fasm`](spec/lex_slip_kernel_a.fasm) + [`spec/lex_sound_b4_{a,b}.fasm`](spec/lex_sound_b4_a.fasm) -> Z3 `QF_BV` equivalence miters + Pure-GPR C17 emitters (`lex_flow_slip_eval`, `lex_flow_sound_b4_eval`).
   - [`proofs/lex_invariants.smt2`](proofs/lex_invariants.smt2) -> `1` `sat` anti-vacuity witness + `6` `unsat` `QF_LIA` formal invariants (including Check 7: Topic-Fiber Čech Sheaf $H^1$ dominance over bounded frequency priors `< 196608` Q16).
2. **`SOUND` Ring-0 Synchronic Semantics ([`csrc/lex_sound_ring0.c`](csrc/lex_sound_ring0.c))**:
   - 4-valued Belnap Bilattice ($B_4$: `BOT`, `F`, `T`, `TOP`), discrete Čech Sheaf Cohomology $H^1(\mathcal{G}, \mathbb{Z}_4)$ sentence gluing (`lex_sound_eval_sheaf_cover` over pairwise 64-bit `topic_fiber` covers), Vendler Aktionsart (`±Dynamic × ±Telic`) aspect firewall, and Presupposition Projection.
3. **Diachronic Time Evolution Engine ([`csrc/lex_time.c`](csrc/lex_time.c))**:
   - Strict-causal blank-slate startup (`0` hardcoded multi-char words), $\Delta\text{MDL}$ net compression crystallization, 32-bit context-dipole dispersion (`>= 2` contexts required for `SCAR`), exact unit-level Jensen-Shannon Divergence (JSD) regime-shift detection with Scar persistence, unsupervised closed-class distributional probe induction (`LEX_PROBE_{ENTITY,EVENT,STATE,FUNCTION}`), 64-bit `topic_fiber` Bloom emergence, and Adjacent-Possible morpheme collision.
4. **Minimal Phonology, Zero-Dep Rust Host & Web Playground (`csrc/`, `src/`, `web/`)**:
   - [`csrc/lex_bopomofo.c`](csrc/lex_bopomofo.c) holds only single-syllable Daqian phonology (`75` single-character primitives); multi-character words emerge via Time Scars + compositional Viterbi + Order-4 PPM-D + `lex_sound_eval_sheaf_cover` homophone disambiguation.
5. **Quantization vs Semantic Topology Empirical Probe ([`experiments/quant_topology/`](experiments/quant_topology/quant_topology_probe.py))**:
   - Benchmarks Google Gemma 3 (`270M` & `4.30B`) with official `Gemma Scope 2` JumpReLU SAEs across `BF16 -> INT8 -> INT4 -> INT3 -> INT2` to measure the bifurcation between continuous Shannon metrics (`PPL`, `H_tok`) and discrete semantic routing (`SAE Jaccard`, `Top-1` factual recall, `H_sem`).

## Prerequisites

Clone and build the public [`FLOW`](https://github.com/hianova/FLOW) sibling workspace (or point `FLOW_DIR` to it), alongside `clang`, `cargo`/`rustc`, `z3`, and `node` (for WASM verification):

```sh
git clone https://github.com/hianova/FLOW.git ../FLOW
make -C ../FLOW
```

## Build, Verify & Benchmarks

```sh
make clean all test
make bench-real              # Suite 1 external corpus + Suite 2 (100 blind homophones) + Suite 3 (10k tok p50/p99)
./target/release/lex evolve
./target/release/lex disambig
./target/release/lex bench
./target/release/lex layout --iters 15000
./target/release/lex decode "su3cl3 gti cmomit"
./target/release/lex save /tmp/lex.flwa --train "searu substrate"
./target/release/lex load /tmp/lex.flwa --decode "seary su3cl3"
./target/release/lex serve --port 8765
```

## Key Verified Results

- **Formal & Ring-0 Guarantees**: `PURE_GPR_PASS` (`0` undef / FPU / SIMD / div / indirect branches), `Z3_ALL_PROOFS_PASS` (`schema unsat` + `slip_equiv unsat` + `sound_b4_equiv unsat` + `7 QF_LIA invariants`), `cargo test` (`11/11` ok), `LEX_V2_1_WASM_VERIFY_PASS`.
- **Blank-Slate Blind A/B Homophone Disambiguation (`start_units = 0`)**:
  - `lex disambig` (10 controlled cases): Freq/PPM Baseline `3/10 (30.0%)` vs **`SOUND × Time` Sheaf `10/10 (100.0%)`**.
  - `lex bench-real` Suite 2 (100 blind cases across 5 homophone classes): Freq/PPM Baseline `75/100 (75.0%)` vs **`SOUND × Time` Sheaf `100/100 (100.0%)`** (`+25.0 pp`).
- **10,000-Token Streaming Stress (`lex bench-real` Suite 3)**: `~21k tok/s`, median per-token latency `p50 ~45 us`, `p99 ~88 us` within a fixed `228,560 B` C struct footprint.
- **LLM Quantization × Gemma Scope 2 SAE Topology (`4.30B`, [`results_gemma3_4b_colab.json`](experiments/quant_topology/results_gemma3_4b_colab.json))**:
  - Shared-syntax template Jaccard **`0.6513`** vs same-fact forward/reverse Jaccard **`0.1651`** vs cross-domain factual Jaccard **`0.0447`**.
  - At `INT4`, prose Shannon entropy `H_tok` rises only `+0.115 bits` (`5.214 -> 5.329`), while `SAE Top-50 Jaccard` already drops `-22.9 pp` (`1.0000 -> 0.7706`) and factual `Top-1` drops `-11.1 pp` (`75.0% -> 63.9%`); at `INT2`, `H_tok` collapses below baseline (`3.216 bits`) while `SAE Jac50` drops to `0.0042` (`0.0%` factual accuracy).
