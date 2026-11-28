# Quantization vs. Semantic Topology — Empirical Research Harness

> **Scope Notice:** This directory is an **offline empirical research harness** (Python / PyTorch) used to study sparse semantic routing and low-bit quantization bifurcation in transformer weights. It is **not** part of the **LEX Production Core** (`csrc/`, `src/`, `web/`, `spec/`, `proofs/`, `theory/`), which is a freestanding C17/Rust/WASM zero-hardcode offline language engine.

## Script & Modes

[`quant_topology_probe.py`](quant_topology_probe.py) runs three experiments on any cached causal LM:

1. **Experiment 1 — Routing Topology (BF16):**
   - Measures forward vs. reverse factual recall asymmetry (`fwd_top1_acc`, `rev_top1_acc`, `|ΔlogP|`).
   - Computes residual-stream cosine similarity (`Resid Cos`) across shared-syntax templates, forward/reverse pairs of the same fact, same-domain facts, and cross-domain links.
   - When a Gemma Scope 2 JumpReLU SAE is loaded, additionally measures active `L0` and pairwise `SAE Jaccard` overlap.
2. **Experiment 2 — Shannon Entropy vs. Semantic Topology Under Quantization:**
   - Sweeps `BF16 -> INT8 -> INT4 -> INT3 -> INT3+SW(0.1%) -> INT2 -> INT2+SW(0.1%)` (`+SW` preserves the top `0.1%` magnitude weights in BF16 across `down_proj` and `o_proj`).
   - Compares continuous prose metrics (`Prose PPL`, `H_tok`) against discrete factual/topological metrics (`Fact Top-1/Top-5`, `Tgt Prob`, `H_sem`, `Res Cos`, `SAE Cos`, `SAE Jac50`).
3. **Experiment 3 — Equal-Bit-Budget LEX Topology-Preserving Ablation:**
   - Compares `Uniform INT4` and `Uniform INT3` against `LEX-PureSparseDown10` (naive top-10% BF16 zero-pruning on `down_proj`), `LEX-TopoRoute(<4b)`, `LEX-DownRoute(<4.1b)`, `LEX-TopoRoute(<3.6b)`, and the inverted control `LEX-InvertCtrl(<4.1b)` (which protects `attn` while crushing `down_proj` to `INT3`).

### CLI Flags

- `--scale 36` (default, backward-compatible): `18` bidirectional pairs (`36` probes across `5` domains).
- `--scale 210`: `105` bidirectional pairs (`210` probes across `8` domains: Geography, Chemistry, Physics, Literature, Computing, Biology, Astronomy, History/Math; `1` probe = `0.48 pp`). Every target word is pre-verified as a single token for the loaded tokenizer before scoring.
- `--no-sae`: Disables JumpReLU SAE loading so non-Gemma architectures (`LlamaForCausalLM` via `model.layers`) run cleanly using residual-stream cosine routing topology.
- `--layer -1` (default): Automatically probes `2/3` depth (`layer 12` on 18-layer Gemma-3-270M, `layer 14` on 22-layer TinyLlama-1.1B, `layer 22` on 34-layer Gemma-3-4B).

### Reproducing Locally (Apple M1 MPS)

```sh
# 210-probe Gemma-3-270M + Gemma Scope 2 JumpReLU SAE
/usr/bin/python3 experiments/quant_topology/quant_topology_probe.py \
  --model unsloth/gemma-3-270m --scale 210 \
  --out-json experiments/quant_topology/results_gemma3_270m_scale210_m1.json

# 210-probe Llama-architecture family (--no-sae residual cosine mode)
/usr/bin/python3 experiments/quant_topology/quant_topology_probe.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --scale 210 --no-sae \
  --out-json experiments/quant_topology/results_tinyllama_1b_scale210_m1.json
```

> **Note on Model Family Selection:** Local cache verification showed `unsloth/Llama-3.2-1B-Instruct` contained only `tokenizer.json` without `model.safetensors`, whereas `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`LlamaForCausalLM`, `1.10B` parameters, `22` layers) is cached in full BF16 weights on disk and was therefore used for the zero-download Llama-architecture benchmark.

---

## Verified 210-Probe Cross-Family Results (Apple M1 MPS)

Both runs verified **`210/210` (`100.0%`)** single-token target mappings for their respective tokenizers before scoring.

### 1. Experiment 1 — BF16 Routing Topology (`210` Probes)

| Model (`arch`, `params`, `layer`) | Mode | Fwd / Rev Top-1 | Fwd / Rev Prob (`|ΔlogP|`) | Resid Cos (Shared Syn / Fwd-Rev / Same-Dom / Cross-Dom) | SAE Jaccard (Shared Syn / Fwd-Rev / Same-Dom / Cross-Dom) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `unsloth/gemma-3-270m` (`Gemma3ForCausalLM`, `268.1M`, L12) | SAE (`L0=71.6/60`) | `36.2% / 40.0%` | `0.196 / 0.285` (`2.06`) | `0.8429 / 0.9073 / 0.8656 / 0.8295` | `0.2607 / 0.1947 / 0.1454 / 0.0771` |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`LlamaForCausalLM`, `1.10B`, L14) | `--no-sae` | `56.2% / 49.5%` | `0.368 / 0.342` (`1.92`) | `0.9745 / 0.4615 / 0.5436 / 0.4225` | `n/a` |

On `TinyLlama-1.1B`, shared grammatical templates exhibit `0.9745` residual cosine similarity, while reversing a fact drops cosine similarity to `0.4615` and cross-domain facts drop to `0.4225`. On `gemma-3-270m`, raw residual vectors stay more isotropic (`0.83-0.91`), while the JumpReLU SAE disentangles shared syntax (`0.2607` Jaccard) from cross-domain factual links (`0.0771` Jaccard, `3.38x` separation).

### 2. Experiment 2 — Shannon vs. Semantic Bifurcation (`210` Probes)

**`unsloth/gemma-3-270m` ([`results_gemma3_270m_scale210_m1.json`](results_gemma3_270m_scale210_m1.json)):**

| Regime | EffBits | Prose PPL | `H_tok(b)` | Fact Top-1 | Fact Top-5 | Tgt Prob | `H_sem(b)` | Res Cos | SAE Cos | SAE Jac50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` | `16.000` | `292.23` | `5.668` | `38.1%` | `63.3%` | `0.241` | `3.336` | `1.0000` | `1.0000` | `1.0000` |
| `INT8` | `8.125` | `290.71` | `5.698` | `37.6%` | `63.3%` | `0.240` | `3.344` | `0.9998` | `0.9947` | `0.9419` |
| `INT4` | `4.125` | `466.33` | `6.597` | `21.9%` | `43.3%` | `0.123` | `3.766` | `0.9754` | `0.8412` | `0.4752` |
| `INT3` | `3.125` | `240002.78` | `5.616` | `0.5%` | `1.4%` | `0.004` | `3.721` | `0.8724` | `0.4499` | `0.1630` |
| `INT3+SW(0.1%)` | `3.133` | `237432.31` | `5.613` | `0.5%` | `1.9%` | `0.003` | `3.732` | `0.8727` | `0.4483` | `0.1610` |
| `INT2` | `2.125` | `1.99e12` | `3.375` | `0.0%` | `0.0%` | `0.000` | `2.808` | `0.3637` | `0.0801` | `0.0406` |
| `INT2+SW(0.1%)` | `2.133` | `8.88e11` | `3.329` | `0.0%` | `0.0%` | `0.000` | `2.873` | `0.3690` | `0.0771` | `0.0368` |

**`TinyLlama/TinyLlama-1.1B-Chat-v1.0` ([`results_tinyllama_1b_scale210_m1.json`](results_tinyllama_1b_scale210_m1.json)):**

| Regime | EffBits | Prose PPL | `H_tok(b)` | Fact Top-1 | Fact Top-5 | Tgt Prob | `H_sem(b)` | Res Cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` | `16.000` | `51.50` | `4.681` | `52.9%` | `74.3%` | `0.355` | `2.923` | `1.0000` |
| `INT8` | `8.125` | `51.60` | `4.679` | `52.9%` | `73.3%` | `0.356` | `2.919` | `0.9998` |
| `INT4` | `4.125` | `54.90` | `4.913` | `48.6%` | `73.3%` | `0.308` | `3.123` | `0.9536` |
| `INT3` | `3.125` | `114.64` | `6.419` | `30.5%` | `56.2%` | `0.142` | `3.604` | `0.7856` |
| `INT3+SW(0.1%)` | `3.133` | `114.99` | `6.461` | `31.4%` | `56.2%` | `0.143` | `3.591` | `0.7841` |
| `INT2` | `2.125` | `347916.56` | `11.670` | `0.0%` | `0.0%` | `0.000` | `2.113` | `0.0293` |
| `INT2+SW(0.1%)` | `2.133` | `270587.12` | `11.936` | `0.0%` | `0.0%` | `0.000` | `2.085` | `0.0185` |

### 3. Experiment 3 — Equal-Bit-Budget Ablation (`210` Probes)

| Policy | Gemma-3-270M (`EffBits` / `PPL` / `Top-1` / `Top-5` / `SAE Jac50`) | TinyLlama-1.1B (`EffBits` / `PPL` / `Top-1` / `Top-5` / `Res Cos`) |
| :--- | :---: | :---: |
| `Uniform INT4` | `4.125` / `466.33` / `21.9%` / `43.3%` / `0.4752` | `4.125` / `54.90` / `48.6%` / `73.3%` / `0.9536` |
| `Uniform INT3` | `3.125` / `240002.78` / `0.5%` / `1.4%` / `0.1630` | `3.125` / `114.64` / `30.5%` / `56.2%` / `0.7856` |
| `LEX-PureSparseDown10` | `3.907` / `6.24e10` / `0.0%` / `0.0%` / `0.0366` | `3.883` / `3790.83` / `0.5%` / `1.4%` / `0.4977` |
| `LEX-TopoRoute(<4b)` | `3.944` / `4794.88` / `4.3%` / `15.2%` / `0.2676` | `4.036` / `68.76` / `44.8%` / `67.6%` / `0.8929` |
| `LEX-DownRoute(<4.1b)` | `4.003` / `2140.38` / **`16.7%`** / `31.4%` / `0.2972` | `3.989` / `63.05` / **`48.1%`** / `68.1%` / `0.9230` |
| `LEX-TopoRoute(<3.6b)` | `3.473` / `14622.07` / `2.4%` / `9.5%` / `0.2016` | `3.513` / `88.67` / **`33.8%`** / `61.4%` / `0.8254` |
| `LEX-InvertCtrl(<4.1b)` | `4.090` / `2628.09` / `9.0%` / `25.2%` / `0.3171` | `4.133` / `65.34` / `45.7%` / `66.2%` / `0.9246` |

**Honest Cross-Scale Takeaways:**
- **`down_proj` vs. `attn` asymmetry holds across both model families:** At matched `~4.0 b/p`, protecting `down_proj` (`LEX-DownRoute`) outperforms the inverted attention-heavy control (`LEX-InvertCtrl`) by **`+7.7 pp`** on Gemma-3-270M (`16.7%` vs `9.0%` at `4.003` vs `4.090 b/p`) and **`+2.4 pp`** on TinyLlama-1.1B (`48.1%` vs `45.7%` at `3.989` vs `4.133 b/p`), consistent with the 36-probe `4.30B` Colab run ([`results_gemma3_4b_colab.json`](results_gemma3_4b_colab.json): `63.9%` vs `55.6%`).
- **Model-capacity sensitivity at `268M`:** In the tiny `268M` model, dropping `mlp_in` (`gate_proj`/`up_proj`) to `INT3` still degrades absolute recall relative to `Uniform INT4` (`16.7%` vs `21.9%`), whereas on `TinyLlama-1.1B` `LEX-DownRoute` (`3.989 b/p`) matches `Uniform INT4` (`48.1%` vs `48.6%` at `4.125 b/p`) and on `Gemma-3-4.30B` (`4.092 b/p`) `LEX-TopoRoute(<4b)` surpasses `Uniform INT4` (`66.7%` vs `63.9%`).
- **Sub-4-bit uplift & naive pruning failure:** Across every model (`270M`, `1.10B`, `4.30B`), `LEX-TopoRoute(<3.6b)` consistently lifts `Fact Top-1` over `Uniform INT3` (`0.5% -> 2.4%`, `30.5% -> 33.8%`, `44.4% -> 58.3%`), while naive zero-pruning (`LEX-PureSparseDown10`) collapses (`0.0%-0.5%`).

## Legacy 36-Probe Runs

- [`results_gemma3_270m_m1.json`](results_gemma3_270m_m1.json) — Apple M1 MPS, `36` probes (`--scale 36`).
- [`results_gemma3_4b_colab.json`](results_gemma3_4b_colab.json) — CUDA (`4.30B`), `36` probes (`--scale 36`).
