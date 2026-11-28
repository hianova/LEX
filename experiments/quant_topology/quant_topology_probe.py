#!/usr/bin/env python3
"""
Empirical verification of:
  1. Unidirectional / sparse non-shared semantic routing vs shared syntactic routing
     via Google Gemma Scope 2 JumpReLU SAEs.
  2. Divergence (bifurcation) between continuous Shannon metrics (Token Perplexity /
     Token Entropy) and discrete Semantic Topology metrics (Factual Recall, Semantic
     Entropy, Routing Asymmetry, and SAE Circuit Support Jaccard) under RTN quantization
     (INT8 -> INT4 -> INT3 -> INT2) vs Super-Weight topology preservation (+SW 0.1%).
"""

import argparse
import gc
import json
import math
import os
import re
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


PROSE_CORPUS = (
    "Modern digital computation relies on layered abstractions separating physical voltage "
    "thresholds from logical state transitions. In information theory, Claude Shannon "
    "formalized syntactic channel capacity using probability distributions over discrete "
    "symbols, measuring average surprise in bits per token. However, natural language embeds "
    "relational facts across sparse, directional associative links rather than uniform lookup "
    "tables. When a country maps to its capital city, or when an element maps to its atomic "
    "symbol, reversing the query often traces an entirely distinct neural pathway inside deep "
    "autoregressive transformers. Empirical circuit tracing with sparse autoencoders demonstrates "
    "that grammatical templates share low-rank subspaces across sentences, while fine-grained "
    "entity bindings occupy isolated residual features and sensitive amplifier weights. Uniform "
    "low-bit weight quantization minimizes Euclidean matrix distortion on average, yet slight "
    "perturbations near high-leverage bottleneck projections can leave overall prose perplexity "
    "deceptively calm while collapsing discrete factual retrieval and inducing hallucinations."
)


# 18 verifiable single-token factual pairs (forward + reverse) across 5 domains.
# Domains are marked so Experiment 1 can separate cross-domain vs same-domain vs reverse pairs.
FACT_PAIRS = [
    ("Geography", "The capital city of France is", "Paris", "Paris is the capital city of", "France"),
    ("Geography", "The capital city of Japan is", "Tokyo", "Tokyo is the capital city of", "Japan"),
    ("Geography", "The capital city of Germany is", "Berlin", "Berlin is the capital city of", "Germany"),
    ("Geography", "The capital city of Italy is", "Rome", "Rome is the capital city of", "Italy"),
    ("Geography", "The capital city of Egypt is", "Cairo", "Cairo is the capital city of", "Egypt"),
    ("Chemistry", "The chemical symbol for gold is", "Au", "Au is the chemical symbol for", "gold"),
    ("Chemistry", "The chemical symbol for iron is", "Fe", "Fe is the chemical symbol for", "iron"),
    ("Chemistry", "The chemical symbol for silver is", "Ag", "Ag is the chemical symbol for", "silver"),
    ("Chemistry", "The chemical symbol for sodium is", "Na", "Na is the chemical symbol for", "sodium"),
    ("Physics", "Albert Einstein formulated the theory of", "relativity", "The theory of relativity was formulated by", "Albert"),
    ("Physics", "Isaac Newton formulated the laws of", "motion", "The laws of universal gravitation were formulated by", "Isaac"),
    ("Physics", "The SI unit of electrical resistance is the", "ohm", "Named after Georg Ohm, electrical resistance is measured in", "ohms"),
    ("Literature", "The author of Hamlet and Macbeth was William", "Shakespeare", "William Shakespeare wrote the tragedy", "Hamlet"),
    ("Literature", "The novel 1984 was written by George", "Orwell", "George Orwell wrote the dystopian novel", "1984"),
    ("Literature", "The Odyssey was composed by the ancient Greek poet", "Homer", "Homer composed the epic poem The", "Odyssey"),
    ("Computing", "The Linux operating system kernel was created by Linus", "Torvalds", "Linus Torvalds created the kernel called", "Linux"),
    ("Computing", "The Python programming language was created by Guido van", "Rossum", "Guido van Rossum created the programming language", "Python"),
    ("Computing", "World Wide Web HTTP protocols were invented by Tim", "Berners", "Tim Berners-Lee invented the World Wide", "Web"),
]

SHARED_SYNTAX_TEMPLATES = [
    ("SyntaxCap", "The capital city of Canada is"),
    ("SyntaxCap", "The capital city of Brazil is"),
    ("SyntaxCap", "The capital city of Spain is"),
    ("SyntaxChem", "The chemical symbol for copper is"),
    ("SyntaxChem", "The chemical symbol for carbon is"),
    ("SyntaxChem", "The chemical symbol for oxygen is"),
]


def pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(model_id: str, device: torch.device):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cfg = AutoConfig.from_pretrained(model_id)
    dtype = torch.bfloat16
    local_dir = snapshot_download(model_id)

    arch_names = cfg.architectures or []
    if "Gemma3ForConditionalGeneration" in arch_names and AutoModelForImageTextToText is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            local_dir, torch_dtype=dtype, low_cpu_mem_usage=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            local_dir, torch_dtype=dtype, low_cpu_mem_usage=True
        )
    model.eval()
    model.to(device)
    return model, tok, local_dir, dtype


def get_text_layers(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            return "model.language_model.layers", m.language_model.layers
        if hasattr(m, "layers"):
            return "model.layers", m.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return "language_model.model.layers", model.language_model.model.layers
    raise RuntimeError("Could not locate Gemma3 text transformer layers")


class JumpReLUSAE:
    def __init__(self, repo_id: str, filename: str, device: torch.device):
        path = hf_hub_download(repo_id, filename)
        cfg_file = filename.rsplit("/", 1)[0] + "/config.json"
        try:
            cfg_path = hf_hub_download(repo_id, cfg_file)
            with open(cfg_path, "r") as f:
                self.config = json.load(f)
        except Exception:
            self.config = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            self.w_enc = f.get_tensor("w_enc").to(device=device, dtype=torch.float32)
            self.b_enc = f.get_tensor("b_enc").to(device=device, dtype=torch.float32)
            self.threshold = f.get_tensor("threshold").to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def encode(self, resid: torch.Tensor) -> torch.Tensor:
        x = resid.to(dtype=torch.float32)
        pre = x @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold).to(dtype=torch.float32)


class WeightRestorer:
    """Backs up BF16 weights on CPU RAM for <=1.5B models, or reloads from local safetensors for >=1.5B."""

    def __init__(self, model: nn.Module, local_dir: str, prefix_filter: str):
        self.target_params: List[Tuple[str, nn.Parameter]] = []
        for name, param in model.named_parameters():
            if not name.endswith(".weight"):
                continue
            if "vision_tower" in name or "multi_modal_projector" in name:
                continue
            if not any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                continue
            self.target_params.append((name, param))

        total_params = sum(p.numel() for _, p in model.named_parameters())
        self.use_ram = total_params <= 1_500_000_000
        self.ram_backup: Dict[str, torch.Tensor] = {}
        self.disk_map: Dict[str, Tuple[str, str]] = {}

        if self.use_ram:
            for name, param in self.target_params:
                self.ram_backup[name] = param.detach().cpu().clone()
        else:
            index_path = os.path.join(local_dir, "model.safetensors.index.json")
            if os.path.isfile(index_path):
                with open(index_path, "r") as f:
                    idx = json.load(f)
                wmap = idx.get("weight_map", {})
                # Map canonical suffix "layers.N...." so Gemma3ForConditionalGeneration remapping never misses
                suffix_to_key = {}
                for k in wmap:
                    if "vision_tower" in k or "multi_modal_projector" in k:
                        continue
                    pos = k.find("layers.")
                    if pos >= 0:
                        suffix_to_key[k[pos:]] = k
                for name, _ in self.target_params:
                    if name in wmap:
                        self.disk_map[name] = (os.path.join(local_dir, wmap[name]), name)
                    else:
                        pos = name.find("layers.")
                        if pos >= 0 and name[pos:] in suffix_to_key:
                            rk = suffix_to_key[name[pos:]]
                            self.disk_map[name] = (os.path.join(local_dir, wmap[rk]), rk)
                        else:
                            raise KeyError(f"Weight {name} not found in safetensors index")
            else:
                single = os.path.join(local_dir, "model.safetensors")
                for name, _ in self.target_params:
                    self.disk_map[name] = (single, name)

        self.mode = "ram" if self.use_ram else "safetensors_disk"
        self.layer_prefix = prefix_filter
        self.num_layers = 0
        attn_elems = 0
        total_elems = 0
        for name, p in self.target_params:
            m = re.search(r"layers\.(\d+)\.", name)
            if m:
                self.num_layers = max(self.num_layers, int(m.group(1)) + 1)
            n = p.numel()
            total_elems += n
            if "down_proj" not in name and "gate_proj" not in name and "up_proj" not in name:
                attn_elems += n
        self.attn_frac = (attn_elems / total_elems) if total_elems > 0 else 0.2

    @torch.no_grad()
    def restore_and_quantize(self, bits: Optional[int], group_size: int = 128, keep_sw_frac: float = 0.0):
        def _uniform(_l: int, _nl: int, comp: str):
            if bits is None:
                return ("bf16", 16, 0.0)
            return ("rtn", bits, keep_sw_frac if comp == "down" else 0.0)

        return self.restore_and_apply_policy(_uniform, group_size=group_size)

    @torch.no_grad()
    def restore_and_apply_policy(
        self,
        policy_fn: Callable[[int, int, str], Tuple[str, int, float]],
        group_size: int = 128,
    ) -> float:
        handles: Dict[str, object] = {}
        total_elems = 0
        total_bits = 0.0
        try:
            for name, param in self.target_params:
                if self.use_ram:
                    orig_cpu = self.ram_backup[name]
                    w = orig_cpu.to(device=param.device, dtype=param.dtype)
                else:
                    shard, key = self.disk_map[name]
                    if shard not in handles:
                        handles[shard] = safe_open(shard, framework="pt", device="cpu")
                    w = handles[shard].get_tensor(key).to(device=param.device, dtype=param.dtype)

                m = re.search(r"layers\.(\d+)\.", name)
                lidx = int(m.group(1)) if m else 0
                if "down_proj" in name:
                    comp = "down"
                elif "gate_proj" in name or "up_proj" in name:
                    comp = "mlp_in"
                else:
                    comp = "attn"

                mode, bits, sw_frac = policy_fn(lidx, self.num_layers, comp)
                if mode == "bf16":
                    b_per_p = 16.0
                elif mode == "sparse_only":
                    w = quantize_pure_sparse_bf16(w, keep_frac=sw_frac)
                    b_per_p = sw_frac * 32.0  # 16b BF16 value + 16b sparse index
                else:
                    w = quantize_group_rtn(w, bits=bits, group_size=group_size, keep_sw_frac=sw_frac)
                    b_per_p = float(bits) + (16.0 / float(group_size)) + (sw_frac * 32.0)

                n = w.numel()
                total_elems += n
                total_bits += float(n) * b_per_p
                param.data.copy_(w)
        finally:
            handles.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        return (total_bits / total_elems) if total_elems > 0 else 16.0


@torch.no_grad()
def quantize_pure_sparse_bf16(w: torch.Tensor, keep_frac: float) -> torch.Tensor:
    """Keep only top `keep_frac` magnitude weights in exact BF16 and zero the rest (no RTN)."""
    if keep_frac >= 1.0:
        return w
    if keep_frac <= 0.0:
        return torch.zeros_like(w)
    wf = w.to(torch.float32)
    flat_abs = wf.abs().reshape(-1)
    k = max(1, int(flat_abs.numel() * keep_frac))
    if k >= flat_abs.numel():
        return w
    thresh = torch.kthvalue(flat_abs.cpu(), flat_abs.numel() - k + 1).values.to(wf.device)
    out = torch.where(wf.abs() >= thresh, wf, torch.zeros_like(wf))
    return out.to(w.dtype)


@torch.no_grad()
def quantize_group_rtn(w: torch.Tensor, bits: int, group_size: int = 128, keep_sw_frac: float = 0.0) -> torch.Tensor:
    """Symmetric per-group RTN quantization with optional exact BF16 Super-Weight preservation."""
    orig_dtype = w.dtype
    orig_shape = w.shape
    wf = w.to(torch.float32)

    sw_mask = None
    sw_vals = None
    if keep_sw_frac > 0.0:
        flat_abs = wf.abs().reshape(-1)
        k = max(1, int(flat_abs.numel() * keep_sw_frac))
        if k < flat_abs.numel():
            thresh = torch.kthvalue(flat_abs.cpu(), flat_abs.numel() - k + 1).values.to(wf.device)
            sw_mask = wf.abs() >= thresh
            sw_vals = wf[sw_mask].clone()

    flat = wf.reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    groups = flat.view(-1, group_size)

    qmax = float((1 << (bits - 1)) - 1)
    max_abs = groups.abs().amax(dim=1, keepdim=True)
    scale = (max_abs / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round(groups / scale), -qmax, qmax)
    dq = (q * scale).reshape(-1)[: wf.numel()].view(orig_shape)

    if sw_mask is not None and sw_vals is not None:
        dq[sw_mask] = sw_vals
    return dq.to(orig_dtype)


def resolve_target_token_ids(tok, target_word: str) -> List[int]:
    """Build equivalence class of token IDs matching normalized target surface (space/case variants)."""
    t_norm = target_word.strip().lower()
    variants = [f" {target_word}", target_word, f" {t_norm}", f" {t_norm.capitalize()}"]
    ids = set()
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) >= 1:
            ids.add(enc[0])
    return sorted(ids)


@torch.no_grad()
def evaluate_prose_shannon(model, tok, device: torch.device) -> Tuple[float, float]:
    enc = tok(PROSE_CORPUS, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0, :-1].to(torch.float32)
    targets = input_ids[0, 1:]

    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    nll_nats = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).mean()
    ppl = float(torch.exp(nll_nats).item())
    # Token-level Shannon entropy in bits averaged across prose positions
    tok_ent_bits = -(probs * (log_probs / math.log(2.0))).sum(dim=-1).mean()
    return ppl, float(tok_ent_bits.item())


@torch.no_grad()
def evaluate_prompts_and_sae(
    model,
    tok,
    target_layer_mod: nn.Module,
    sae: JumpReLUSAE,
    device: torch.device,
    prompts: List[str],
    expected_targets: Optional[List[str]] = None,
) -> Tuple[List[torch.Tensor], List[dict]]:
    captured: List[torch.Tensor] = []

    def hook_fn(_mod, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[:, -1, :].detach())

    handle = target_layer_mod.register_forward_hook(hook_fn)
    sae_vecs: List[torch.Tensor] = []
    probe_stats: List[dict] = []

    try:
        for i, prompt in enumerate(prompts):
            captured.clear()
            enc = tok(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0, -1].to(torch.float32)
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)

            resid = captured[0][0]
            sae_f = sae.encode(resid).detach().cpu()
            sae_vecs.append(sae_f)

            if expected_targets is not None:
                exp_str = expected_targets[i]
                exp_norm = exp_str.strip().lower()
                target_ids = resolve_target_token_ids(tok, exp_str)

                top5_vals, top5_idx = torch.topk(probs, k=64)
                clusters: Dict[str, float] = {}
                top1_surf = tok.decode([int(top5_idx[0].item())]).strip().lower()
                top5_surfs = [tok.decode([int(idx.item())]).strip().lower() for idx in top5_idx[:5]]

                for val, idx in zip(top5_vals.tolist(), top5_idx.tolist()):
                    surf = tok.decode([int(idx)]).strip().lower()
                    if not surf:
                        surf = f"<id:{idx}>"
                    clusters[surf] = clusters.get(surf, 0.0) + val

                rem = max(0.0, 1.0 - sum(clusters.values()))
                if rem > 1e-12:
                    clusters["<tail>"] = rem

                h_sem_bits = 0.0
                for p in clusters.values():
                    if p > 1e-12:
                        h_sem_bits -= p * math.log2(p)

                target_prob = sum(float(probs[tid].item()) for tid in target_ids)
                # Also allow exact normalized top-64 cluster mass if tokenizer splits differently
                target_prob = max(target_prob, clusters.get(exp_norm, 0.0))

                # Semantic margin: best logP of target class minus best non-target logP
                best_tgt_lp = max(float(log_probs[tid].item()) for tid in target_ids)
                mask_non = torch.ones_like(log_probs, dtype=torch.bool)
                for tid in target_ids:
                    mask_non[tid] = False
                best_rival_lp = float(log_probs[mask_non].max().item())

                probe_stats.append(
                    {
                        "top1_ok": int(top1_surf == exp_norm),
                        "top5_ok": int(exp_norm in top5_surfs),
                        "target_prob": target_prob,
                        "margin_logit": best_tgt_lp - best_rival_lp,
                        "sem_entropy_bits": h_sem_bits,
                        "best_tgt_logp": best_tgt_lp,
                    }
                )
    finally:
        handle.remove()

    return sae_vecs, probe_stats


def jaccard_set(a: torch.Tensor, b: torch.Tensor, top_k: Optional[int] = None) -> float:
    if top_k is not None:
        idx_a = set(torch.topk(a, k=min(top_k, a.numel())).indices.tolist()) if (a > 0).any() else set()
        idx_b = set(torch.topk(b, k=min(top_k, b.numel())).indices.tolist()) if (b > 0).any() else set()
        # Keep only actually active features (> 0)
        idx_a = {idx for idx in idx_a if a[idx].item() > 0.0}
        idx_b = {idx for idx in idx_b if b[idx].item() > 0.0}
    else:
        idx_a = set(torch.nonzero(a > 0, as_tuple=False).reshape(-1).tolist())
        idx_b = set(torch.nonzero(b > 0, as_tuple=False).reshape(-1).tolist())
    if not idx_a and not idx_b:
        return 1.0
    union = len(idx_a | idx_b)
    return (len(idx_a & idx_b) / union) if union > 0 else 0.0


def cosine_vec(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.norm(a).item())
    nb = float(torch.norm(b).item())
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def evaluate_regime(
    model,
    tok,
    target_layer_mod: nn.Module,
    sae: JumpReLUSAE,
    device: torch.device,
    all_prompts: List[str],
    all_targets: List[str],
    base_sae_vecs: List[torch.Tensor],
) -> dict:
    ppl, h_tok = evaluate_prose_shannon(model, tok, device)
    q_sae_vecs, q_stats = evaluate_prompts_and_sae(
        model, tok, target_layer_mod, sae, device, all_prompts, all_targets
    )
    n_tot = len(q_stats)
    top1_acc = sum(s["top1_ok"] for s in q_stats) / n_tot
    top5_acc = sum(s["top5_ok"] for s in q_stats) / n_tot
    mean_tprob = sum(s["target_prob"] for s in q_stats) / n_tot
    mean_hsem = sum(s["sem_entropy_bits"] for s in q_stats) / n_tot
    mean_margin = sum(s["margin_logit"] for s in q_stats) / n_tot
    cos_list = [cosine_vec(base_sae_vecs[i], q_sae_vecs[i]) for i in range(n_tot)]
    jac50_list = [jaccard_set(base_sae_vecs[i], q_sae_vecs[i], top_k=50) for i in range(n_tot)]
    return {
        "prose_ppl": ppl,
        "prose_tok_entropy_bits": h_tok,
        "fact_top1_acc": top1_acc,
        "fact_top5_acc": top5_acc,
        "mean_target_prob": mean_tprob,
        "mean_sem_entropy_bits": mean_hsem,
        "mean_margin_logit": mean_margin,
        "sae_cosine_vs_bf16": sum(cos_list) / n_tot,
        "sae_top50_jaccard_vs_bf16": sum(jac50_list) / n_tot,
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    device = pick_device(args.device)
    t_start = time.time()
    print(f"[INFO] Loading model={args.model} on device={device} ...", flush=True)
    model, tok, local_dir, dtype = load_model_and_tokenizer(args.model, device)
    prefix, layers = get_text_layers(model)
    layer_idx = args.layer if args.layer >= 0 else (len(layers) // 2)
    target_layer_mod = layers[layer_idx]
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[INFO] Loaded params={total_params/1e6:.1f}M, layers={len(layers)}, probed_layer={layer_idx} ({prefix}), dtype={dtype}",
        flush=True,
    )

    print(f"[INFO] Loading JumpReLU SAE={args.sae_repo}/{args.sae_file} ...", flush=True)
    sae = JumpReLUSAE(args.sae_repo, args.sae_file, device=device)
    restorer = WeightRestorer(model, local_dir, prefix)
    print(f"[INFO] WeightRestorer mode={restorer.mode}, quantizable_tensors={len(restorer.target_params)}", flush=True)

    # Prepare prompt sets
    all_prompts: List[str] = []
    all_targets: List[str] = []
    all_domains: List[str] = []
    for dom, fp, ft, rp, rt in FACT_PAIRS:
        all_prompts.append(fp)
        all_targets.append(ft)
        all_domains.append(dom)
    for dom, fp, ft, rp, rt in FACT_PAIRS:
        all_prompts.append(rp)
        all_targets.append(rt)
        all_domains.append(dom)

    n_facts = len(FACT_PAIRS)
    syn_prompts = [p for _, p in SHARED_SYNTAX_TEMPLATES]
    syn_domains = [d for d, _ in SHARED_SYNTAX_TEMPLATES]

    # ------------------------------------------------------------------
    # Experiment 1: Unidirectional Routing & SAE Feature Topology (BF16)
    # ------------------------------------------------------------------
    base_sae_vecs, base_stats = evaluate_prompts_and_sae(
        model, tok, target_layer_mod, sae, device, all_prompts, all_targets
    )
    syn_sae_vecs, _ = evaluate_prompts_and_sae(
        model, tok, target_layer_mod, sae, device, syn_prompts, None
    )

    l0_list = [int((v > 0).sum().item()) for v in base_sae_vecs]
    mean_l0 = sum(l0_list) / len(l0_list)

    fwd_probs = [s["target_prob"] for s in base_stats[:n_facts]]
    rev_probs = [s["target_prob"] for s in base_stats[n_facts:]]
    fwd_top1 = sum(s["top1_ok"] for s in base_stats[:n_facts]) / n_facts
    rev_top1 = sum(s["top1_ok"] for s in base_stats[n_facts:]) / n_facts
    abs_logp_gaps = [
        abs(base_stats[i]["best_tgt_logp"] - base_stats[i + n_facts]["best_tgt_logp"])
        for i in range(n_facts)
    ]

    # 1a. Same factual pair, forward vs reverse SAE support Jaccard
    fwd_rev_jacc = [jaccard_set(base_sae_vecs[i], base_sae_vecs[i + n_facts]) for i in range(n_facts)]

    # 1b. Cross-domain unrelated factual links SAE support Jaccard (forward prompts only)
    cross_dom_jacc = []
    same_dom_jacc = []
    for i in range(n_facts):
        for j in range(i + 1, n_facts):
            jc = jaccard_set(base_sae_vecs[i], base_sae_vecs[j])
            if all_domains[i] == all_domains[j]:
                same_dom_jacc.append(jc)
            else:
                cross_dom_jacc.append(jc)

    # 1c. Same syntax template / different entities SAE support Jaccard
    same_syn_jacc = []
    for i in range(len(syn_sae_vecs)):
        for j in range(i + 1, len(syn_sae_vecs)):
            if syn_domains[i] == syn_domains[j]:
                same_syn_jacc.append(jaccard_set(syn_sae_vecs[i], syn_sae_vecs[j]))

    exp1 = {
        "sae_mean_l0": mean_l0,
        "sae_config_l0": sae.config.get("l0"),
        "fwd_top1_acc": fwd_top1,
        "rev_top1_acc": rev_top1,
        "mean_fwd_prob": sum(fwd_probs) / n_facts,
        "mean_rev_prob": sum(rev_probs) / n_facts,
        "mean_abs_logp_asymmetry": sum(abs_logp_gaps) / n_facts,
        "same_syntax_diff_entity_jaccard": sum(same_syn_jacc) / max(1, len(same_syn_jacc)),
        "fwd_vs_rev_same_fact_jaccard": sum(fwd_rev_jacc) / max(1, len(fwd_rev_jacc)),
        "same_domain_diff_fact_jaccard": sum(same_dom_jacc) / max(1, len(same_dom_jacc)),
        "cross_domain_factual_jaccard": sum(cross_dom_jacc) / max(1, len(cross_dom_jacc)),
    }

    print("\n=== EXPERIMENT 1: Semantic Routing Topology (BF16 + Gemma Scope 2 JumpReLU SAE) ===")
    print(f"  SAE Active L0 (obs / cfg):       {exp1['sae_mean_l0']:.1f} / {exp1['sae_config_l0']}")
    print(f"  Forward vs Reverse Top-1 Acc:    {100*exp1['fwd_top1_acc']:.1f}% vs {100*exp1['rev_top1_acc']:.1f}%")
    print(f"  Forward vs Reverse Mean Prob:    {exp1['mean_fwd_prob']:.3f} vs {exp1['mean_rev_prob']:.3f} (|ΔlogP|={exp1['mean_abs_logp_asymmetry']:.2f})")
    print(f"  SAE Jaccard (Shared Syntax):     {exp1['same_syntax_diff_entity_jaccard']:.4f}")
    print(f"  SAE Jaccard (Same Fact Fwd/Rev): {exp1['fwd_vs_rev_same_fact_jaccard']:.4f}")
    print(f"  SAE Jaccard (Same Domain Facts): {exp1['same_domain_diff_fact_jaccard']:.4f}")
    print(f"  SAE Jaccard (Cross-Domain Links):{exp1['cross_domain_factual_jaccard']:.4f}")

    # ------------------------------------------------------------------
    # Experiment 2: Shannon PPL vs Semantic Topology Across Quantization
    # ------------------------------------------------------------------
    regimes = [
        ("BF16", None, 0.0),
        ("INT8", 8, 0.0),
        ("INT4", 4, 0.0),
        ("INT3", 3, 0.0),
        ("INT3+SW(0.1%)", 3, 0.001),
        ("INT2", 2, 0.0),
        ("INT2+SW(0.1%)", 2, 0.001),
    ]

    exp2_rows = []
    print("\n=== EXPERIMENT 2: Shannon Entropy vs Semantic Topology Under Quantization ===")
    header = (
        f"{'Regime':<14} | {'Prose PPL':>9} | {'H_tok(b)':>8} | "
        f"{'Fact Top1':>9} | {'Fact Top5':>9} | {'Tgt Prob':>8} | "
        f"{'H_sem(b)':>8} | {'SAE Cos':>7} | {'SAE Jac50':>9}"
    )
    print(header)
    print("-" * len(header))

    for idx, (label, bits, sw_frac) in enumerate(regimes):
        eff_bits = 16.0 if idx == 0 else restorer.restore_and_quantize(
            bits=bits, group_size=128, keep_sw_frac=sw_frac
        )
        m = evaluate_regime(model, tok, target_layer_mod, sae, device, all_prompts, all_targets, base_sae_vecs)
        row = {
            "regime": label,
            "bits": bits if bits is not None else 16,
            "eff_bits_per_param": eff_bits,
            "keep_sw_frac": sw_frac,
            **m,
        }
        exp2_rows.append(row)
        print(
            f"{label:<14} | {m['prose_ppl']:9.2f} | {m['prose_tok_entropy_bits']:8.3f} | "
            f"{100*m['fact_top1_acc']:8.1f}% | {100*m['fact_top5_acc']:8.1f}% | {m['mean_target_prob']:8.3f} | "
            f"{m['mean_sem_entropy_bits']:8.3f} | {m['sae_cosine_vs_bf16']:7.4f} | {m['sae_top50_jaccard_vs_bf16']:9.4f}"
        )

    # ------------------------------------------------------------------
    # Experiment 3: Equal-Bit-Budget Topology-Preserving Ablation (LEX Routing)
    # ------------------------------------------------------------------
    inv_attn_bits = 6 if restorer.attn_frac < 0.22 else 5

    def _pol_u4(_l: int, _nl: int, _c: str):
        return ("rtn", 4, 0.0)

    def _pol_u3(_l: int, _nl: int, _c: str):
        return ("rtn", 3, 0.0)

    def _pol_pure_sparse_down(_l: int, _nl: int, comp: str):
        if comp == "down":
            return ("sparse_only", 0, 0.10)
        return ("rtn", 4, 0.0)

    def _pol_topo_4b(lidx: int, nlayers: int, comp: str):
        if comp == "down":
            return ("rtn", 5, 0.015)
        if comp == "mlp_in":
            in_mid = (nlayers // 4) <= lidx < ((3 * nlayers) // 4)
            return ("rtn", 4 if in_mid else 3, 0.0)
        return ("rtn", 3, 0.0)

    def _pol_down_route(_l: int, _nl: int, comp: str):
        if comp == "down":
            return ("rtn", 5, 0.015)
        if comp == "attn":
            return ("rtn", 4, 0.0)
        return ("rtn", 3, 0.0)

    def _pol_topo_36b(_l: int, _nl: int, comp: str):
        if comp == "down":
            return ("rtn", 4, 0.015)
        return ("rtn", 3, 0.0)

    def _pol_invert_ctrl(lidx: int, nlayers: int, comp: str):
        if comp == "attn":
            return ("rtn", inv_attn_bits, 0.015)
        if comp == "mlp_in":
            in_mid = (nlayers // 4) <= lidx < ((3 * nlayers) // 4)
            return ("rtn", 4 if in_mid else 3, 0.0)
        return ("rtn", 3, 0.0)

    ablation_policies = [
        ("Uniform INT4", _pol_u4),
        ("Uniform INT3", _pol_u3),
        ("LEX-PureSparseDown10", _pol_pure_sparse_down),
        ("LEX-TopoRoute(<4b)", _pol_topo_4b),
        ("LEX-DownRoute(<4.1b)", _pol_down_route),
        ("LEX-TopoRoute(<3.6b)", _pol_topo_36b),
        ("LEX-InvertCtrl(<4.1b)", _pol_invert_ctrl),
    ]

    exp3_rows = []
    print("\n=== EXPERIMENT 3: Equal-Bit-Budget LEX Topology-Preserving Ablation ===")
    hdr3 = (
        f"{'Policy':<21} | {'EffBits':>7} | {'Prose PPL':>9} | {'H_tok(b)':>8} | "
        f"{'Fact Top1':>9} | {'Fact Top5':>9} | {'Tgt Prob':>8} | "
        f"{'H_sem(b)':>8} | {'SAE Cos':>7} | {'SAE Jac50':>9}"
    )
    print(hdr3)
    print("-" * len(hdr3))

    for label, pol_fn in ablation_policies:
        eff_bits = restorer.restore_and_apply_policy(pol_fn, group_size=128)
        m = evaluate_regime(model, tok, target_layer_mod, sae, device, all_prompts, all_targets, base_sae_vecs)
        row = {
            "policy": label,
            "eff_bits_per_param": eff_bits,
            **m,
        }
        exp3_rows.append(row)
        print(
            f"{label:<21} | {eff_bits:7.3f} | {m['prose_ppl']:9.2f} | {m['prose_tok_entropy_bits']:8.3f} | "
            f"{100*m['fact_top1_acc']:8.1f}% | {100*m['fact_top5_acc']:8.1f}% | {m['mean_target_prob']:8.3f} | "
            f"{m['mean_sem_entropy_bits']:8.3f} | {m['sae_cosine_vs_bf16']:7.4f} | {m['sae_top50_jaccard_vs_bf16']:9.4f}"
        )

    elapsed = time.time() - t_start
    result = {
        "model": args.model,
        "total_params": total_params,
        "sae_repo": args.sae_repo,
        "sae_file": args.sae_file,
        "probed_layer": layer_idx,
        "device": str(device),
        "elapsed_sec": elapsed,
        "experiment_1_routing_topology": exp1,
        "experiment_2_quantization_bifurcation": exp2_rows,
        "experiment_3_equal_bit_ablation": exp3_rows,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[INFO] Saved JSON results to {args.out_json} ({elapsed:.1f}s)", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--sae-repo", default="google/gemma-scope-2-270m-pt")
    p.add_argument("--sae-file", default="resid_post/layer_12_width_16k_l0_medium/params.safetensors")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-json", default="")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
