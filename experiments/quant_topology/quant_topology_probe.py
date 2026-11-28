#!/usr/bin/env python3
"""
Empirical verification of:
  1. Unidirectional / sparse non-shared semantic routing vs shared syntactic routing
     via Google Gemma Scope 2 JumpReLU SAEs and residual-stream cosine topology (--no-sae).
  2. Divergence (bifurcation) between continuous Shannon metrics (Token Perplexity /
     Token Entropy) and discrete Semantic Topology metrics (Factual Recall, Semantic
     Entropy, Routing Asymmetry, Residual Cosine, and SAE Circuit Support Jaccard) under
     RTN quantization (INT8 -> INT4 -> INT3 -> INT2) vs Super-Weight preservation (+SW 0.1%).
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


# 18 verifiable single-token factual pairs (forward + reverse = 36 probes) across 5 domains.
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

# 105 bidirectional factual pairs (210 single-token probes, 1 probe = 0.476 pp) across 8 domains.
# All 210 target words are verified single tokens across both Gemma-3 and Llama/TinyLlama tokenizers.
FACT_PAIRS_SCALE210 = [
    # Geography (15 pairs = 30 probes)
    ("Geography", "The capital city of France is", "Paris", "Paris is the capital city of", "France"),
    ("Geography", "The capital city of Japan is", "Tokyo", "Tokyo is the capital city of", "Japan"),
    ("Geography", "The capital city of Germany is", "Berlin", "Berlin is the capital city of", "Germany"),
    ("Geography", "The capital city of Italy is", "Rome", "Rome is the capital city of", "Italy"),
    ("Geography", "The capital city of Spain is", "Madrid", "Madrid is the capital city of", "Spain"),
    ("Geography", "The capital city of Russia is", "Moscow", "Moscow is the capital city of", "Russia"),
    ("Geography", "The capital city of England is", "London", "London is the capital city of", "England"),
    ("Geography", "The capital city of Austria is", "Vienna", "Vienna is the capital city of", "Austria"),
    ("Geography", "The capital city of Ireland is", "Dublin", "Dublin is the capital city of", "Ireland"),
    ("Geography", "The capital city of Sweden is", "Stockholm", "Stockholm is the capital city of", "Sweden"),
    ("Geography", "The capital city of the United States is", "Washington", "Washington is the capital city of", "America"),
    ("Geography", "The largest continent on Earth by area is", "Asia", "The continent containing China and India is", "Asia"),
    ("Geography", "The continent directly south of Europe across the Mediterranean is", "Africa", "The continent containing Egypt and Kenya is", "Africa"),
    ("Geography", "The largest ocean on Earth is the", "Pacific", "Hawaii lies in the middle of the", "Pacific"),
    ("Geography", "The ocean separating Europe and America is the", "Atlantic", "New York and London lie across the", "Atlantic"),
    # Chemistry (13 pairs = 26 probes)
    ("Chemistry", "The chemical symbol for gold is", "Au", "Au is the chemical symbol for", "gold"),
    ("Chemistry", "The chemical symbol for iron is", "Fe", "Fe is the chemical symbol for", "iron"),
    ("Chemistry", "The chemical symbol for silver is", "Ag", "Ag is the chemical symbol for", "silver"),
    ("Chemistry", "The chemical symbol for carbon is", "C", "C is the chemical symbol for", "carbon"),
    ("Chemistry", "The dense metallic element with atomic symbol Pb is", "lead", "The soft gray metal used in old plumbing pipes is", "lead"),
    ("Chemistry", "The chemical symbol for tin is", "Sn", "Sn is the chemical symbol for the metal", "tin"),
    ("Chemistry", "Hydrochloric acid neutralized by sodium hydroxide forms water and", "salt", "Neutralizing a strong base requires an", "acid"),
    ("Chemistry", "The most abundant liquid compound on Earth surface is", "water", "H2O is the chemical formula for", "water"),
    ("Chemistry", "Sodium chloride is commonly known as table", "salt", "NaCl is the chemical formula for common", "salt"),
    ("Chemistry", "The solid frozen state of water is called", "ice", "When water freezes below zero Celsius it turns into", "ice"),
    ("Chemistry", "The gaseous vapor state of boiling water is", "steam", "When water boils at 100 Celsius it turns into", "steam"),
    ("Chemistry", "An alloy of iron and carbon used in construction is", "steel", "Iron combined with small amounts of carbon makes", "steel"),
    ("Chemistry", "Reddish corrosion formed when iron reacts with oxygen and water is", "rust", "Iron oxidizes in wet air to form", "rust"),
    # Physics (13 pairs = 26 probes)
    ("Physics", "Isaac Newton formulated the three laws of", "motion", "The laws of motion were formulated by", "Newton"),
    ("Physics", "Albert Einstein proposed the theory of special relativity; his first name was", "Albert", "The first name of physicist Einstein is", "Albert"),
    ("Physics", "The fundamental force that pulls objects toward Earth is", "gravity", "Objects fall to the ground because of", "gravity"),
    ("Physics", "The SI unit of electric potential is the", "volt", "Voltage is measured in the SI unit called the", "volt"),
    ("Physics", "The negatively charged subatomic particle orbiting a nucleus is the", "electron", "Electric current in a wire is carried by moving", "electron"),
    ("Physics", "The capacity of a physical system to do work is", "energy", "Kinetic and potential forms are types of physical", "energy"),
    ("Physics", "The rate at which energy is transferred or work is done is", "power", "Work divided by time equals mechanical", "power"),
    ("Physics", "A push or pull acting on an object with mass is a", "force", "Mass times acceleration equals net", "force"),
    ("Physics", "The measure of how much matter an object contains is its", "mass", "Force divided by acceleration equals", "mass"),
    ("Physics", "Thermal energy flowing from hot to cold objects is called", "heat", "Temperature difference drives the transfer of", "heat"),
    ("Physics", "Vibrations traveling through air that humans hear are", "sound", "Acoustic waves carry", "sound"),
    ("Physics", "Electromagnetic radiation visible to the human eye is", "light", "Photons in the visible spectrum carry", "light"),
    ("Physics", "A piece of iron that attracts other iron objects is a", "magnet", "A compass needle behaves as a small", "magnet"),
    # Literature (13 pairs = 26 probes)
    ("Literature", "The English playwright who wrote Hamlet and Macbeth was William", "Shakespeare", "William Shakespeare was a famous English", "poet"),
    ("Literature", "The author of the dystopian novel 1984 was", "George", "George Orwell wrote the famous political", "novel"),
    ("Literature", "The author of Oliver Twist and Great Expectations was", "Charles", "Charles Dickens was a famous Victorian", "author"),
    ("Literature", "The author of Pride and Prejudice was", "Jane", "Jane Austen wrote classic English", "story"),
    ("Literature", "The author of Frankenstein was", "Mary", "Mary Shelley wrote a famous Gothic", "book"),
    ("Literature", "A long fictional narrative written in prose is called a", "novel", "Pride and Prejudice is a classic English", "novel"),
    ("Literature", "A piece of writing arranged in lines with rhythm or rhyme is a", "poem", "The Raven by Edgar Allan Poe is a famous", "poem"),
    ("Literature", "A person who writes poems is called a", "poet", "Homer was an ancient Greek epic", "poet"),
    ("Literature", "A dramatic work written for actors to perform in a theater is a", "play", "Hamlet is a famous tragic", "play"),
    ("Literature", "The raised platform in a theater where actors perform is the", "stage", "Actors perform a play live on", "stage"),
    ("Literature", "A traditional tale about gods or heroes from ancient culture is a", "myth", "Greek stories of Zeus and Athena belong to", "myth"),
    ("Literature", "The male ruler of a monarchy is a", "king", "Macbeth murdered Duncan who was the Scottish", "king"),
    ("Literature", "The female ruler of a monarchy is a", "queen", "Elizabeth I was an English", "queen"),
    # Computing (13 pairs = 26 probes)
    ("Computing", "The open-source operating system kernel created by Linus Torvalds is", "Linux", "Linus Torvalds created the operating system kernel", "Linux"),
    ("Computing", "The programming language created by Guido van Rossum is", "Python", "Guido van Rossum designed the language", "Python"),
    ("Computing", "The object-oriented language originally developed at Sun Microsystems is", "Java", "James Gosling created the language", "Java"),
    ("Computing", "The markup language used to structure web pages is", "HTML", "Web browsers render documents written in", "HTML"),
    ("Computing", "The query language used for relational databases is", "SQL", "Relational database tables are queried with", "SQL"),
    ("Computing", "The stylesheet language used to design web page appearance is", "CSS", "Web page colors and layouts are styled with", "CSS"),
    ("Computing", "The lightweight text format using key-value pairs for web APIs is", "JSON", "JavaScript Object Notation is abbreviated as", "JSON"),
    ("Computing", "The central processor chip that executes instructions in a computer is the", "CPU", "The main processing unit of a computer is the", "CPU"),
    ("Computing", "The graphics processor chip designed for parallel rendering and AI is the", "GPU", "Deep learning models train fast on a", "GPU"),
    ("Computing", "The volatile working memory of a computer is called", "RAM", "Random access memory is abbreviated as", "RAM"),
    ("Computing", "The distributed version control tool created by Linus Torvalds is", "Git", "Developers commit source code snapshots using", "Git"),
    ("Computing", "A single binary digit holding 0 or 1 is called a", "bit", "The smallest unit of digital information is a", "bit"),
    ("Computing", "A group of eight binary bits forms one", "byte", "Eight bits equal one", "byte"),
    # Biology (13 pairs = 26 probes)
    ("Biology", "The double-helix molecule that stores genetic code is", "DNA", "Deoxyribonucleic acid is abbreviated as", "DNA"),
    ("Biology", "The basic microscopic unit of all living things is the", "cell", "Every living organism is built from at least one", "cell"),
    ("Biology", "A segment of DNA encoding a hereditary trait is a", "gene", "Heredity is carried by each", "gene"),
    ("Biology", "The red fluid pumped through arteries and veins is", "blood", "Red cells circulate through the body inside", "blood"),
    ("Biology", "The muscular organ that pumps blood through the body is the", "heart", "The human circulatory pump is the", "heart"),
    ("Biology", "The organ inside the skull responsible for thought and memory is the", "brain", "Neurons in the human head form the", "brain"),
    ("Biology", "The pair of respiratory organs used for breathing air are the", "lung", "Oxygen enters the bloodstream inside the", "lung"),
    ("Biology", "The outer protective covering of the human body is the", "skin", "The largest external human organ is the", "skin"),
    ("Biology", "The organ of vision in animals is the", "eye", "Light enters the retina through the", "eye"),
    ("Biology", "The organ used for hearing sound and keeping balance is the", "ear", "Sound waves vibrate the drum inside the", "ear"),
    ("Biology", "The flat green organ of a plant where photosynthesis happens is a", "leaf", "Chlorophyll gives a green color to a plant", "leaf"),
    ("Biology", "The underground part of a plant that absorbs water is the", "root", "Plants draw water and minerals from soil through the", "root"),
    ("Biology", "The reproductive structure of a plant that grows into a new plant is a", "seed", "A new tree sprouts when you plant a", "seed"),
    # Astronomy (12 pairs = 24 probes)
    ("Astronomy", "The star at the center of our Solar System is the", "Sun", "Earth orbits around the", "Sun"),
    ("Astronomy", "The natural satellite that orbits Earth is the", "Moon", "Tides on Earth are driven by the", "Moon"),
    ("Astronomy", "The third planet from the Sun where humans live is", "Earth", "Our home planet is called", "Earth"),
    ("Astronomy", "The red fourth planet from the Sun is", "Mars", "The Red Planet in our Solar System is", "Mars"),
    ("Astronomy", "A region of space with gravity so strong light cannot escape is a black", "hole", "An event horizon surrounds a black", "hole"),
    ("Astronomy", "The curved path of a planet around a star is its", "orbit", "Earth completes one solar", "orbit"),
    ("Astronomy", "An event where the Moon passes between the Sun and Earth is a solar", "eclipse", "When the Moon blocks the Sun we see an", "eclipse"),
    ("Astronomy", "The period it takes Earth to spin once on its axis is one", "day", "Twenty-four hours make one", "day"),
    ("Astronomy", "The period it takes Earth to revolve once around the Sun is one", "year", "Twelve months make one", "year"),
    ("Astronomy", "The cardinal direction opposite South is", "North", "A magnetic compass needle points", "North"),
    ("Astronomy", "The cardinal direction where the Sun rises is", "East", "Opposite West on the compass is", "East"),
    ("Astronomy", "The cardinal direction where the Sun sets is", "West", "Opposite East on the compass is", "West"),
    # History/Math (13 pairs = 26 probes)
    ("History/Math", "The first President of the United States was George", "Washington", "Washington was the first President of", "America"),
    ("History/Math", "The sixteenth President of the United States was Abraham", "Lincoln", "Abraham Lincoln led the United States during the Civil", "War"),
    ("History/Math", "The French general who crowned himself Emperor in 1804 was", "Napoleon", "Napoleon Bonaparte was Emperor of", "France"),
    ("History/Math", "The ancient empire centered in Italy whose language was Latin was", "Rome", "Julius Caesar was a leader of ancient", "Rome"),
    ("History/Math", "The ratio of a circle circumference to its diameter is", "pi", "Roughly 3.14159 equals the constant", "pi"),
    ("History/Math", "The base of the natural logarithm is Euler number", "e", "Roughly 2.71828 equals the constant", "e"),
    ("History/Math", "A perfectly round 2D shape where every point is equidistant from center is a", "circle", "Pi times radius squared is the area of a", "circle"),
    ("History/Math", "A four-sided polygon with four equal sides and right angles is a", "square", "Side length squared is the area of a", "square"),
    ("History/Math", "A three-sided polygon whose angles sum to 180 degrees is a", "triangle", "A polygon with three edges is a", "triangle"),
    ("History/Math", "An integer divisible by 2 with no remainder is", "even", "Numbers like 2, 4, and 6 are", "even"),
    ("History/Math", "An integer not divisible by 2 is", "odd", "Numbers like 1, 3, and 5 are", "odd"),
    ("History/Math", "An integer greater than 1 whose only divisors are 1 and itself is", "prime", "Numbers like 2, 3, 5, and 7 are", "prime"),
    ("History/Math", "The smallest positive whole number is", "one", "Any number multiplied by itself stays unchanged when multiplied by", "one"),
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
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        local_dir = snapshot_download(model_id, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
        cfg = AutoConfig.from_pretrained(model_id)
        local_dir = snapshot_download(model_id)

    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = torch.bfloat16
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
    return model, tok, local_dir, dtype, arch_names


def get_text_layers(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            return "model.language_model.layers", m.language_model.layers
        if hasattr(m, "layers"):
            return "model.layers", m.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return "language_model.model.layers", model.language_model.model.layers
    raise RuntimeError("Could not locate transformer text layers")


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
            return ("rtn", bits, keep_sw_frac if comp in ("down", "o_proj") else 0.0)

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
                elif "o_proj" in name:
                    comp = "o_proj"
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
    exact_ids = set()
    fallback_ids = set()
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1 and tok.decode([enc[0]]).strip().lower() == t_norm:
            exact_ids.add(enc[0])
        elif len(enc) >= 1:
            fallback_ids.add(enc[0])
    return sorted(exact_ids) if exact_ids else sorted(fallback_ids)


def verify_target_tokenization(tok, targets: List[str]) -> dict:
    """Verify before scoring that each ground-truth target maps cleanly to a single token ID."""
    verified = 0
    unverified: List[dict] = []
    for w in targets:
        t_norm = w.strip().lower()
        variants = [f" {w}", w, f" {t_norm}", f" {t_norm.capitalize()}"]
        matched = False
        for v in variants:
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1 and tok.decode([enc[0]]).strip().lower() == t_norm:
                matched = True
                break
        if matched:
            verified += 1
        else:
            enc0 = tok.encode(f" {w}", add_special_tokens=False)
            unverified.append(
                {
                    "target": w,
                    "pieces": [tok.decode([tid]) for tid in enc0],
                    "ids": enc0,
                }
            )
    return {
        "total_probes": len(targets),
        "verified_single_token": verified,
        "unverified_count": len(unverified),
        "unverified_examples": unverified[:10],
    }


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
def evaluate_prompts_and_resid(
    model,
    tok,
    target_layer_mod: nn.Module,
    sae: Optional[JumpReLUSAE],
    device: torch.device,
    prompts: List[str],
    expected_targets: Optional[List[str]] = None,
) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]], List[dict]]:
    captured: List[torch.Tensor] = []

    def hook_fn(_mod, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[:, -1, :].detach())

    handle = target_layer_mod.register_forward_hook(hook_fn)
    resid_vecs: List[torch.Tensor] = []
    sae_vecs: Optional[List[torch.Tensor]] = [] if sae is not None else None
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
            resid_vecs.append(resid.to(dtype=torch.float32).detach().cpu())
            if sae is not None and sae_vecs is not None:
                sae_vecs.append(sae.encode(resid).detach().cpu())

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

    return resid_vecs, sae_vecs, probe_stats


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
    sae: Optional[JumpReLUSAE],
    device: torch.device,
    all_prompts: List[str],
    all_targets: List[str],
    base_resid_vecs: List[torch.Tensor],
    base_sae_vecs: Optional[List[torch.Tensor]],
) -> dict:
    ppl, h_tok = evaluate_prose_shannon(model, tok, device)
    q_resid_vecs, q_sae_vecs, q_stats = evaluate_prompts_and_resid(
        model, tok, target_layer_mod, sae, device, all_prompts, all_targets
    )
    n_tot = len(q_stats)
    top1_acc = sum(s["top1_ok"] for s in q_stats) / n_tot
    top5_acc = sum(s["top5_ok"] for s in q_stats) / n_tot
    mean_tprob = sum(s["target_prob"] for s in q_stats) / n_tot
    mean_hsem = sum(s["sem_entropy_bits"] for s in q_stats) / n_tot
    mean_margin = sum(s["margin_logit"] for s in q_stats) / n_tot
    resid_cos_list = [cosine_vec(base_resid_vecs[i], q_resid_vecs[i]) for i in range(n_tot)]

    sae_cos_mean: Optional[float] = None
    sae_jac50_mean: Optional[float] = None
    if base_sae_vecs is not None and q_sae_vecs is not None:
        cos_list = [cosine_vec(base_sae_vecs[i], q_sae_vecs[i]) for i in range(n_tot)]
        jac50_list = [jaccard_set(base_sae_vecs[i], q_sae_vecs[i], top_k=50) for i in range(n_tot)]
        sae_cos_mean = sum(cos_list) / n_tot
        sae_jac50_mean = sum(jac50_list) / n_tot

    return {
        "prose_ppl": ppl,
        "prose_tok_entropy_bits": h_tok,
        "fact_top1_acc": top1_acc,
        "fact_top5_acc": top5_acc,
        "mean_target_prob": mean_tprob,
        "mean_sem_entropy_bits": mean_hsem,
        "mean_margin_logit": mean_margin,
        "resid_cosine_vs_bf16": sum(resid_cos_list) / n_tot,
        "sae_cosine_vs_bf16": sae_cos_mean,
        "sae_top50_jaccard_vs_bf16": sae_jac50_mean,
    }


def _fmt_opt(val: Optional[float], width: int, fmt: str = ".4f") -> str:
    if val is None:
        return f"{'n/a':>{width}}"
    return f"{val:{width}{fmt}}"


def run_benchmark(args: argparse.Namespace) -> dict:
    device = pick_device(args.device)
    t_start = time.time()
    print(f"[INFO] Loading model={args.model} on device={device} ...", flush=True)
    model, tok, local_dir, dtype, arch_names = load_model_and_tokenizer(args.model, device)
    prefix, layers = get_text_layers(model)
    layer_idx = args.layer if args.layer >= 0 else ((2 * len(layers)) // 3)
    target_layer_mod = layers[layer_idx]
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[INFO] Loaded arch={arch_names}, params={total_params/1e6:.1f}M, layers={len(layers)}, "
        f"probed_layer={layer_idx} ({prefix}), dtype={dtype}",
        flush=True,
    )

    sae: Optional[JumpReLUSAE] = None
    if not args.no_sae:
        print(f"[INFO] Loading JumpReLU SAE={args.sae_repo}/{args.sae_file} ...", flush=True)
        sae = JumpReLUSAE(args.sae_repo, args.sae_file, device=device)
    else:
        print("[INFO] Running in --no-sae mode (residual-stream cosine routing topology).", flush=True)

    restorer = WeightRestorer(model, local_dir, prefix)
    print(f"[INFO] WeightRestorer mode={restorer.mode}, quantizable_tensors={len(restorer.target_params)}", flush=True)

    # Prepare prompt sets
    fact_pairs = FACT_PAIRS_SCALE210 if args.scale == 210 else FACT_PAIRS
    all_prompts: List[str] = []
    all_targets: List[str] = []
    all_domains: List[str] = []
    for dom, fp, ft, rp, rt in fact_pairs:
        all_prompts.append(fp)
        all_targets.append(ft)
        all_domains.append(dom)
    for dom, fp, ft, rp, rt in fact_pairs:
        all_prompts.append(rp)
        all_targets.append(rt)
        all_domains.append(dom)

    tok_verify = verify_target_tokenization(tok, all_targets)
    print(
        f"[INFO] Scale={args.scale} ({len(fact_pairs)} pairs = {len(all_prompts)} probes): "
        f"single-token verified {tok_verify['verified_single_token']}/{tok_verify['total_probes']}",
        flush=True,
    )
    if tok_verify["unverified_count"] > 0:
        print(f"[WARN] Unverified multi-token targets: {tok_verify['unverified_examples']}", flush=True)

    n_facts = len(fact_pairs)
    syn_prompts = [p for _, p in SHARED_SYNTAX_TEMPLATES]
    syn_domains = [d for d, _ in SHARED_SYNTAX_TEMPLATES]

    # ------------------------------------------------------------------
    # Experiment 1: Unidirectional Routing & Residual/SAE Feature Topology (BF16)
    # ------------------------------------------------------------------
    base_resid_vecs, base_sae_vecs, base_stats = evaluate_prompts_and_resid(
        model, tok, target_layer_mod, sae, device, all_prompts, all_targets
    )
    syn_resid_vecs, syn_sae_vecs, _ = evaluate_prompts_and_resid(
        model, tok, target_layer_mod, sae, device, syn_prompts, None
    )

    fwd_probs = [s["target_prob"] for s in base_stats[:n_facts]]
    rev_probs = [s["target_prob"] for s in base_stats[n_facts:]]
    fwd_top1 = sum(s["top1_ok"] for s in base_stats[:n_facts]) / n_facts
    rev_top1 = sum(s["top1_ok"] for s in base_stats[n_facts:]) / n_facts
    abs_logp_gaps = [
        abs(base_stats[i]["best_tgt_logp"] - base_stats[i + n_facts]["best_tgt_logp"])
        for i in range(n_facts)
    ]

    # Residual cosine routing asymmetry (always computed)
    resid_fwd_rev_cos = [cosine_vec(base_resid_vecs[i], base_resid_vecs[i + n_facts]) for i in range(n_facts)]
    resid_cross_dom_cos: List[float] = []
    resid_same_dom_cos: List[float] = []
    for i in range(n_facts):
        for j in range(i + 1, n_facts):
            rc = cosine_vec(base_resid_vecs[i], base_resid_vecs[j])
            if all_domains[i] == all_domains[j]:
                resid_same_dom_cos.append(rc)
            else:
                resid_cross_dom_cos.append(rc)
    resid_same_syn_cos: List[float] = []
    for i in range(len(syn_resid_vecs)):
        for j in range(i + 1, len(syn_resid_vecs)):
            if syn_domains[i] == syn_domains[j]:
                resid_same_syn_cos.append(cosine_vec(syn_resid_vecs[i], syn_resid_vecs[j]))

    mean_l0: Optional[float] = None
    sae_cfg_l0: Optional[int] = None
    same_syn_jaccard: Optional[float] = None
    fwd_rev_jaccard: Optional[float] = None
    same_dom_jaccard: Optional[float] = None
    cross_dom_jaccard: Optional[float] = None

    if sae is not None and base_sae_vecs is not None and syn_sae_vecs is not None:
        l0_list = [int((v > 0).sum().item()) for v in base_sae_vecs]
        mean_l0 = sum(l0_list) / len(l0_list)
        sae_cfg_l0 = sae.config.get("l0")
        fwd_rev_jacc = [jaccard_set(base_sae_vecs[i], base_sae_vecs[i + n_facts]) for i in range(n_facts)]
        cross_dom_jacc = []
        same_dom_jacc = []
        for i in range(n_facts):
            for j in range(i + 1, n_facts):
                jc = jaccard_set(base_sae_vecs[i], base_sae_vecs[j])
                if all_domains[i] == all_domains[j]:
                    same_dom_jacc.append(jc)
                else:
                    cross_dom_jacc.append(jc)
        same_syn_jacc = []
        for i in range(len(syn_sae_vecs)):
            for j in range(i + 1, len(syn_sae_vecs)):
                if syn_domains[i] == syn_domains[j]:
                    same_syn_jacc.append(jaccard_set(syn_sae_vecs[i], syn_sae_vecs[j]))
        same_syn_jaccard = sum(same_syn_jacc) / max(1, len(same_syn_jacc))
        fwd_rev_jaccard = sum(fwd_rev_jacc) / max(1, len(fwd_rev_jacc))
        same_dom_jaccard = sum(same_dom_jacc) / max(1, len(same_dom_jacc))
        cross_dom_jaccard = sum(cross_dom_jacc) / max(1, len(cross_dom_jacc))

    exp1 = {
        "sae_mean_l0": mean_l0,
        "sae_config_l0": sae_cfg_l0,
        "fwd_top1_acc": fwd_top1,
        "rev_top1_acc": rev_top1,
        "mean_fwd_prob": sum(fwd_probs) / n_facts,
        "mean_rev_prob": sum(rev_probs) / n_facts,
        "mean_abs_logp_asymmetry": sum(abs_logp_gaps) / n_facts,
        "same_syntax_diff_entity_jaccard": same_syn_jaccard,
        "fwd_vs_rev_same_fact_jaccard": fwd_rev_jaccard,
        "same_domain_diff_fact_jaccard": same_dom_jaccard,
        "cross_domain_factual_jaccard": cross_dom_jaccard,
        "resid_same_syntax_diff_entity_cos": sum(resid_same_syn_cos) / max(1, len(resid_same_syn_cos)),
        "resid_fwd_vs_rev_same_fact_cos": sum(resid_fwd_rev_cos) / max(1, len(resid_fwd_rev_cos)),
        "resid_same_domain_diff_fact_cos": sum(resid_same_dom_cos) / max(1, len(resid_same_dom_cos)),
        "resid_cross_domain_factual_cos": sum(resid_cross_dom_cos) / max(1, len(resid_cross_dom_cos)),
    }

    topo_label = "BF16 + Gemma Scope 2 JumpReLU SAE" if sae is not None else "BF16 Residual Cosine Topology (--no-sae)"
    print(f"\n=== EXPERIMENT 1: Semantic Routing Topology ({topo_label}) ===")
    if sae is not None:
        print(f"  SAE Active L0 (obs / cfg):        {exp1['sae_mean_l0']:.1f} / {exp1['sae_config_l0']}")
    print(f"  Forward vs Reverse Top-1 Acc:     {100*exp1['fwd_top1_acc']:.1f}% vs {100*exp1['rev_top1_acc']:.1f}%")
    print(f"  Forward vs Reverse Mean Prob:     {exp1['mean_fwd_prob']:.3f} vs {exp1['mean_rev_prob']:.3f} (|ΔlogP|={exp1['mean_abs_logp_asymmetry']:.2f})")
    print(f"  Resid Cos (Shared Syntax):        {exp1['resid_same_syntax_diff_entity_cos']:.4f}")
    print(f"  Resid Cos (Same Fact Fwd/Rev):    {exp1['resid_fwd_vs_rev_same_fact_cos']:.4f}")
    print(f"  Resid Cos (Same Domain Facts):    {exp1['resid_same_domain_diff_fact_cos']:.4f}")
    print(f"  Resid Cos (Cross-Domain Links):   {exp1['resid_cross_domain_factual_cos']:.4f}")
    if sae is not None:
        print(f"  SAE Jaccard (Shared Syntax):      {exp1['same_syntax_diff_entity_jaccard']:.4f}")
        print(f"  SAE Jaccard (Same Fact Fwd/Rev):  {exp1['fwd_vs_rev_same_fact_jaccard']:.4f}")
        print(f"  SAE Jaccard (Same Domain Facts):  {exp1['same_domain_diff_fact_jaccard']:.4f}")
        print(f"  SAE Jaccard (Cross-Domain Links): {exp1['cross_domain_factual_jaccard']:.4f}")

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
        f"{'H_sem(b)':>8} | {'Res Cos':>7} | {'SAE Cos':>7} | {'SAE Jac50':>9}"
    )
    print(header)
    print("-" * len(header))

    for idx, (label, bits, sw_frac) in enumerate(regimes):
        eff_bits = 16.0 if idx == 0 else restorer.restore_and_quantize(
            bits=bits, group_size=128, keep_sw_frac=sw_frac
        )
        m = evaluate_regime(
            model, tok, target_layer_mod, sae, device, all_prompts, all_targets, base_resid_vecs, base_sae_vecs
        )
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
            f"{m['mean_sem_entropy_bits']:8.3f} | {m['resid_cosine_vs_bf16']:7.4f} | "
            f"{_fmt_opt(m['sae_cosine_vs_bf16'], 7)} | {_fmt_opt(m['sae_top50_jaccard_vs_bf16'], 9)}"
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
        if comp in ("attn", "o_proj"):
            return ("rtn", 4, 0.0)
        return ("rtn", 3, 0.0)

    def _pol_topo_36b(_l: int, _nl: int, comp: str):
        if comp == "down":
            return ("rtn", 4, 0.015)
        return ("rtn", 3, 0.0)

    def _pol_invert_ctrl(lidx: int, nlayers: int, comp: str):
        if comp in ("attn", "o_proj"):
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
        f"{'H_sem(b)':>8} | {'Res Cos':>7} | {'SAE Cos':>7} | {'SAE Jac50':>9}"
    )
    print(hdr3)
    print("-" * len(hdr3))

    for label, pol_fn in ablation_policies:
        eff_bits = restorer.restore_and_apply_policy(pol_fn, group_size=128)
        m = evaluate_regime(
            model, tok, target_layer_mod, sae, device, all_prompts, all_targets, base_resid_vecs, base_sae_vecs
        )
        row = {
            "policy": label,
            "eff_bits_per_param": eff_bits,
            **m,
        }
        exp3_rows.append(row)
        print(
            f"{label:<21} | {eff_bits:7.3f} | {m['prose_ppl']:9.2f} | {m['prose_tok_entropy_bits']:8.3f} | "
            f"{100*m['fact_top1_acc']:8.1f}% | {100*m['fact_top5_acc']:8.1f}% | {m['mean_target_prob']:8.3f} | "
            f"{m['mean_sem_entropy_bits']:8.3f} | {m['resid_cosine_vs_bf16']:7.4f} | "
            f"{_fmt_opt(m['sae_cosine_vs_bf16'], 7)} | {_fmt_opt(m['sae_top50_jaccard_vs_bf16'], 9)}"
        )

    elapsed = time.time() - t_start
    result = {
        "model": args.model,
        "architectures": arch_names,
        "total_params": total_params,
        "scale": args.scale,
        "num_fact_pairs": len(fact_pairs),
        "num_probes": len(all_prompts),
        "target_token_verification": tok_verify,
        "sae_enabled": sae is not None,
        "sae_repo": args.sae_repo if sae is not None else None,
        "sae_file": args.sae_file if sae is not None else None,
        "probed_layer": layer_idx,
        "layer_prefix": prefix,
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
    p.add_argument("--no-sae", action="store_true", help="Disable JumpReLU SAE and measure residual cosine topology")
    p.add_argument("--scale", type=int, choices=[36, 210], default=36, help="36 (18 pairs) or 210 (105 pairs)")
    p.add_argument("--layer", type=int, default=-1, help="Layer index (-1 selects 2/3 depth)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out-json", default="")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
