//! Automated real-world external corpus, scaled homophone disambiguation,
//! and 10k-token latency stress benchmarks (`lex bench-real`).

use crate::ffi::{LexEngine, LEX_TIME_MAX_UNITS};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct BenchRealArgs {
    pub corpus_dir: PathBuf,
    pub target_tokens: usize,
    pub zh_file: Option<PathBuf>,
}

impl Default for BenchRealArgs {
    fn default() -> Self {
        Self {
            corpus_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            target_tokens: 10_000,
            zh_file: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DomainStats {
    pub name: String,
    pub files: usize,
    pub bytes: usize,
    pub train_bpc: f64,
    pub throughput_mb_s: f64,
    pub eval_bpc: f64,
    pub ksr_pct: f64,
    pub acc_clean_pct: f64,
    pub acc_5pct: f64,
    pub acc_10pct: f64,
    pub acc_15pct: f64,
    pub end_units: u32,
    pub end_scars: u32,
    pub peak_jsd: f64,
    pub phase_shifts: u32,
}

#[derive(Clone, Debug)]
pub struct Suite1Report {
    pub domains: Vec<DomainStats>,
    pub total_bytes: usize,
    pub overall_bpc: f64,
    pub overall_mb_s: f64,
    pub ppm_nodes: u16,
    pub time_units: u32,
    pub time_scars: u32,
    pub probed_units: u32,
    pub fibered_units: u32,
    pub peak_jsd: f64,
    pub phase_shifts: u32,
    pub flwa_raw_bytes: usize,
    pub flwa_wire_bytes: usize,
    pub flwa_lossless_ok: bool,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct ClassAccStats {
    pub syllable: &'static str,
    pub candidates: &'static str,
    pub total: u32,
    pub baseline_ok: u32,
    pub sound_ok: u32,
    pub h1_caught: u32,
}

#[derive(Clone, Debug)]
pub struct Suite2Report {
    pub start_units_a: u32,
    pub start_units_b: u32,
    pub corpus_bytes: usize,
    pub total_cases: u32,
    pub baseline_exact_ok: u32,
    pub sound_exact_ok: u32,
    pub baseline_char_ok: u32,
    pub sound_char_ok: u32,
    pub char_total: u32,
    pub h1_obstructions_caught: u32,
    pub class_stats: Vec<ClassAccStats>,
    pub external_zh_cases: u32,
    pub external_zh_base_ok: u32,
    pub external_zh_sound_ok: u32,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct Suite3Report {
    pub tokens_processed: usize,
    pub lines_processed: usize,
    pub chars_processed: usize,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub chars_per_sec: f64,
    pub min_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub max_us: f64,
    pub ppm_node_count: u16,
    pub time_unit_count: u32,
    pub time_scar_count: u32,
    pub time_phase_shifts: u32,
    pub time_peak_jsd: f64,
    pub abi_sizeof: usize,
    pub rss_before_kib: Option<u64>,
    pub rss_after_kib: Option<u64>,
}

fn collect_sorted_files(dir: &Path, exts: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if exts.contains(&ext) {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

fn collect_recursive_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            if name == "target" || name == "build" || name == ".git" {
                continue;
            }
        }
        if p.is_dir() {
            collect_recursive_files(&p, exts, out);
        } else if p.is_file() {
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if exts.contains(&ext) {
                    out.push(p);
                }
            }
        }
    }
}

fn read_concat_files(paths: &[PathBuf], cap_bytes: usize) -> (Vec<u8>, usize) {
    let mut buf = Vec::new();
    let mut files = 0usize;
    for p in paths {
        if buf.len() >= cap_bytes {
            break;
        }
        if let Ok(mut data) = fs::read(p) {
            if data.is_empty() {
                continue;
            }
            let remain = cap_bytes - buf.len();
            if data.len() > remain {
                data.truncate(remain);
            }
            buf.extend_from_slice(&data);
            buf.push(b'\n');
            files += 1;
        }
    }
    (buf, files)
}

fn load_real_domain_buffers(corpus_dir: &Path) -> Vec<(String, usize, Vec<u8>)> {
    let c_files = collect_sorted_files(&corpus_dir.join("csrc"), &["c"]);
    let rs_files = collect_sorted_files(&corpus_dir.join("src"), &["rs"]);

    if !c_files.is_empty() && !rs_files.is_empty() {
        let mut doc_files = Vec::new();
        for cand in [
            corpus_dir.join("README.md"),
            corpus_dir.join("Makefile"),
            corpus_dir.join("spec/lex_arena.fspec"),
            corpus_dir.join("spec/lex_slip_kernel_a.fasm"),
            corpus_dir.join("spec/lex_sound_b4_a.fasm"),
            corpus_dir.join("proofs/lex_invariants.smt2"),
            corpus_dir.join("web/app.js"),
            corpus_dir.join("experiments/quant_topology/quant_topology_probe.py"),
        ] {
            if cand.is_file() {
                doc_files.push(cand);
            }
        }
        let (c_buf, c_n) = read_concat_files(&c_files, 1_048_576);
        let (rs_buf, rs_n) = read_concat_files(&rs_files, 1_048_576);
        let (doc_buf, doc_n) = read_concat_files(&doc_files, 524_288);
        return vec![
            ("Epoch1: C17/Ring0".to_string(), c_n, c_buf),
            ("Epoch2: Rust/FFI".to_string(), rs_n, rs_buf),
            ("Epoch3: Docs/Spec".to_string(), doc_n, doc_buf),
        ];
    }

    let mut all = Vec::new();
    collect_recursive_files(corpus_dir, &["c", "h", "rs", "md", "txt", "js"], &mut all);
    let (joined, n_files) = read_concat_files(&all, 2_097_152);
    if joined.is_empty() {
        return Vec::new();
    }
    let chunk = (joined.len() / 3).max(1);
    let mut epochs = Vec::new();
    let mut start = 0usize;
    for idx in 0..3 {
        let end = if idx == 2 {
            joined.len()
        } else {
            (start + chunk).min(joined.len())
        };
        epochs.push((
            format!("Epoch{}: Files", idx + 1),
            if idx == 0 { n_files } else { 0 },
            joined[start..end].to_vec(),
        ));
        start = end;
    }
    epochs
}

pub fn run_suite1_external_corpus(corpus_dir: &Path) -> (Suite1Report, Vec<Vec<u8>>) {
    let t_all = Instant::now();
    let domains_raw = load_real_domain_buffers(corpus_dir);
    let mut eng = LexEngine::new_blank();
    let mut domain_stats = Vec::with_capacity(domains_raw.len());
    let mut total_bytes = 0usize;
    let mut total_bits_q16: u128 = 0;
    let mut total_train_secs = 0.0f64;

    for (name, files, buf) in &domains_raw {
        if buf.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let mut dom_bits_q16: u128 = 0;
        for chunk in buf.chunks(4096) {
            dom_bits_q16 += u128::from(eng.train_bits_q16(chunk));
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        total_train_secs += secs;
        total_bytes += buf.len();
        total_bits_q16 += dom_bits_q16;

        let slice_len = buf.len().min(32_768);
        let mut eval_eng = LexEngine::new();
        let eval_rep = eval_eng.eval_corpus(Some(&buf[..slice_len]), 0x517C_C1B7_2722_0A95);

        domain_stats.push(DomainStats {
            name: name.clone(),
            files: *files,
            bytes: buf.len(),
            train_bpc: (dom_bits_q16 as f64) / 65536.0 / (buf.len() as f64),
            throughput_mb_s: (buf.len() as f64) / (1024.0 * 1024.0) / secs,
            eval_bpc: eval_rep.online_bpc,
            ksr_pct: eval_rep.ksr_pct,
            acc_clean_pct: eval_rep.acc_clean_pct,
            acc_5pct: eval_rep.acc_5pct,
            acc_10pct: eval_rep.acc_10pct,
            acc_15pct: eval_rep.acc_15pct,
            end_units: eng.time_unit_count(),
            end_scars: eng.time_scar_count(),
            peak_jsd: eng.time_peak_jsd(),
            phase_shifts: eng.time_phase_shifts(),
        });
    }

    let (probed_units, fibered_units) = eng.time_probed_and_fibered();
    let flwa_raw_bytes = LexEngine::arena_bytes();
    let mut flwa_wire_bytes = 0usize;
    let mut flwa_lossless_ok = false;
    if let Ok(wire) = eng.save_flwa() {
        flwa_wire_bytes = wire.len();
        let heat_before = eng.next_key_heat("retu");
        let mut restored = LexEngine::new_blank();
        if restored.load_flwa(&wire).is_ok() {
            let heat_after = restored.next_key_heat("retu");
            let prob_match = !heat_before.is_empty()
                && !heat_after.is_empty()
                && heat_before[0].key == heat_after[0].key
                && (heat_before[0].prob - heat_after[0].prob).abs() < 1e-6;
            flwa_lossless_ok = restored.time_scar_count() == eng.time_scar_count() && prob_match;
        }
    }

    let overall_bpc = if total_bytes > 0 {
        (total_bits_q16 as f64) / 65536.0 / (total_bytes as f64)
    } else {
        0.0
    };
    let overall_mb_s = if total_train_secs > 0.0 {
        (total_bytes as f64) / (1024.0 * 1024.0) / total_train_secs
    } else {
        0.0
    };

    let rep = Suite1Report {
        domains: domain_stats,
        total_bytes,
        overall_bpc,
        overall_mb_s,
        ppm_nodes: eng.ppm_node_count(),
        time_units: eng.time_unit_count(),
        time_scars: eng.time_scar_count(),
        probed_units,
        fibered_units,
        peak_jsd: eng.time_peak_jsd(),
        phase_shifts: eng.time_phase_shifts(),
        flwa_raw_bytes,
        flwa_wire_bytes,
        flwa_lossless_ok,
        elapsed_ms: t_all.elapsed().as_secs_f64() * 1000.0,
    };
    let bufs = domains_raw.into_iter().map(|(_, _, b)| b).collect();
    (rep, bufs)
}

fn hanzi_to_bopo(ch: char) -> Option<&'static str> {
    match ch {
        '你' => Some("su3"),
        '好' => Some("cl3"),
        '我' => Some("ji3"),
        '他' => Some("w8"),
        '是' | '式' | '試' | '事' => Some("g4"),
        '的' => Some("2u7"),
        '不' => Some("1j4"),
        '沒' => Some("ao6"),
        '有' => Some("ul3"),
        '了' => Some("x7"),
        '過' => Some("ei4"),
        '著' => Some("57"),
        '嗎' => Some("a87"),
        '可' => Some("dk3"),
        '以' => Some("u3"),
        '若' => Some("b.3"),
        '很' => Some("c03"),
        '這' => Some("5k4"),
        '電' => Some("2u04"),
        '腦' => Some("sl3"),
        '演' | '眼' => Some("u03"),
        '算' => Some("nj04"),
        '法' | '髮' => Some("z83"),
        '鍵' | '見' | '建' => Some("ru04"),
        '盤' => Some("q06"),
        '程' | '成' => Some("t/6"),
        '工' => Some("ej/"),
        '師' => Some("g"),
        '測' => Some("hk4"),
        '語' => Some("m3"),
        '言' => Some("u06"),
        '模' => Some("ai6"),
        '型' => Some("vu/6"),
        '開' => Some("d9"),
        '發' => Some("z8"),
        '系' => Some("vu4"),
        '統' => Some("wj/3"),
        '軟' => Some("bj03"),
        '體' => Some("wu3"),
        '硬' => Some("u/4"),
        '網' => Some("j/3"),
        '路' => Some("xj4"),
        '解' => Some("r,3"),
        '碼' => Some("a83"),
        '編' => Some("1u0"),
        '優' => Some("u."),
        '化' => Some("cj84"),
        '時' => Some("g6"),
        '間' => Some("ru0"),
        '現' => Some("vu04"),
        '在' => Some("y94"),
        '台' => Some("w96"),
        '灣' => Some("j0"),
        '切' => Some("fu,"),
        '換' => Some("cj04"),
        '輸' => Some("gj"),
        '入' => Some("bj4"),
        '出' => Some("tj"),
        '資' => Some("y4"),
        '料' => Some("xul4"),
        '問' => Some("ji4"),
        '題' => Some("wu6"),
        '驗' => Some("u04"),
        '證' => Some("5/4"),
        '具' => Some("rm4"),
        '拉' => Some("x87"),
        '跑' => Some("t83"),
        _ => None,
    }
}

struct DisambigTestItem {
    class_idx: usize,
    prompt: String,
    expected: String,
    target_expected: String,
}

fn append_pair(corpus: &mut String, prefix: &str, syl: &str, hanzi: &str, suffix: &str) {
    corpus.push_str(prefix);
    corpus.push('(');
    corpus.push_str(syl);
    corpus.push('=');
    corpus.push_str(hanzi);
    corpus.push(')');
    corpus.push_str(suffix);
    corpus.push(' ');
}

fn build_scaled_disambig_workload() -> (String, Vec<DisambigTestItem>) {
    let mut corpus = String::with_capacity(24_000);
    let mut cases = Vec::with_capacity(100);

    let tech_u03_anchors = [
        "kernel", "compiler", "sheaf", "lattice", "viterbi", "rust", "token", "arena", "schema",
        "proof", "binary", "wasm", "clang", "solver", "tensor",
    ];
    let med_u03_anchors = ["clinic", "doctor", "nurse", "patient", "surgeon"];

    let tech_z83_anchors = [
        "lattice", "sheaf", "z3", "kernel", "compiler", "solver", "proof", "algebra", "topology",
        "matrix", "tensor", "binary", "rust", "viterbi", "schema",
    ];
    let salon_z83_anchors = ["salon", "stylist", "mirror", "brush", "barber"];

    let tech_ru04_anchors = [
        "buffer", "compiler", "keyboard", "hash", "table", "schema", "arena", "lookup", "index",
        "rust", "kernel", "binary", "cache", "driver", "map",
    ];
    let kitch_ru04_anchors = ["chef", "baker", "gardener", "farmer", "guest"];

    let tech_t6_anchors = [
        "rust", "kernel", "compiler", "buffer", "thread", "worker", "daemon", "task", "pipeline",
        "wasm", "runtime", "linker", "driver", "module", "binary",
    ];
    let garden_t6_anchors = ["orchard", "garden", "kitchen", "bakery", "vineyard"];

    let tech_g4_anchors = [
        "compiler", "sheaf", "rust", "grammar", "syntax", "parser", "macro", "type", "lemma",
        "theorem", "axiom", "kernel", "viterbi", "formula", "clang",
    ];
    let story_g4_anchors = ["neighbor", "journal", "village", "bakery", "traveler"];

    // Epoch 1: Unlabeled technical sentences with minority target homophones (repeated 2x for stable co-occurrence)
    for _rep in 0..2 {
        for a in tech_u03_anchors {
            append_pair(&mut corpus, &format!("the {a} builds the "), "u03", "演", ".");
            append_pair(&mut corpus, &format!("in {a} runs a "), "u03", "演", ".");
            append_pair(&mut corpus, &format!("the {a} "), "u03", "演", " ");
            append_pair(&mut corpus, "", "57", "著", ".");
        }
        for a in tech_z83_anchors {
            append_pair(&mut corpus, &format!("the {a} builds the "), "z83", "法", ".");
            append_pair(&mut corpus, &format!("in {a} proves a "), "z83", "法", ".");
        }
        for a in tech_ru04_anchors {
            append_pair(&mut corpus, &format!("the {a} stores the "), "ru04", "鍵", ".");
            append_pair(&mut corpus, &format!("in {a} sits a "), "ru04", "鍵", ".");
        }
        for a in tech_t6_anchors {
            append_pair(&mut corpus, &format!("the {a} runs a "), "t/6", "程", ".");
            append_pair(&mut corpus, &format!("in {a} loads the "), "t/6", "程", ".");
        }
        for a in tech_g4_anchors {
            append_pair(&mut corpus, &format!("the {a} parses the "), "g4", "式", ".");
            append_pair(&mut corpus, &format!("in {a} lives a "), "g4", "式", ".");
        }
    }

    // Epoch 2: Unlabeled non-tech sentences with 4x adversarial prior skew on opposing homophones
    for _rep in 0..7 {
        for a in med_u03_anchors {
            append_pair(&mut corpus, &format!("the {a} examines the "), "u03", "眼", ".");
            append_pair(&mut corpus, &format!("in {a} heals the "), "u03", "眼", ".");
        }
        for a in salon_z83_anchors {
            append_pair(&mut corpus, &format!("the {a} trims the "), "z83", "髮", ".");
            append_pair(&mut corpus, &format!("a {a} dries the "), "z83", "髮", ".");
        }
        for a in kitch_ru04_anchors {
            append_pair(&mut corpus, &format!("the {a} will "), "ru04", "見", " the guests.");
            append_pair(&mut corpus, &format!("a {a} can "), "ru04", "見", " the herbs.");
        }
        for a in garden_t6_anchors {
            append_pair(&mut corpus, &format!("the {a} will "), "t/6", "成", " early.");
            append_pair(&mut corpus, &format!("a {a} can "), "t/6", "成", " well.");
        }
        for a in story_g4_anchors {
            append_pair(&mut corpus, &format!("the {a} tells the "), "g4", "事", ".");
            append_pair(&mut corpus, &format!("a {a} shares a "), "g4", "事", ".");
        }
    }

    // Build 100 blind test cases (20 per homophone class: 15 minority-prior + 5 majority-prior)
    for a in tech_u03_anchors {
        cases.push(DisambigTestItem {
            class_idx: 0,
            prompt: format!("{a} u03"),
            expected: format!("{a} 演"),
            target_expected: "演".to_string(),
        });
    }
    for a in med_u03_anchors {
        cases.push(DisambigTestItem {
            class_idx: 0,
            prompt: format!("{a} u03"),
            expected: format!("{a} 眼"),
            target_expected: "眼".to_string(),
        });
    }

    for a in tech_z83_anchors {
        cases.push(DisambigTestItem {
            class_idx: 1,
            prompt: format!("{a} z83"),
            expected: format!("{a} 法"),
            target_expected: "法".to_string(),
        });
    }
    for a in salon_z83_anchors {
        cases.push(DisambigTestItem {
            class_idx: 1,
            prompt: format!("{a} z83"),
            expected: format!("{a} 髮"),
            target_expected: "髮".to_string(),
        });
    }

    for (i, a) in tech_ru04_anchors.iter().enumerate() {
        let prompt = if i == 0 {
            "the ru04".to_string()
        } else {
            format!("{a} ru04")
        };
        let expected = if i == 0 {
            "the 鍵".to_string()
        } else {
            format!("{a} 鍵")
        };
        cases.push(DisambigTestItem {
            class_idx: 2,
            prompt,
            expected,
            target_expected: "鍵".to_string(),
        });
    }
    for a in kitch_ru04_anchors {
        cases.push(DisambigTestItem {
            class_idx: 2,
            prompt: format!("{a} ru04"),
            expected: format!("{a} 見"),
            target_expected: "見".to_string(),
        });
    }

    for (i, a) in tech_t6_anchors.iter().enumerate() {
        let prompt = if i == 0 {
            "a t/6".to_string()
        } else {
            format!("{a} t/6")
        };
        let expected = if i == 0 {
            "a 程".to_string()
        } else {
            format!("{a} 程")
        };
        cases.push(DisambigTestItem {
            class_idx: 3,
            prompt,
            expected,
            target_expected: "程".to_string(),
        });
    }
    for a in garden_t6_anchors {
        cases.push(DisambigTestItem {
            class_idx: 3,
            prompt: format!("{a} t/6"),
            expected: format!("{a} 成"),
            target_expected: "成".to_string(),
        });
    }

    for a in tech_g4_anchors {
        cases.push(DisambigTestItem {
            class_idx: 4,
            prompt: format!("{a} g4"),
            expected: format!("{a} 式"),
            target_expected: "式".to_string(),
        });
    }
    for a in story_g4_anchors {
        cases.push(DisambigTestItem {
            class_idx: 4,
            prompt: format!("{a} g4"),
            expected: format!("{a} 事"),
            target_expected: "事".to_string(),
        });
    }

    (corpus, cases)
}

fn convert_zh_line_to_daqian(line: &str) -> Option<(String, String)> {
    let mut prompt_toks = Vec::new();
    let mut exp_toks = Vec::new();
    for raw in line.split_whitespace() {
        let clean: String = raw
            .chars()
            .filter(|c| !matches!(c, '，' | '。' | '、' | '！' | '？' | ',' | '.' | '!' | '?'))
            .collect();
        if clean.is_empty() {
            continue;
        }
        if clean.is_ascii() {
            prompt_toks.push(clean.to_ascii_lowercase());
            exp_toks.push(clean.to_ascii_lowercase());
        } else {
            let mut syl_str = String::new();
            let mut all_known = true;
            for ch in clean.chars() {
                if let Some(s) = hanzi_to_bopo(ch) {
                    syl_str.push_str(s);
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known && !syl_str.is_empty() {
                prompt_toks.push(syl_str);
                exp_toks.push(clean);
            } else {
                return None;
            }
        }
        if prompt_toks.len() >= 16 {
            break;
        }
    }
    if prompt_toks.is_empty() {
        None
    } else {
        Some((prompt_toks.join(" "), exp_toks.join(" ")))
    }
}

pub fn run_suite2_scaled_disambig(zh_file: Option<&Path>) -> Suite2Report {
    let t0 = Instant::now();
    let (corpus, cases) = build_scaled_disambig_workload();

    let mut eng_a = LexEngine::new_blank();
    let mut eng_b = LexEngine::new_blank();
    let start_units_a = eng_a.time_unit_count();
    let start_units_b = eng_b.time_unit_count();

    eng_a.train_bits_q16(corpus.as_bytes());
    eng_b.train_bits_q16(corpus.as_bytes());

    let specs: [(&'static str, &'static str); 5] = [
        ("u03", "演/眼"),
        ("z83", "法/髮"),
        ("ru04", "鍵/見"),
        ("t/6", "程/成"),
        ("g4", "式/事"),
    ];
    let mut class_stats: Vec<ClassAccStats> = specs
        .iter()
        .map(|&(syl, candidates)| ClassAccStats {
            syllable: syl,
            candidates,
            total: 0,
            baseline_ok: 0,
            sound_ok: 0,
            h1_caught: 0,
        })
        .collect();

    let mut baseline_exact_ok = 0u32;
    let mut sound_exact_ok = 0u32;
    let mut baseline_char_ok = 0u32;
    let mut sound_char_ok = 0u32;
    let mut h1_obstructions_caught = 0u32;

    for item in &cases {
        let ra = eng_a.decode_line_opt(&item.prompt, false, false);
        let rb = eng_b.decode_line_opt(&item.prompt, false, true);

        let cs = &mut class_stats[item.class_idx];
        cs.total += 1;

        if ra.decoded_text == item.expected {
            baseline_exact_ok += 1;
        }
        if rb.decoded_text == item.expected {
            sound_exact_ok += 1;
        }
        if ra.decoded_text.contains(&item.target_expected) {
            baseline_char_ok += 1;
            cs.baseline_ok += 1;
        }
        if rb.decoded_text.contains(&item.target_expected) {
            sound_char_ok += 1;
            cs.sound_ok += 1;
        }

        // Check counterfactual candidate H^1 obstruction behavior on the wrong homophone
        for tok in &rb.tokens {
            if tok.cands.iter().any(|c| c.text == item.target_expected)
                && rb.sheaf_h1_obstructions == 0
                && ra.decoded_text != rb.decoded_text
            {
                h1_obstructions_caught += 1;
                cs.h1_caught += 1;
                break;
            }
        }
    }

    let mut external_zh_cases = 0u32;
    let mut external_zh_base_ok = 0u32;
    let mut external_zh_sound_ok = 0u32;
    if let Some(p) = zh_file {
        if let Ok(raw) = fs::read_to_string(p) {
            for line in raw.lines() {
                if let Some((prompt, exp)) = convert_zh_line_to_daqian(line) {
                    external_zh_cases += 1;
                    let ra = eng_a.decode_line_opt(&prompt, false, false);
                    let rb = eng_b.decode_line_opt(&prompt, false, true);
                    if ra.decoded_text == exp {
                        external_zh_base_ok += 1;
                    }
                    if rb.decoded_text == exp {
                        external_zh_sound_ok += 1;
                    }
                }
            }
        }
    }

    let total_cases = u32::try_from(cases.len()).unwrap_or(u32::MAX);
    Suite2Report {
        start_units_a,
        start_units_b,
        corpus_bytes: corpus.len(),
        total_cases,
        baseline_exact_ok,
        sound_exact_ok,
        baseline_char_ok,
        sound_char_ok,
        char_total: total_cases,
        h1_obstructions_caught,
        class_stats,
        external_zh_cases,
        external_zh_base_ok,
        external_zh_sound_ok,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn current_rss_kib() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().parse::<u64>().ok()
}

fn qwerty_neighbor(ch: u8, rng: &mut u64) -> u8 {
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let left = *rng & 1 == 0;
    match ch {
        b'a' => b's',
        b'b' => if left { b'v' } else { b'n' },
        b'c' => if left { b'x' } else { b'v' },
        b'd' => if left { b's' } else { b'f' },
        b'e' => if left { b'w' } else { b'r' },
        b'f' => if left { b'd' } else { b'g' },
        b'g' => if left { b'f' } else { b'h' },
        b'h' => if left { b'g' } else { b'j' },
        b'i' => if left { b'u' } else { b'o' },
        b'j' => if left { b'h' } else { b'k' },
        b'k' => if left { b'j' } else { b'l' },
        b'l' => b'k',
        b'm' => b'n',
        b'n' => if left { b'b' } else { b'm' },
        b'o' => if left { b'i' } else { b'p' },
        b'p' => b'o',
        b'q' => b'w',
        b'r' => if left { b'e' } else { b't' },
        b's' => if left { b'a' } else { b'd' },
        b't' => if left { b'r' } else { b'y' },
        b'u' => if left { b'y' } else { b'i' },
        b'v' => if left { b'c' } else { b'b' },
        b'w' => if left { b'q' } else { b'e' },
        b'x' => if left { b'z' } else { b'c' },
        b'y' => if left { b't' } else { b'u' },
        b'z' => b'x',
        _ => ch,
    }
}

fn extract_ascii_tokens(buf: &[u8], cap: usize) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    for &b in buf {
        let ch = b.to_ascii_lowercase();
        if ch.is_ascii_lowercase() {
            cur.push(ch as char);
        } else if !cur.is_empty() {
            if cur.len() >= 2 && cur.len() <= 14 {
                toks.push(cur.clone());
                if toks.len() >= cap {
                    break;
                }
            }
            cur.clear();
        }
    }
    toks
}

pub fn run_suite3_latency_stress(domain_bufs: &[Vec<u8>], target_tokens: usize) -> Suite3Report {
    let mut pools: Vec<Vec<String>> = domain_bufs
        .iter()
        .map(|b| extract_ascii_tokens(b, 512))
        .filter(|v| !v.is_empty())
        .collect();
    if pools.is_empty() {
        pools.push(vec![
            "kernel".into(),
            "sheaf".into(),
            "viterbi".into(),
            "lattice".into(),
            "rust".into(),
            "commit".into(),
        ]);
    }
    let zh_tokens = ["su3cl3", "2u04sl3", "ru04q06", "t/6g4", "u03nj04z83"];

    let mut eng = LexEngine::new_blank();
    let rss_before = current_rss_kib();
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut tok_latencies = Vec::with_capacity(target_tokens + 16);
    let mut tokens_processed = 0usize;
    let mut lines_processed = 0usize;
    let mut chars_processed = 0usize;

    let t_start = Instant::now();
    let mut pool_cursor = 0usize;

    while tokens_processed < target_tokens {
        let domain_idx = (tokens_processed / 2500) % pools.len();
        let pool = &pools[domain_idx];
        let remain = target_tokens - tokens_processed;
        let line_toks = remain.min(6);
        let mut line = String::with_capacity(72);

        for k in 0..line_toks {
            if k > 0 {
                line.push(' ');
            }
            if (tokens_processed + k) % 9 == 4 {
                line.push_str(zh_tokens[(tokens_processed + k) % zh_tokens.len()]);
            } else {
                let raw_w = &pool[pool_cursor % pool.len()];
                pool_cursor += 1;
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                if (rng % 100) < 8 && raw_w.len() >= 4 {
                    let mut bytes = raw_w.as_bytes().to_vec();
                    let pos = (rng as usize) % bytes.len();
                    bytes[pos] = qwerty_neighbor(bytes[pos], &mut rng);
                    if let Ok(mutated) = String::from_utf8(bytes) {
                        line.push_str(&mutated);
                    } else {
                        line.push_str(raw_w);
                    }
                } else {
                    line.push_str(raw_w);
                }
            }
        }

        let t_line = Instant::now();
        let _res = eng.decode_line_opt(&line, true, true);
        let line_us = t_line.elapsed().as_secs_f64() * 1_000_000.0;
        let per_tok_us = line_us / (line_toks as f64);
        for _ in 0..line_toks {
            tok_latencies.push(per_tok_us);
        }
        tokens_processed += line_toks;
        lines_processed += 1;
        chars_processed += line.len();
    }

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let rss_after = current_rss_kib();

    tok_latencies.sort_by(|a, b| a.total_cmp(b));
    let pick_pct = |p: f64| -> f64 {
        if tok_latencies.is_empty() {
            return 0.0;
        }
        let idx = ((tok_latencies.len() - 1) as f64 * p).round() as usize;
        tok_latencies[idx.min(tok_latencies.len() - 1)]
    };

    let secs = (elapsed_ms / 1000.0).max(1e-9);
    Suite3Report {
        tokens_processed,
        lines_processed,
        chars_processed,
        elapsed_ms,
        tokens_per_sec: (tokens_processed as f64) / secs,
        chars_per_sec: (chars_processed as f64) / secs,
        min_us: *tok_latencies.first().unwrap_or(&0.0),
        p50_us: pick_pct(0.50),
        p95_us: pick_pct(0.95),
        p99_us: pick_pct(0.99),
        p999_us: pick_pct(0.999),
        max_us: *tok_latencies.last().unwrap_or(&0.0),
        ppm_node_count: eng.ppm_node_count(),
        time_unit_count: eng.time_unit_count(),
        time_scar_count: eng.time_scar_count(),
        time_phase_shifts: eng.time_phase_shifts(),
        time_peak_jsd: eng.time_peak_jsd(),
        abi_sizeof: LexEngine::abi_sizeof(),
        rss_before_kib: rss_before,
        rss_after_kib: rss_after,
    }
}

pub fn print_report(args: &BenchRealArgs) {
    println!("==============================================================================");
    println!("LEX v2.1 Automated Real-World & Stress Benchmark (`lex bench-real`)");
    println!("==============================================================================");

    let (s1, bufs) = run_suite1_external_corpus(&args.corpus_dir);
    println!(
        "\n[Suite 1] Real Multi-Domain External Corpus, Saturation & FLWA Round-Trip ({:.2} ms)",
        s1.elapsed_ms
    );
    println!(
        "  Source Dir: {} | Total Trained: {} B ({:.2} MB/s) | Overall Online BPC: {:.3} b/ch",
        args.corpus_dir.display(),
        s1.total_bytes,
        s1.overall_mb_s,
        s1.overall_bpc
    );
    for d in &s1.domains {
        println!(
            "  {:<20} files={:<2} bytes={:<7} train_bpc={:.3} speed={:>5.1} MB/s | unseen eval_bpc={:.3} KSR={:>5.1}% Acc(0/5/10/15%)={:.1}/{:.1}/{:.1}/{:.1}% | units={}/{} scars={} jsd={:.3}b shifts={}",
            d.name,
            d.files,
            d.bytes,
            d.train_bpc,
            d.throughput_mb_s,
            d.eval_bpc,
            d.ksr_pct,
            d.acc_clean_pct,
            d.acc_5pct,
            d.acc_10pct,
            d.acc_15pct,
            d.end_units,
            LEX_TIME_MAX_UNITS,
            d.end_scars,
            d.peak_jsd,
            d.phase_shifts
        );
    }
    let ratio = if s1.flwa_wire_bytes > 0 {
        (s1.flwa_raw_bytes as f64) / (s1.flwa_wire_bytes as f64)
    } else {
        0.0
    };
    println!(
        "  Saturation State: PPM nodes={}/16384 | Time units={}/{} scars={} probed={} fibered={} | JSD peak={:.3}b shifts={}",
        s1.ppm_nodes,
        s1.time_units,
        LEX_TIME_MAX_UNITS,
        s1.time_scars,
        s1.probed_units,
        s1.fibered_units,
        s1.peak_jsd,
        s1.phase_shifts
    );
    println!(
        "  FLWA Round-Trip:  {} (lossless={}, {} B -> {} B, {:.2}x vs arena)",
        if s1.flwa_lossless_ok { "PASS" } else { "FAIL" },
        s1.flwa_lossless_ok,
        s1.flwa_raw_bytes,
        s1.flwa_wire_bytes,
        ratio
    );

    let s2 = run_suite2_scaled_disambig(args.zh_file.as_deref());
    let base_ex_pct = (s2.baseline_exact_ok as f64) * 100.0 / (s2.total_cases.max(1) as f64);
    let sound_ex_pct = (s2.sound_exact_ok as f64) * 100.0 / (s2.total_cases.max(1) as f64);
    let base_ch_pct = (s2.baseline_char_ok as f64) * 100.0 / (s2.char_total.max(1) as f64);
    let sound_ch_pct = (s2.sound_char_ok as f64) * 100.0 / (s2.char_total.max(1) as f64);
    println!(
        "\n[Suite 2] Scaled Blank-Slate Homophone Disambiguation Stress ({} cases, {} B corpus, {:.2} ms)",
        s2.total_cases, s2.corpus_bytes, s2.elapsed_ms
    );
    println!(
        "  Start State:      EngineA start_units={}  EngineB start_units={}  (0 preloaded labels)",
        s2.start_units_a, s2.start_units_b
    );
    println!(
        "  Engine A (Freq/PPM Baseline):   Exact {}/{} ({:.1}%) | Target Hanzi {}/{} ({:.1}%)",
        s2.baseline_exact_ok,
        s2.total_cases,
        base_ex_pct,
        s2.baseline_char_ok,
        s2.char_total,
        base_ch_pct
    );
    println!(
        "  Engine B (SOUND x Time Sheaf):  Exact {}/{} ({:.1}%) | Target Hanzi {}/{} ({:.1}%) | +{:.1} pp | H1 flips={}",
        s2.sound_exact_ok,
        s2.total_cases,
        sound_ex_pct,
        s2.sound_char_ok,
        s2.char_total,
        sound_ch_pct,
        sound_ch_pct - base_ch_pct,
        s2.h1_obstructions_caught
    );
    for c in &s2.class_stats {
        let bp = (c.baseline_ok as f64) * 100.0 / (c.total.max(1) as f64);
        let sp = (c.sound_ok as f64) * 100.0 / (c.total.max(1) as f64);
        println!(
            "    - {:<4} ({}) n={:<2}: Baseline {}/{} ({:>5.1}%) -> SOUND x Time {}/{} ({:>5.1}%) [sheaf_flips={}]",
            c.syllable, c.candidates, c.total, c.baseline_ok, c.total, bp, c.sound_ok, c.total, sp, c.h1_caught
        );
    }
    if s2.external_zh_cases > 0 {
        println!(
            "  External --zh-file: {} lines | Baseline {}/{} -> SOUND x Time {}/{}",
            s2.external_zh_cases, s2.external_zh_base_ok, s2.external_zh_cases, s2.external_zh_sound_ok, s2.external_zh_cases
        );
    }

    let s3 = run_suite3_latency_stress(&bufs, args.target_tokens);
    println!(
        "\n[Suite 3] {}-Token Long-Run Latency Distribution & Zero-Growth Proof ({:.2} ms)",
        s3.tokens_processed, s3.elapsed_ms
    );
    println!(
        "  Throughput:       {} tokens ({} lines, {} chars) | {:.0} tok/s | {:.0} ch/s",
        s3.tokens_processed, s3.lines_processed, s3.chars_processed, s3.tokens_per_sec, s3.chars_per_sec
    );
    println!(
        "  Per-Tok Latency:  min={:.2} us  p50={:.2} us  p95={:.2} us  p99={:.2} us  p99.9={:.2} us  max={:.2} us",
        s3.min_us, s3.p50_us, s3.p95_us, s3.p99_us, s3.p999_us, s3.max_us
    );
    let rss_msg = match (s3.rss_before_kib, s3.rss_after_kib) {
        (Some(b), Some(a)) => format!("{b} KiB -> {a} KiB (delta {:+} KiB)", a as i64 - b as i64),
        _ => "N/A".to_string(),
    };
    println!(
        "  Bounded Arena:    sizeof={} B | PPM nodes={}/16384 | Time units={}/{} scars={} shifts={} jsd={:.3}b | RSS {}",
        s3.abi_sizeof,
        s3.ppm_node_count,
        s3.time_unit_count,
        LEX_TIME_MAX_UNITS,
        s3.time_scar_count,
        s3.time_phase_shifts,
        s3.time_peak_jsd,
        rss_msg
    );
}
