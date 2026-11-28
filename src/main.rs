mod bench_real;
mod ffi;
mod server;

use ffi::LexEngine;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

fn print_usage() {
    eprintln!(
        "LEX v2.1 — Zero-Hardcode SOUND x Time Evolutionary NLP & Keyboard Engine on FLOW\n\n\
        USAGE:\n\
          lex decode <raw_text...>               Decode EN/Code/Daqian + SOUND B4/H1 + Time Scars\n\
          lex evolve                             Run blank-slate (0 words) Time ΔMDL x SOUND evolution bench\n\
          lex disambig                           Run blank-slate blind A/B homophone disambiguation bench\n\
          lex bench [--corpus <path>] [--seed N] Run Online PPM BPC, KSR & 0/5/10/15% slip benchmarks\n\
          lex bench-real [--corpus-dir D] [--tokens N] [--zh-file P] Run 3 real-world & 10k-tok stress suites\n\
          lex layout [--iters N] [--seed N]      Compare QWERTY vs Colemak-DH vs SEARU-optimized layout\n\
          lex save <out.flwa> [--train <text>]   Persist PPM-D + Time Scars to FLOW sparse FLWA arena\n\
          lex load <in.flwa> [--decode <text>]   Restore FLOW FLWA snapshot (checks SCHEMA_HASH) & decode\n\
          lex serve [--port 8765]                Start HTTP API + WASM Web Keyboard Playground\n\
          lex selftest                           Run full C17 + FLOW + SOUND + Time self-test suite\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return;
    };

    match cmd {
        "help" | "-h" | "--help" => print_usage(),
        "selftest" => {
            if LexEngine::selftest() {
                println!("LEX v2 selftest: PASS (geom + ppm + sound + time + bopomofo + viterbi + flwa)");
            } else {
                eprintln!("LEX selftest: FAIL");
                process::exit(1);
            }
        }
        "evolve" => {
            let ev = LexEngine::eval_evolution();
            println!("=== LEX v2.1 Blank-Slate Evolution (Zero Preloaded Multi-Char Words) ===");
            println!(
                "Start State:    units={}  scars={}  (strict tabula rasa)",
                ev.start_units, ev.start_scars
            );
            println!(
                "Evolved End:    units={}  scars={}  epoch1_surviving_scars={}/2",
                ev.end_units, ev.end_scars, ev.epoch1_surviving_scars
            );
            println!(
                "Probes/Fibers:  probed_units={}  fibered_units={}",
                ev.probed_units, ev.fibered_units
            );
            println!(
                "Online BPC:     cold={:.3} -> warm={:.3} bits/char",
                ev.cold_bpc, ev.warm_bpc
            );
            println!(
                "Time JSD Drift: peak_jsd={:.3} bits  phase_shifts={}  ({:.2} ms)",
                ev.peak_jsd, ev.phase_shifts, ev.elapsed_ms
            );
            println!(
                "SOUND Checks:   {}/{} passed (Sheaf H^1=0 gluing + Vendler Aspect firewall)",
                ev.sound_checks_ok, ev.sound_checks_total
            );
            println!(
                "Unseen Bopo:    {}",
                if ev.compositional_bopo_ok { "PASS (d9z8 -> 開發 compositional)" } else { "FAIL" }
            );
        }
        "disambig" => {
            let rep = LexEngine::eval_disambig();
            let base_pct = if rep.total_cases > 0 {
                (rep.baseline_freq_ok as f64) * 100.0 / (rep.total_cases as f64)
            } else {
                0.0
            };
            let sound_pct = if rep.total_cases > 0 {
                (rep.sound_sheaf_ok as f64) * 100.0 / (rep.total_cases as f64)
            } else {
                0.0
            };
            println!("=== LEX v2.1 Controlled Blank-Slate Blind A/B Homophone Disambiguation ===");
            println!(
                "Start State:    EngineA start_units={}  EngineB start_units={}  corpus={} B  ({:.2} ms)",
                rep.start_units_a, rep.start_units_b, rep.corpus_bytes, rep.elapsed_ms
            );
            println!(
                "Engine A (Freq/PPM Baseline):   {}/{} ({:.1}%)",
                rep.baseline_freq_ok, rep.total_cases, base_pct
            );
            println!(
                "Engine B (SOUND x Time Sheaf):  {}/{} ({:.1}%)",
                rep.sound_sheaf_ok, rep.total_cases, sound_pct
            );
            println!(
                "Sheaf Metrics:  h1_obstructions_caught={}  fiber_overlaps_ok={}",
                rep.h1_obstructions_caught, rep.fiber_overlaps_ok
            );
            for (idx, c) in rep.cases.iter().enumerate() {
                let aspect_name = |a: u8| match a {
                    0 => "ENT",
                    1 => "EVT",
                    2 => "STA",
                    _ => "FNC",
                };
                println!(
                    "  [{idx:02}] prompt={:<14} exp={:<10} A={:<10}({}) B={:<10}({}) h1_caught={} asp={}/{} fib=0x{:X}&0x{:X}",
                    c.prompt,
                    c.expected,
                    c.baseline_pred,
                    if c.baseline_ok { "OK" } else { "ERR" },
                    c.sound_pred,
                    if c.sound_ok { "OK" } else { "ERR" },
                    c.h1_obstructions_caught,
                    aspect_name(c.good_induced_aspect),
                    aspect_name(c.bad_induced_aspect),
                    c.ctx_fiber,
                    c.good_fiber
                );
            }
        }
        "decode" => {
            if args.len() < 2 {
                eprintln!("usage: lex decode <raw_text...>");
                process::exit(2);
            }
            let input = args[1..].join(" ");
            let mut eng = LexEngine::new();
            let res = eng.decode_line(&input, true);
            println!("Input:   {input}");
            println!("Decoded: {}", res.decoded_text);
            println!(
                "Stats:   online_bpc={:.3} b/ch  ksr={:.2}%  latency={:.1} us",
                res.bpc, res.ksr_pct, res.latency_us
            );
            println!(
                "SOUND:   B4={}  Sheaf_H1_obstructions={}  Topic_conflicts={}  Vendler_aspect_viol={}",
                res.sound_b4, res.sheaf_h1_obstructions, res.topic_conflicts, res.aspect_violations
            );
            println!(
                "Time:    scars={}  impulses={}  jsd={:.3}b  phase_shifts={}",
                res.time_scars, res.time_impulses, res.time_jsd, res.time_phase_shifts
            );
            println!("\nViterbi Lattice:");
            for (idx, tok) in res.tokens.iter().enumerate() {
                println!("  [{idx}] raw=\"{}\"", tok.raw);
                for (r, c) in tok.cands.iter().enumerate() {
                    println!(
                        "      #{r} {:<16} {:<7} B4={:<3} {:<4} tot={:>5.2}b (lm={:>4.2}b + slip={:>4.2}b){}",
                        c.text,
                        c.mode,
                        c.b4,
                        c.phase,
                        c.total_bits,
                        c.lm_bits,
                        c.channel_bits,
                        if c.exact_match { " *" } else { "" }
                    );
                }
            }
            if let Some(last_tok) = res.tokens.last() {
                let heat = eng.next_key_heat(&last_tok.raw);
                let top6: Vec<String> = heat
                    .iter()
                    .take(6)
                    .map(|hk| format!("'{}':{:.1}%", hk.key, hk.prob * 100.0))
                    .collect();
                println!("\nNext-Key Heatmap after \"{}\": {}", last_tok.raw, top6.join("  "));
            }
        }
        "bench" => {
            let mut corpus_path: Option<String> = None;
            let mut seed: u64 = 0x517C_C1B7_2722_0A95;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--corpus" if i + 1 < args.len() => {
                        corpus_path = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        seed = args[i + 1].parse().unwrap_or(seed);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown bench arg: {other}");
                        process::exit(2);
                    }
                }
            }
            let ext_bytes = corpus_path.as_ref().map(|p| {
                fs::read(p).unwrap_or_else(|e| {
                    eprintln!("failed to read corpus {p}: {e}");
                    process::exit(1);
                })
            });
            let mut eng = LexEngine::new();
            let rep = eng.eval_corpus(ext_bytes.as_deref(), seed);
            println!("=== LEX v2 Offline NLP & Keyboard Benchmark (Zero Hardcoded Words) ===");
            println!(
                "Phonology:      {} single-syllable Daqian primitives (0 hardcoded phrases)",
                rep.builtin_zh_syllables
            );
            println!(
                "Evolved Scars:  {} persistent Time Scars  |  {} bytes trained ({:.2} ms)",
                rep.time_scars, rep.bytes_trained, rep.elapsed_ms
            );
            println!("Tokens Tested:  {}", rep.tokens_tested);
            println!("Online PPM BPC: {:.3} bits/char", rep.online_bpc);
            println!("Prefix KSR:     {:.2}% keystrokes saved", rep.ksr_pct);
            println!("Decode Acc 0%:  {:.2}%", rep.acc_clean_pct);
            println!("Decode Acc 5%:  {:.2}%", rep.acc_5pct);
            println!("Decode Acc 10%: {:.2}%", rep.acc_10pct);
            println!("Decode Acc 15%: {:.2}%", rep.acc_15pct);
            println!("Zero-Switch ZH: {}/{} passed", rep.bopo_ok, rep.bopo_total);
        }
        "bench-real" => {
            let mut cfg = bench_real::BenchRealArgs::default();
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--corpus-dir" if i + 1 < args.len() => {
                        cfg.corpus_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--tokens" if i + 1 < args.len() => {
                        cfg.target_tokens = args[i + 1].parse().unwrap_or(cfg.target_tokens);
                        i += 2;
                    }
                    "--zh-file" if i + 1 < args.len() => {
                        cfg.zh_file = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown bench-real arg: {other}");
                        process::exit(2);
                    }
                }
            }
            bench_real::print_report(&cfg);
        }
        "layout" => {
            let mut iters: u32 = 15000;
            let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--iters" if i + 1 < args.len() => {
                        iters = args[i + 1].parse().unwrap_or(iters);
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        seed = args[i + 1].parse().unwrap_or(seed);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown layout arg: {other}");
                        process::exit(2);
                    }
                }
            }
            let eng = LexEngine::new();
            let cmp = eng.compare_layouts(iters, seed);
            println!(
                "=== LEX Biomechanical Layout Optimizer ({iters} SEARU steps, {:.2} ms) ===",
                cmp.elapsed_ms
            );
            for m in [&cmp.qwerty, &cmp.colemak_dh, &cmp.sa_opt] {
                println!(
                    "\n[{:<12}] effort={:.4}  SFB={:.2}%  SFS={:.2}%  Alt={:.2}%  InRoll={:.2}%",
                    m.name, m.effort, m.sfb_pct, m.sfs_pct, m.alt_pct, m.inroll_pct
                );
                let chars: Vec<char> = m.keys.chars().collect();
                if chars.len() == 30 {
                    println!("  Row0: {}", chars[0..10].iter().map(|c| format!("{c} ")).collect::<String>());
                    println!("  Row1:  {}", chars[10..20].iter().map(|c| format!("{c} ")).collect::<String>());
                    println!("  Row2:   {}", chars[20..30].iter().map(|c| format!("{c} ")).collect::<String>());
                }
            }
        }
        "save" => {
            if args.len() < 2 {
                eprintln!("usage: lex save <out.flwa> [--train <text>]");
                process::exit(2);
            }
            let out_path = &args[1];
            let train_text: Option<String> = match args.get(2).map(String::as_str) {
                Some("--train") if args.len() > 3 => Some(args[3..].join(" ")),
                Some(other) => {
                    eprintln!("unknown save arg: {other}");
                    process::exit(2);
                }
                None => None,
            };
            let mut eng = LexEngine::new();
            if let Some(txt) = &train_text {
                eng.train(txt.as_bytes());
            }
            match eng.save_flwa() {
                Ok(wire) => {
                    if let Err(e) = fs::write(out_path, &wire) {
                        eprintln!("failed to write {out_path}: {e}");
                        process::exit(1);
                    }
                    let raw_bytes = LexEngine::arena_bytes();
                    let ratio = (raw_bytes as f64) / (wire.len().max(1) as f64);
                    println!(
                        "Saved FLOW FLWA: {} ({} B -> {} B compressed, {:.2}x, scars={}, SCHEMA_HASH=0x{:016X})",
                        out_path,
                        raw_bytes,
                        wire.len(),
                        ratio,
                        eng.time_scar_count(),
                        LexEngine::schema_hash()
                    );
                }
                Err(e) => {
                    eprintln!("save error: {e}");
                    process::exit(1);
                }
            }
        }
        "load" => {
            if args.len() < 2 {
                eprintln!("usage: lex load <in.flwa> [--decode <text>]");
                process::exit(2);
            }
            let in_path = &args[1];
            let decode_text: Option<String> = match args.get(2).map(String::as_str) {
                Some("--decode") if args.len() > 3 => Some(args[3..].join(" ")),
                Some(other) => {
                    eprintln!("unknown load arg: {other}");
                    process::exit(2);
                }
                None => None,
            };
            let wire = fs::read(in_path).unwrap_or_else(|e| {
                eprintln!("failed to read {in_path}: {e}");
                process::exit(1);
            });
            let mut eng = LexEngine::new();
            if let Err(e) = eng.load_flwa(&wire) {
                eprintln!("load error: {e}");
                process::exit(1);
            }
            println!(
                "Loaded FLOW FLWA: {} ({} B, scars={}, SCHEMA_HASH=0x{:016X} verified)",
                in_path,
                wire.len(),
                eng.time_scar_count(),
                LexEngine::schema_hash()
            );
            if let Some(txt) = decode_text {
                let res = eng.decode_line(&txt, false);
                println!("Input:   {txt}");
                println!("Decoded: {}", res.decoded_text);
                println!(
                    "Stats:   online_bpc={:.3} b/ch  ksr={:.2}%  SOUND B4={} (H1={})  latency={:.1} us",
                    res.bpc, res.ksr_pct, res.sound_b4, res.sheaf_h1_obstructions, res.latency_us
                );
            }
        }
        "serve" => {
            let mut port: u16 = 8765;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(port);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown serve arg: {other}");
                        process::exit(2);
                    }
                }
            }
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            if let Err(e) = server::serve(&format!("127.0.0.1:{port}"), root) {
                eprintln!("server error: {e}");
                process::exit(1);
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}\n");
            print_usage();
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c17_core_selftest_passes() {
        assert!(LexEngine::selftest());
    }

    #[test]
    fn zero_switch_mixed_bopomofo_and_code() {
        let mut eng = LexEngine::new();
        let res = eng.decode_line("su3cl3 gti cmomit", true);
        assert!(
            res.decoded_text.contains("你好"),
            "expected 你好 in '{}'",
            res.decoded_text
        );
        assert!(
            res.decoded_text.contains("git"),
            "expected git in '{}'",
            res.decoded_text
        );
        assert!(
            res.decoded_text.contains("commit"),
            "expected commit in '{}'",
            res.decoded_text
        );
        assert_eq!(res.sheaf_h1_obstructions, 0);
        assert!(res.bpc > 0.0 && res.bpc <= 10.0);
        assert!(res.ksr_pct >= 0.0 && res.ksr_pct <= 100.0);
    }

    #[test]
    fn gaussian_slip_and_adaptive_tap_work() {
        let eng = LexEngine::new();
        let (best_ch, score) = eng.adaptive_tap_char(71.0, 0.0, "commi");
        assert_eq!(best_ch, 't');
        assert!(score >= 0.0);
    }

    #[test]
    fn layout_optimizer_improves_over_qwerty() {
        let eng = LexEngine::new();
        let cmp = eng.compare_layouts(10_000, 42);
        assert!(cmp.sa_opt.effort <= cmp.qwerty.effort);
        assert!(cmp.colemak_dh.sfb_pct < cmp.qwerty.sfb_pct);
    }

    #[test]
    fn corpus_benchmark_meets_high_bar() {
        let mut eng = LexEngine::new();
        let rep = eng.eval_corpus(None, 0x517C_C1B7_2722_0A95);
        assert!(rep.online_bpc < 4.5, "online_bpc={}", rep.online_bpc);
        assert!(rep.acc_clean_pct >= 98.0, "clean={}", rep.acc_clean_pct);
        assert!(rep.acc_10pct >= 80.0, "acc10={}", rep.acc_10pct);
        assert_eq!(rep.bopo_ok, rep.bopo_total);
    }

    #[test]
    fn flow_schema_hash_and_abi_match() {
        let _eng = LexEngine::new();
        assert_eq!(LexEngine::schema_hash(), ffi::LEX_EXPECTED_SCHEMA_HASH);
        assert_eq!(LexEngine::abi_sizeof(), std::mem::size_of::<ffi::LexEngineRaw>());
        assert!(LexEngine::arena_bytes() >= 174_000);
    }

    #[test]
    fn zero_hardcode_blank_slate_crystallization() {
        let blank = LexEngine::new_blank();
        assert_eq!(blank.time_unit_count(), 0);
        assert_eq!(blank.time_scar_count(), 0);

        let evo = LexEngine::eval_evolution();
        assert_eq!(evo.start_units, 0);
        assert_eq!(evo.start_scars, 0);
        assert!(evo.end_scars >= 2);
        assert!(evo.epoch1_surviving_scars >= 2);
        assert!(evo.peak_jsd >= 0.30, "peak_jsd={}", evo.peak_jsd);
        assert!(evo.phase_shifts >= 1, "phase_shifts={}", evo.phase_shifts);
        assert!(evo.probed_units > 0 && evo.fibered_units > 0);
        assert_eq!(evo.sound_checks_ok, evo.sound_checks_total);
        assert!(evo.compositional_bopo_ok);
    }

    #[test]
    fn blank_slate_blind_ab_disambig_beats_baseline() {
        let rep = LexEngine::eval_disambig();
        assert_eq!(rep.start_units_a, 0);
        assert_eq!(rep.start_units_b, 0);
        assert!(rep.total_cases >= 8);
        assert!(
            rep.sound_sheaf_ok > rep.baseline_freq_ok,
            "expected SOUND x Time ({}) > baseline ({})",
            rep.sound_sheaf_ok,
            rep.baseline_freq_ok
        );
        assert!(rep.h1_obstructions_caught > 0);
        assert!(rep.fiber_overlaps_ok > 0);
    }

    #[test]
    fn sound_vendler_and_sheaf_h1_disambiguation() {
        let mut eng = LexEngine::new();
        // Activity verb '演' (u03) + Imperfective '著' (57) -> valid H^1=0, 0 aspect violations
        let ok_res = eng.decode_line("u03 57", false);
        assert_eq!(ok_res.aspect_violations, 0);
        assert_eq!(ok_res.sheaf_h1_obstructions, 0);

        // Achievement verb '開' (d9) + Imperfective '著' (57) -> Vendler violation + H^1 obstruction (B4 F or TOP conflict)
        let bad_res = eng.decode_line("d9 57", false);
        assert!(bad_res.aspect_violations > 0);
        assert!(bad_res.sheaf_h1_obstructions > 0);
        assert!(bad_res.sound_b4 == "F" || bad_res.sound_b4 == "TOP");
    }

    #[test]
    fn flwa_preserves_time_scars_and_ppm() {
        let mut eng = LexEngine::new();
        eng.train(b"searu substrate crystal searu substrate crystal searu substrate crystal");
        let heat_before = eng.next_key_heat("sear");
        let wire = eng.save_flwa().expect("FLWA save");
        assert!(wire.len() < LexEngine::arena_bytes());

        let mut restored = LexEngine::new_blank();
        restored.load_flwa(&wire).expect("FLWA load");
        assert!(restored.time_scar_count() > 0);
        let heat_after = restored.next_key_heat("sear");
        assert_eq!(heat_before[0].key, heat_after[0].key);
        assert!((heat_before[0].prob - heat_after[0].prob).abs() < 1e-6);

        let dec = restored.decode_line("searv", false);
        assert_eq!(dec.decoded_text, "searu");

        let mut corrupted = wire.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0x5A;
        assert!(restored.load_flwa(&corrupted).is_err());
    }

    #[test]
    fn real_bench_suites_pass_sanity() {
        let s2 = bench_real::run_suite2_scaled_disambig(None);
        assert_eq!(s2.start_units_a, 0);
        assert_eq!(s2.start_units_b, 0);
        assert!(s2.total_cases >= 100);
        assert!(
            s2.sound_char_ok > s2.baseline_char_ok,
            "expected SOUND x Time ({}) > baseline ({})",
            s2.sound_char_ok,
            s2.baseline_char_ok
        );
        assert!(s2.sound_exact_ok > s2.baseline_exact_ok);

        let s3 = bench_real::run_suite3_latency_stress(&[], 500);
        assert_eq!(s3.tokens_processed, 500);
        assert!(s3.p99_us > 0.0);
        assert!(s3.ppm_node_count <= 16384);
        assert!(s3.time_unit_count as usize <= ffi::LEX_TIME_MAX_UNITS);
    }
}
