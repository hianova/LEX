use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const C_SOURCES: &[&str] = &[
    "csrc/lex_geom_ring0.c",
    "csrc/lex_sound_ring0.c",
    "csrc/lex_ppm.c",
    "csrc/lex_time.c",
    "csrc/lex_bopomofo.c",
    "csrc/lex_viterbi.c",
    "csrc/lex_core.c",
];

const EXTRA_WATCHES: &[&str] = &[
    "include/lex_geom.h",
    "include/lex_sound.h",
    "include/lex_ppm.h",
    "include/lex_time.h",
    "include/lex_bopomofo.h",
    "include/lex_viterbi.h",
    "include/lex_core.h",
    "include/lex_flow_arena.h",
    "include/lex_schema_hash.h",
    "include/lex_flow_slip.h",
    "include/lex_flow_sound_b4.h",
    "spec/lex_arena.fspec",
    "spec/lex_slip_kernel_a.fasm",
    "spec/lex_slip_kernel_b.fasm",
    "spec/lex_sound_b4_a.fasm",
    "spec/lex_sound_b4_b.fasm",
];

fn extract_schema_hash(header_path: &Path) -> u64 {
    let text = fs::read_to_string(header_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", header_path.display()));
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#define LEX_FLOW_ARENA_SCHEMA_HASH") {
            let hex = rest
                .trim()
                .trim_start_matches("UINT64_C(")
                .trim_end_matches(')')
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            return u64::from_str_radix(hex, 16).unwrap_or_else(|e| {
                panic!("failed to parse LEX_FLOW_ARENA_SCHEMA_HASH from '{trimmed}': {e}")
            });
        }
    }
    panic!(
        "LEX_FLOW_ARENA_SCHEMA_HASH not found in {}",
        header_path.display()
    );
}

fn main() {
    for path in C_SOURCES.iter().chain(EXTRA_WATCHES.iter()) {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=FLOW_DIR");

    let flow_dir = PathBuf::from(env::var("FLOW_DIR").unwrap_or_else(|_| "../FLOW".to_string()));
    let flow_core = flow_dir.join("core");
    let flow_sdk = flow_dir.join("sdk");
    for h in [
        flow_core.join("flow.h"),
        flow_core.join("searu.h"),
        flow_core.join("flow_schema_rt.h"),
        flow_sdk.join("flow_wire_pack.h"),
        flow_sdk.join("flow_lat4_holonomy_ring0.h"),
    ] {
        println!("cargo:rerun-if-changed={}", h.display());
        assert!(h.exists(), "required FLOW header missing: {}", h.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let schema_hash = extract_schema_hash(Path::new("include/lex_flow_arena.h"));
    fs::write(
        out_dir.join("lex_flow_const.rs"),
        format!("pub const LEX_EXPECTED_SCHEMA_HASH: u64 = 0x{schema_hash:016X};\n"),
    )
    .expect("failed to write lex_flow_const.rs");

    let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let mut objects = Vec::with_capacity(C_SOURCES.len());
    for src in C_SOURCES {
        let stem = PathBuf::from(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid c filename")
            .to_string();
        let obj = out_dir.join(format!("{stem}.o"));

        let status = Command::new(&cc)
            .args([
                "-std=c17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wconversion",
                "-fPIC",
                "-Iinclude",
            ])
            .arg(format!("-I{}", flow_core.display()))
            .arg(format!("-I{}", flow_sdk.display()))
            .args(["-c", src, "-o"])
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn C compiler '{cc}': {e}"));

        assert!(
            status.success(),
            "C17 compilation failed for {src} (status={status})"
        );
        objects.push(obj);
    }

    let archive = out_dir.join("liblex_core.a");
    if archive.exists() {
        let _ = fs::remove_file(&archive);
    }

    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn archiver '{ar}': {e}"));
    assert!(ar_status.success(), "ar failed (status={ar_status})");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=lex_core");
}
