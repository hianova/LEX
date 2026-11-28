//! Safe FFI bindings to the Pure-C17 `lex_core` v2 (`SOUND x Time` on `FLOW`) engine.
#![allow(dead_code)]

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::{c_void, CStr};
use std::fmt::Write as _;
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::Mutex;
use std::time::Instant;

static C_STATIC_EVAL_LOCK: Mutex<()> = Mutex::new(());

include!(concat!(env!("OUT_DIR"), "/lex_flow_const.rs"));

pub const LEX_GEOM_KEYS: usize = 30;
pub const LEX_PPM_MAX_NODES: usize = 16384;
pub const LEX_TIME_MAX_UNITS: usize = 512;
pub const LEX_TIME_PROBE_SLOTS: usize = 4;
pub const LEX_VIT_MAX_TOK: usize = 48;
pub const LEX_VIT_MAX_CANDS: usize = 6;
pub const LEX_MAX_LINE_TOKENS: usize = 32;
pub const LEX_MAX_LINE_OUT: usize = 512;
pub const LEX_DISAMBIG_MAX_CASES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexLayoutRaw {
    pub x_q16: [i32; LEX_GEOM_KEYS],
    pub y_q16: [i32; LEX_GEOM_KEYS],
    pub key_ch: [u8; LEX_GEOM_KEYS],
    pub finger: [u8; LEX_GEOM_KEYS],
    pub hand: [u8; LEX_GEOM_KEYS],
    pub row: [u8; LEX_GEOM_KEYS],
    pub ch_to_slot: [i8; 128],
    pub name: [u8; 24],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LexLayoutMetricsRaw {
    pub sfb_bps: u32,
    pub sfs_bps: u32,
    pub alt_bps: u32,
    pub inroll_bps: u32,
    pub effort_q16: u32,
    pub total_bigrams: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexPpmNodeRaw {
    pub child: u16,
    pub sibling: u16,
    pub count: u16,
    pub distinct: u16,
    pub sym: u8,
    pub depth: u8,
}

#[repr(C)]
pub struct LexPpmRaw {
    pub nodes: [LexPpmNodeRaw; LEX_PPM_MAX_NODES],
    pub node_count: u16,
    pub root_sum: u16,
    pub total_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexTimeUnitRaw {
    pub surface: [u8; 32],
    pub bopo_keys: [u8; 24],
    pub count: u32,
    pub short_count: u32,
    pub ctx_mask: u32,
    pub first_tick: u32,
    pub last_tick: u32,
    pub delta_mdl_q16: i32,
    pub lm_bits_q16: i32,
    pub probe_counts: [u32; LEX_TIME_PROBE_SLOTS],
    pub fiber_obs: u32,
    pub topic_fiber: u64,
    pub phase: u8,
    pub is_zh: u8,
    pub sem_role: u8,
    pub sem_aspect: u8,
    pub induced_aspect: u8,
    pub pad: [u8; 3],
}

#[repr(C)]
pub struct LexTimeRaw {
    pub units: [LexTimeUnitRaw; LEX_TIME_MAX_UNITS],
    pub unit_count: u32,
    pub tick: u32,
    pub scar_count: u32,
    pub impulse_count: u32,
    pub phase_shifts: u32,
    pub short_total: u32,
    pub long_total: u32,
    pub last_shift_tick: u32,
    pub last_jsd_q16: i32,
    pub peak_jsd_q16: i32,
}

#[repr(C)]
pub struct LexEngineRaw {
    pub geom: LexLayoutRaw,
    pub ppm: LexPpmRaw,
    pub time_evo: LexTimeRaw,
    pub bigram_counts: [[u32; 26]; 26],
    pub decoded_tokens: u32,
    pub total_chars: u32,
    pub saved_keystrokes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexDecodeCandRaw {
    pub text: [u8; LEX_VIT_MAX_TOK],
    pub lm_bits_q16: i32,
    pub channel_bits_q16: i32,
    pub total_bits_q16: i32,
    pub time_unit_id: u32,
    pub topic_fiber: u64,
    pub mode: u8,
    pub exact_match: u8,
    pub b4_state: u8,
    pub phase: u8,
    pub sem_role: u8,
    pub sem_aspect: u8,
    pub induced_aspect: u8,
    pub has_probe: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexTokenLatticeRaw {
    pub raw: [u8; LEX_VIT_MAX_TOK],
    pub cand_count: u32,
    pub lattice_pad: u32,
    pub cands: [LexDecodeCandRaw; LEX_VIT_MAX_CANDS],
}

#[repr(C)]
pub struct LexLineResultRaw {
    pub decoded_text: [u8; LEX_MAX_LINE_OUT],
    pub token_count: u32,
    pub res_pad: u32,
    pub tokens: [LexTokenLatticeRaw; LEX_MAX_LINE_TOKENS],
    pub online_bpc_q16: i32,
    pub ksr_bps: u32,
    pub sound_b4: u8,
    pub sound_force: u8,
    pub sheaf_h1_obstructions: u16,
    pub aspect_violations: u16,
    pub time_phase_shifts: u16,
    pub time_scars: u32,
    pub time_impulses: u32,
    pub time_jsd_q16: i32,
    pub topic_conflicts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LexCorpusBenchRaw {
    pub tokens_tested: u32,
    pub bytes_trained: u32,
    pub online_bpc_q16: i32,
    pub ksr_bps: u32,
    pub acc_clean_bps: u32,
    pub acc_5pct_bps: u32,
    pub acc_10pct_bps: u32,
    pub acc_15pct_bps: u32,
    pub bopo_ok: u32,
    pub bopo_total: u32,
    pub time_scars: u32,
    pub builtin_zh_syllables: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LexEvoReportRaw {
    pub start_units: u32,
    pub start_scars: u32,
    pub end_units: u32,
    pub end_scars: u32,
    pub epoch1_surviving_scars: u32,
    pub phase_shifts: u32,
    pub cold_bpc_q16: i32,
    pub warm_bpc_q16: i32,
    pub peak_jsd_q16: i32,
    pub sound_checks_ok: u32,
    pub sound_checks_total: u32,
    pub compositional_bopo_ok: u32,
    pub probed_units: u32,
    pub fibered_units: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexDisambigCaseRaw {
    pub prompt: [u8; 64],
    pub expected: [u8; 32],
    pub baseline_pred: [u8; 32],
    pub sound_pred: [u8; 32],
    pub ctx_fiber: u64,
    pub good_fiber: u64,
    pub bad_fiber: u64,
    pub h1_obstructions_caught: u32,
    pub baseline_ok: u8,
    pub sound_ok: u8,
    pub good_induced_aspect: u8,
    pub bad_induced_aspect: u8,
}

impl Default for LexDisambigCaseRaw {
    fn default() -> Self {
        Self {
            prompt: [0; 64],
            expected: [0; 32],
            baseline_pred: [0; 32],
            sound_pred: [0; 32],
            ctx_fiber: 0,
            good_fiber: 0,
            bad_fiber: 0,
            h1_obstructions_caught: 0,
            baseline_ok: 0,
            sound_ok: 0,
            good_induced_aspect: 0,
            bad_induced_aspect: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LexDisambigReportRaw {
    pub start_units_a: u32,
    pub start_units_b: u32,
    pub total_cases: u32,
    pub baseline_freq_ok: u32,
    pub sound_sheaf_ok: u32,
    pub h1_obstructions_caught: u32,
    pub fiber_overlaps_ok: u32,
    pub corpus_bytes: u32,
    pub cases: [LexDisambigCaseRaw; LEX_DISAMBIG_MAX_CASES],
}

extern "C" {
    fn lex_geom_init_qwerty(l: *mut LexLayoutRaw);
    fn lex_geom_init_colemak_dh(l: *mut LexLayoutRaw);
    fn lex_geom_adaptive_tap(
        l: *const LexLayoutRaw,
        tap_x_q16: i32,
        tap_y_q16: i32,
        prior_bits_q16: *const i32,
        out_best_score_q16: *mut i32,
    ) -> u8;

    fn lex_engine_init_blank(eng: *mut LexEngineRaw);
    fn lex_engine_init(eng: *mut LexEngineRaw);
    fn lex_engine_train(eng: *mut LexEngineRaw, buf: *const u8, len: u32) -> u64;
    fn lex_engine_decode_line(
        eng: *mut LexEngineRaw,
        line: *const u8,
        len: u32,
        learn_online: bool,
        out_res: *mut LexLineResultRaw,
    );
    fn lex_engine_decode_line_opt(
        eng: *mut LexEngineRaw,
        line: *const u8,
        len: u32,
        learn_online: bool,
        use_sound_sheaf: bool,
        out_res: *mut LexLineResultRaw,
    );
    fn lex_engine_next_key_probs(
        eng: *const LexEngineRaw,
        ctx: *const u8,
        ctx_len: u32,
        out_prob_q16: *mut i32,
        out_bits_q16: *mut i32,
    );
    fn lex_engine_eval_corpus(
        eng: *mut LexEngineRaw,
        corpus: *const u8,
        len: u32,
        seed: u64,
        out_bench: *mut LexCorpusBenchRaw,
    );
    fn lex_engine_eval_evolution(out_rep: *mut LexEvoReportRaw);
    fn lex_engine_eval_disambig(out_rep: *mut LexDisambigReportRaw);
    fn lex_engine_compare_layouts(
        eng: *const LexEngineRaw,
        opt_iters: u32,
        seed: u64,
        out_qwerty: *mut LexLayoutMetricsRaw,
        out_colemak: *mut LexLayoutMetricsRaw,
        out_opt_layout: *mut LexLayoutRaw,
        out_opt_metrics: *mut LexLayoutMetricsRaw,
    );
    fn lex_engine_schema_hash() -> u64;
    fn lex_engine_abi_sizeof() -> usize;
    fn lex_engine_arena_bytes() -> usize;
    fn lex_engine_flwa_max_bytes() -> usize;
    fn lex_engine_save_flwa(
        eng: *const LexEngineRaw,
        arena_scratch: *mut c_void,
        scratch_bytes: usize,
        out: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
    ) -> bool;
    fn lex_engine_load_flwa(
        eng: *mut LexEngineRaw,
        arena_scratch: *mut c_void,
        scratch_bytes: usize,
        inp: *const u8,
        in_len: usize,
    ) -> bool;
    fn lex_engine_selftest() -> i32;
}

struct HeapBuf<T> {
    ptr: NonNull<T>,
    layout: Layout,
}

impl<T> HeapBuf<T> {
    fn new_zeroed() -> Self {
        let layout = Layout::new::<T>();
        assert!(layout.size() > 0, "zero-sized C struct unsupported");
        // SAFETY: `layout` has non-zero size. Returned pointer is checked below.
        let raw = unsafe { alloc_zeroed(layout) as *mut T };
        let ptr = NonNull::new(raw).expect("OOM allocating LEX C struct");
        Self { ptr, layout }
    }

    fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<T> Drop for HeapBuf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated with the exact same `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) }
    }
}

struct AlignedScratch {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedScratch {
    fn new_64b(size: usize) -> Self {
        let layout = Layout::from_size_align(size.max(64), 64).expect("valid 64B arena layout");
        // SAFETY: non-zero 64B-aligned layout; pointer checked below.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("OOM allocating 64B-aligned scratch");
        Self { ptr, layout }
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr().cast::<c_void>()
    }

    fn len(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for AlignedScratch {
    fn drop(&mut self) {
        // SAFETY: allocated with the exact same `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

// SAFETY: `LexEngineRaw` holds only plain integers and fixed arrays with no thread-local state.
unsafe impl Send for LexEngine {}

#[derive(Clone, Debug)]
pub struct CandInfo {
    pub text: String,
    pub mode: &'static str,
    pub b4: &'static str,
    pub phase: &'static str,
    pub total_bits: f64,
    pub lm_bits: f64,
    pub channel_bits: f64,
    pub exact_match: bool,
    pub induced_aspect: u8,
    pub has_probe: bool,
    pub topic_fiber: u64,
}

#[derive(Clone, Debug)]
pub struct TokenLattice {
    pub raw: String,
    pub cands: Vec<CandInfo>,
}

#[derive(Clone, Debug)]
pub struct DecodeResult {
    pub decoded_text: String,
    pub bpc: f64,
    pub ksr_pct: f64,
    pub latency_us: f64,
    pub sound_b4: &'static str,
    pub sheaf_h1_obstructions: u16,
    pub aspect_violations: u16,
    pub topic_conflicts: u32,
    pub time_scars: u32,
    pub time_impulses: u32,
    pub time_jsd: f64,
    pub time_phase_shifts: u16,
    pub tokens: Vec<TokenLattice>,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub tokens_tested: u32,
    pub bytes_trained: u32,
    pub online_bpc: f64,
    pub ksr_pct: f64,
    pub acc_clean_pct: f64,
    pub acc_5pct: f64,
    pub acc_10pct: f64,
    pub acc_15pct: f64,
    pub bopo_ok: u32,
    pub bopo_total: u32,
    pub time_scars: u32,
    pub builtin_zh_syllables: u32,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct EvoReport {
    pub start_units: u32,
    pub start_scars: u32,
    pub end_units: u32,
    pub end_scars: u32,
    pub epoch1_surviving_scars: u32,
    pub phase_shifts: u32,
    pub cold_bpc: f64,
    pub warm_bpc: f64,
    pub peak_jsd: f64,
    pub sound_checks_ok: u32,
    pub sound_checks_total: u32,
    pub compositional_bopo_ok: bool,
    pub probed_units: u32,
    pub fibered_units: u32,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct DisambigCase {
    pub prompt: String,
    pub expected: String,
    pub baseline_pred: String,
    pub sound_pred: String,
    pub ctx_fiber: u64,
    pub good_fiber: u64,
    pub bad_fiber: u64,
    pub h1_obstructions_caught: u32,
    pub baseline_ok: bool,
    pub sound_ok: bool,
    pub good_induced_aspect: u8,
    pub bad_induced_aspect: u8,
}

#[derive(Clone, Debug)]
pub struct DisambigReport {
    pub start_units_a: u32,
    pub start_units_b: u32,
    pub total_cases: u32,
    pub baseline_freq_ok: u32,
    pub sound_sheaf_ok: u32,
    pub h1_obstructions_caught: u32,
    pub fiber_overlaps_ok: u32,
    pub corpus_bytes: u32,
    pub cases: Vec<DisambigCase>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct LayoutMetrics {
    pub name: String,
    pub keys: String,
    pub sfb_pct: f64,
    pub sfs_pct: f64,
    pub alt_pct: f64,
    pub inroll_pct: f64,
    pub effort: f64,
    pub total_bigrams: u64,
}

#[derive(Clone, Debug)]
pub struct LayoutComparison {
    pub qwerty: LayoutMetrics,
    pub colemak_dh: LayoutMetrics,
    pub sa_opt: LayoutMetrics,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
pub struct HeatKey {
    pub key: char,
    pub prob: f64,
    pub bits: f64,
}

pub struct LexEngine {
    raw: HeapBuf<LexEngineRaw>,
}

impl Default for LexEngine {
    fn default() -> Self {
        Self::new()
    }
}

fn b4_label(code: u8) -> &'static str {
    match code {
        1 => "F",
        2 => "T",
        3 => "TOP",
        _ => "BOT",
    }
}

fn phase_label(code: u8) -> &'static str {
    match code {
        2 => "SCAR",
        1 => "CRYS",
        _ => "IMP",
    }
}

impl LexEngine {
    fn check_abi_parity() {
        // SAFETY: pure C getters reading compile-time constants.
        let c_hash = unsafe { lex_engine_schema_hash() };
        let c_size = unsafe { lex_engine_abi_sizeof() };
        assert_eq!(
            c_hash, LEX_EXPECTED_SCHEMA_HASH,
            "FLOW SCHEMA_HASH mismatch: C=0x{c_hash:016X}, Rust=0x{LEX_EXPECTED_SCHEMA_HASH:016X}"
        );
        assert_eq!(
            c_size,
            size_of::<LexEngineRaw>(),
            "FFI ABI size mismatch: C={c_size}, Rust={}",
            size_of::<LexEngineRaw>()
        );
    }

    pub fn new() -> Self {
        Self::check_abi_parity();
        let mut raw = HeapBuf::<LexEngineRaw>::new_zeroed();
        // SAFETY: `raw.as_mut_ptr()` points to valid zero-initialized `LexEngineRaw`.
        unsafe { lex_engine_init(raw.as_mut_ptr()) };
        Self { raw }
    }

    pub fn new_blank() -> Self {
        Self::check_abi_parity();
        let mut raw = HeapBuf::<LexEngineRaw>::new_zeroed();
        // SAFETY: `raw.as_mut_ptr()` points to valid zero-initialized `LexEngineRaw`.
        unsafe { lex_engine_init_blank(raw.as_mut_ptr()) };
        Self { raw }
    }

    pub fn time_unit_count(&self) -> u32 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { (*self.raw.as_ptr()).time_evo.unit_count }
    }

    pub fn time_scar_count(&self) -> u32 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { (*self.raw.as_ptr()).time_evo.scar_count }
    }

    pub fn time_phase_shifts(&self) -> u32 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { (*self.raw.as_ptr()).time_evo.phase_shifts }
    }

    pub fn time_peak_jsd(&self) -> f64 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { ((*self.raw.as_ptr()).time_evo.peak_jsd_q16 as f64) / 65536.0 }
    }

    pub fn time_last_jsd(&self) -> f64 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { ((*self.raw.as_ptr()).time_evo.last_jsd_q16 as f64) / 65536.0 }
    }

    pub fn time_probed_and_fibered(&self) -> (u32, u32) {
        // SAFETY: shared ref to live initialized `LexEngineRaw` bounded by `LEX_TIME_MAX_UNITS`.
        unsafe {
            let te = &(*self.raw.as_ptr()).time_evo;
            let n = usize::min(te.unit_count as usize, LEX_TIME_MAX_UNITS);
            let mut probed = 0u32;
            let mut fibered = 0u32;
            for u in te.units.iter().take(n) {
                if u.probe_counts.iter().any(|&c| c > 0) {
                    probed += 1;
                }
                if u.topic_fiber != 0 {
                    fibered += 1;
                }
            }
            (probed, fibered)
        }
    }

    pub fn ppm_node_count(&self) -> u16 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { (*self.raw.as_ptr()).ppm.node_count }
    }

    pub fn ppm_total_bytes(&self) -> u32 {
        // SAFETY: shared ref to live initialized `LexEngineRaw`.
        unsafe { (*self.raw.as_ptr()).ppm.total_bytes }
    }

    pub fn schema_hash() -> u64 {
        // SAFETY: pure C getter returning `LEX_FLOW_ARENA_SCHEMA_HASH`.
        unsafe { lex_engine_schema_hash() }
    }

    pub fn abi_sizeof() -> usize {
        // SAFETY: pure C getter returning `sizeof(lex_engine_t)`.
        unsafe { lex_engine_abi_sizeof() }
    }

    pub fn arena_bytes() -> usize {
        // SAFETY: pure C getter returning `sizeof(lex_arena_t)`.
        unsafe { lex_engine_arena_bytes() }
    }

    pub fn selftest() -> bool {
        let _guard = C_STATIC_EVAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: pure C self-test with internal static buffers serialized by C_STATIC_EVAL_LOCK.
        unsafe { lex_engine_selftest() == 0 }
    }

    pub fn eval_evolution() -> EvoReport {
        let _guard = C_STATIC_EVAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut raw = LexEvoReportRaw::default();
        let t0 = Instant::now();
        // SAFETY: valid mutable pointer to `LexEvoReportRaw` serialized by C_STATIC_EVAL_LOCK.
        unsafe { lex_engine_eval_evolution(&mut raw) };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        EvoReport {
            start_units: raw.start_units,
            start_scars: raw.start_scars,
            end_units: raw.end_units,
            end_scars: raw.end_scars,
            epoch1_surviving_scars: raw.epoch1_surviving_scars,
            phase_shifts: raw.phase_shifts,
            cold_bpc: (raw.cold_bpc_q16 as f64) / 65536.0,
            warm_bpc: (raw.warm_bpc_q16 as f64) / 65536.0,
            peak_jsd: (raw.peak_jsd_q16 as f64) / 65536.0,
            sound_checks_ok: raw.sound_checks_ok,
            sound_checks_total: raw.sound_checks_total,
            compositional_bopo_ok: raw.compositional_bopo_ok == 1,
            probed_units: raw.probed_units,
            fibered_units: raw.fibered_units,
            elapsed_ms,
        }
    }

    pub fn eval_disambig() -> DisambigReport {
        let _guard = C_STATIC_EVAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut raw = LexDisambigReportRaw::default();
        let t0 = Instant::now();
        // SAFETY: valid mutable pointer to `LexDisambigReportRaw` serialized by C_STATIC_EVAL_LOCK.
        unsafe { lex_engine_eval_disambig(&mut raw) };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let n = usize::min(raw.total_cases as usize, LEX_DISAMBIG_MAX_CASES);
        let mut cases = Vec::with_capacity(n);
        for c in raw.cases.iter().take(n) {
            cases.push(DisambigCase {
                prompt: cbuf_to_string(&c.prompt),
                expected: cbuf_to_string(&c.expected),
                baseline_pred: cbuf_to_string(&c.baseline_pred),
                sound_pred: cbuf_to_string(&c.sound_pred),
                ctx_fiber: c.ctx_fiber,
                good_fiber: c.good_fiber,
                bad_fiber: c.bad_fiber,
                h1_obstructions_caught: c.h1_obstructions_caught,
                baseline_ok: c.baseline_ok != 0,
                sound_ok: c.sound_ok != 0,
                good_induced_aspect: c.good_induced_aspect,
                bad_induced_aspect: c.bad_induced_aspect,
            });
        }
        DisambigReport {
            start_units_a: raw.start_units_a,
            start_units_b: raw.start_units_b,
            total_cases: raw.total_cases,
            baseline_freq_ok: raw.baseline_freq_ok,
            sound_sheaf_ok: raw.sound_sheaf_ok,
            h1_obstructions_caught: raw.h1_obstructions_caught,
            fiber_overlaps_ok: raw.fiber_overlaps_ok,
            corpus_bytes: raw.corpus_bytes,
            cases,
            elapsed_ms,
        }
    }

    pub fn save_flwa(&self) -> Result<Vec<u8>, String> {
        let scratch_sz = Self::arena_bytes();
        // SAFETY: pure C getter returning max encoded bytes.
        let max_out = unsafe { lex_engine_flwa_max_bytes() };
        let mut scratch = AlignedScratch::new_64b(scratch_sz);
        let mut out = vec![0u8; max_out];
        let mut out_len = 0usize;
        // SAFETY: `self.raw` valid, `scratch` is 64B-aligned of exact size, `out` has `max_out` cap.
        let ok = unsafe {
            lex_engine_save_flwa(
                self.raw.as_ptr(),
                scratch.as_mut_ptr(),
                scratch.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            )
        };
        if !ok {
            return Err("lex_engine_save_flwa failed".to_string());
        }
        out.truncate(out_len);
        Ok(out)
    }

    pub fn load_flwa(&mut self, bytes: &[u8]) -> Result<(), String> {
        let scratch_sz = Self::arena_bytes();
        let mut scratch = AlignedScratch::new_64b(scratch_sz);
        // SAFETY: `self.raw` valid, `scratch` 64B-aligned, `bytes` slice valid for `bytes.len()`.
        let ok = unsafe {
            lex_engine_load_flwa(
                self.raw.as_mut_ptr(),
                scratch.as_mut_ptr(),
                scratch.len(),
                bytes.as_ptr(),
                bytes.len(),
            )
        };
        if !ok {
            return Err("invalid or corrupt FLOW FLWA snapshot / SCHEMA_HASH mismatch".to_string());
        }
        Ok(())
    }

    pub fn train_bits_q16(&mut self, bytes: &[u8]) -> u64 {
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        // SAFETY: slice pointer valid for `len` bytes.
        unsafe { lex_engine_train(self.raw.as_mut_ptr(), bytes.as_ptr(), len) }
    }

    pub fn train(&mut self, bytes: &[u8]) -> f64 {
        (self.train_bits_q16(bytes) as f64) / 65536.0
    }

    pub fn decode_line(&mut self, input: &str, learn_online: bool) -> DecodeResult {
        self.decode_line_opt(input, learn_online, true)
    }

    pub fn decode_line_opt(
        &mut self,
        input: &str,
        learn_online: bool,
        use_sound_sheaf: bool,
    ) -> DecodeResult {
        let mut res = HeapBuf::<LexLineResultRaw>::new_zeroed();
        let bytes = input.as_bytes();
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        let t0 = Instant::now();
        // SAFETY: valid pointers; `res` is dedicated heap buffer.
        unsafe {
            lex_engine_decode_line_opt(
                self.raw.as_mut_ptr(),
                bytes.as_ptr(),
                len,
                learn_online,
                use_sound_sheaf,
                res.as_mut_ptr(),
            );
        }
        let latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        // SAFETY: C initialized `res` fields up to `token_count <= LEX_MAX_LINE_TOKENS`.
        unsafe {
            let r = &*res.as_ptr();
            let decoded_text = cbuf_to_string(&r.decoded_text);
            let n_tok = usize::min(r.token_count as usize, LEX_MAX_LINE_TOKENS);
            let mut tokens = Vec::with_capacity(n_tok);
            for lt in r.tokens.iter().take(n_tok) {
                let raw_str = cbuf_to_string(&lt.raw);
                let n_c = usize::min(lt.cand_count as usize, LEX_VIT_MAX_CANDS);
                let mut cands = Vec::with_capacity(n_c);
                for c in lt.cands.iter().take(n_c) {
                    let mode = match c.mode {
                        1 => "zh_bopo",
                        2 => "raw_oov",
                        _ => "en_code",
                    };
                    cands.push(CandInfo {
                        text: cbuf_to_string(&c.text),
                        mode,
                        b4: b4_label(c.b4_state),
                        phase: phase_label(c.phase),
                        total_bits: (c.total_bits_q16 as f64) / 65536.0,
                        lm_bits: (c.lm_bits_q16 as f64) / 65536.0,
                        channel_bits: (c.channel_bits_q16 as f64) / 65536.0,
                        exact_match: c.exact_match != 0,
                        induced_aspect: c.induced_aspect,
                        has_probe: c.has_probe != 0,
                        topic_fiber: c.topic_fiber,
                    });
                }
                tokens.push(TokenLattice { raw: raw_str, cands });
            }
            DecodeResult {
                decoded_text,
                bpc: (r.online_bpc_q16 as f64) / 65536.0,
                ksr_pct: (r.ksr_bps as f64) / 100.0,
                latency_us,
                sound_b4: b4_label(r.sound_b4),
                sheaf_h1_obstructions: r.sheaf_h1_obstructions,
                aspect_violations: r.aspect_violations,
                topic_conflicts: r.topic_conflicts,
                time_scars: r.time_scars,
                time_impulses: r.time_impulses,
                time_jsd: (r.time_jsd_q16 as f64) / 65536.0,
                time_phase_shifts: r.time_phase_shifts,
                tokens,
            }
        }
    }

    pub fn next_key_heat(&self, ctx: &str) -> Vec<HeatKey> {
        let mut probs = [0i32; 128];
        let mut bits = [0i32; 128];
        let bytes = ctx.as_bytes();
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        // SAFETY: output arrays have exact length 128.
        unsafe {
            lex_engine_next_key_probs(
                self.raw.as_ptr(),
                bytes.as_ptr(),
                len,
                probs.as_mut_ptr(),
                bits.as_mut_ptr(),
            );
        }
        let mut keys = Vec::with_capacity(26);
        for b in b'a'..=b'z' {
            let idx = b as usize;
            keys.push(HeatKey {
                key: b as char,
                prob: (probs[idx] as f64) / 65536.0,
                bits: (bits[idx] as f64) / 65536.0,
            });
        }
        keys.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        keys
    }

    pub fn adaptive_tap_char(&self, tap_x_mm: f64, tap_y_mm: f64, ctx: &str) -> (char, f64) {
        let mut probs = [0i32; 128];
        let mut bits = [0i32; 128];
        let bytes = ctx.as_bytes();
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        let mut best_score = 0i32;
        let x_q16 = (tap_x_mm * 65536.0).round() as i32;
        let y_q16 = (tap_y_mm * 65536.0).round() as i32;
        // SAFETY: valid engine pointer and 128-element stack arrays.
        let ch = unsafe {
            let eng = &*self.raw.as_ptr();
            lex_engine_next_key_probs(
                self.raw.as_ptr(),
                bytes.as_ptr(),
                len,
                probs.as_mut_ptr(),
                bits.as_mut_ptr(),
            );
            lex_geom_adaptive_tap(&eng.geom, x_q16, y_q16, bits.as_ptr(), &mut best_score)
        };
        (ch as char, (best_score as f64) / 65536.0)
    }

    pub fn eval_corpus(&mut self, external_corpus: Option<&[u8]>, seed: u64) -> BenchReport {
        let mut raw_bench = LexCorpusBenchRaw::default();
        let (ptr, len) = match external_corpus {
            Some(buf) => (buf.as_ptr(), u32::try_from(buf.len()).unwrap_or(u32::MAX)),
            None => (ptr::null(), 0u32),
        };
        let t0 = Instant::now();
        // SAFETY: `ptr` is either null (`len == 0`) or valid for `len` bytes.
        unsafe {
            lex_engine_eval_corpus(self.raw.as_mut_ptr(), ptr, len, seed, &mut raw_bench);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        BenchReport {
            tokens_tested: raw_bench.tokens_tested,
            bytes_trained: raw_bench.bytes_trained,
            online_bpc: (raw_bench.online_bpc_q16 as f64) / 65536.0,
            ksr_pct: (raw_bench.ksr_bps as f64) / 100.0,
            acc_clean_pct: (raw_bench.acc_clean_bps as f64) / 100.0,
            acc_5pct: (raw_bench.acc_5pct_bps as f64) / 100.0,
            acc_10pct: (raw_bench.acc_10pct_bps as f64) / 100.0,
            acc_15pct: (raw_bench.acc_15pct_bps as f64) / 100.0,
            bopo_ok: raw_bench.bopo_ok,
            bopo_total: raw_bench.bopo_total,
            time_scars: raw_bench.time_scars,
            builtin_zh_syllables: raw_bench.builtin_zh_syllables,
            elapsed_ms,
        }
    }

    pub fn compare_layouts(&self, opt_iters: u32, seed: u64) -> LayoutComparison {
        let mut qw_raw = LexLayoutMetricsRaw::default();
        let mut cm_raw = LexLayoutMetricsRaw::default();
        let mut opt_m_raw = LexLayoutMetricsRaw::default();
        let mut qw_layout = HeapBuf::<LexLayoutRaw>::new_zeroed();
        let mut cm_layout = HeapBuf::<LexLayoutRaw>::new_zeroed();
        let mut opt_layout = HeapBuf::<LexLayoutRaw>::new_zeroed();
        let t0 = Instant::now();
        // SAFETY: all pointers are valid and disjoint.
        unsafe {
            lex_geom_init_qwerty(qw_layout.as_mut_ptr());
            lex_geom_init_colemak_dh(cm_layout.as_mut_ptr());
            lex_engine_compare_layouts(
                self.raw.as_ptr(),
                opt_iters,
                seed,
                &mut qw_raw,
                &mut cm_raw,
                opt_layout.as_mut_ptr(),
                &mut opt_m_raw,
            );
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            LayoutComparison {
                qwerty: layout_to_metrics(&*qw_layout.as_ptr(), &qw_raw),
                colemak_dh: layout_to_metrics(&*cm_layout.as_ptr(), &cm_raw),
                sa_opt: layout_to_metrics(&*opt_layout.as_ptr(), &opt_m_raw),
                elapsed_ms,
            }
        }
    }
}

fn cbuf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn layout_to_metrics(l: &LexLayoutRaw, m: &LexLayoutMetricsRaw) -> LayoutMetrics {
    let name = CStr::from_bytes_until_nul(&l.name)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| cbuf_to_string(&l.name));
    let keys: String = l.key_ch.iter().map(|&b| b as char).collect();
    LayoutMetrics {
        name,
        keys,
        sfb_pct: (m.sfb_bps as f64) / 100.0,
        sfs_pct: (m.sfs_bps as f64) / 100.0,
        alt_pct: (m.alt_bps as f64) / 100.0,
        inroll_pct: (m.inroll_bps as f64) / 100.0,
        effort: (m.effort_q16 as f64) / 65536.0,
        total_bigrams: m.total_bigrams,
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl DecodeResult {
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(512);
        let _ = write!(
            s,
            "{{\"decoded\":{},\"bpc\":{:.3},\"ksr_pct\":{:.2},\"latency_us\":{:.2},\"sound_b4\":{},\"h1_obs\":{},\"topic_conflicts\":{},\"aspect_viol\":{},\"scars\":{},\"impulses\":{},\"jsd\":{:.3},\"phase_shifts\":{},\"tokens\":[",
            json_escape(&self.decoded_text),
            self.bpc,
            self.ksr_pct,
            self.latency_us,
            json_escape(self.sound_b4),
            self.sheaf_h1_obstructions,
            self.topic_conflicts,
            self.aspect_violations,
            self.time_scars,
            self.time_impulses,
            self.time_jsd,
            self.time_phase_shifts
        );
        for (i, tok) in self.tokens.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{{\"raw\":{},\"cands\":[", json_escape(&tok.raw));
            for (j, c) in tok.cands.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"text\":{},\"mode\":{},\"b4\":{},\"phase\":{},\"induced_aspect\":{},\"has_probe\":{},\"fiber\":\"0x{:016X}\",\"total_bits\":{:.3},\"lm_bits\":{:.3},\"channel_bits\":{:.3},\"exact\":{}}}",
                    json_escape(&c.text),
                    json_escape(c.mode),
                    json_escape(c.b4),
                    json_escape(c.phase),
                    c.induced_aspect,
                    c.has_probe,
                    c.topic_fiber,
                    c.total_bits,
                    c.lm_bits,
                    c.channel_bits,
                    c.exact_match
                );
            }
            s.push_str("]}");
        }
        s.push_str("]}");
        s
    }
}

impl DisambigReport {
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(1024);
        let _ = write!(
            s,
            "{{\"start_units_a\":{},\"start_units_b\":{},\"total_cases\":{},\"baseline_freq_ok\":{},\"sound_sheaf_ok\":{},\"h1_obstructions_caught\":{},\"fiber_overlaps_ok\":{},\"corpus_bytes\":{},\"elapsed_ms\":{:.2},\"cases\":[",
            self.start_units_a,
            self.start_units_b,
            self.total_cases,
            self.baseline_freq_ok,
            self.sound_sheaf_ok,
            self.h1_obstructions_caught,
            self.fiber_overlaps_ok,
            self.corpus_bytes,
            self.elapsed_ms
        );
        for (i, c) in self.cases.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"prompt\":{},\"expected\":{},\"baseline_pred\":{},\"sound_pred\":{},\"baseline_ok\":{},\"sound_ok\":{},\"h1_caught\":{},\"good_aspect\":{},\"bad_aspect\":{},\"ctx_fiber\":\"0x{:016X}\",\"good_fiber\":\"0x{:016X}\",\"bad_fiber\":\"0x{:016X}\"}}",
                json_escape(&c.prompt),
                json_escape(&c.expected),
                json_escape(&c.baseline_pred),
                json_escape(&c.sound_pred),
                c.baseline_ok,
                c.sound_ok,
                c.h1_obstructions_caught,
                c.good_induced_aspect,
                c.bad_induced_aspect,
                c.ctx_fiber,
                c.good_fiber,
                c.bad_fiber
            );
        }
        s.push_str("]}");
        s
    }
}

impl BenchReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"tokens_tested\":{},\"bytes_trained\":{},\"online_bpc\":{:.3},\"ksr_pct\":{:.2},\"acc_clean_pct\":{:.2},\"acc_5pct\":{:.2},\"acc_10pct\":{:.2},\"acc_15pct\":{:.2},\"bopo_ok\":{},\"bopo_total\":{},\"time_scars\":{},\"builtin_zh_syllables\":{},\"elapsed_ms\":{:.2}}}",
            self.tokens_tested,
            self.bytes_trained,
            self.online_bpc,
            self.ksr_pct,
            self.acc_clean_pct,
            self.acc_5pct,
            self.acc_10pct,
            self.acc_15pct,
            self.bopo_ok,
            self.bopo_total,
            self.time_scars,
            self.builtin_zh_syllables,
            self.elapsed_ms
        )
    }
}

impl LayoutMetrics {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"name\":{},\"keys\":{},\"sfb_pct\":{:.2},\"sfs_pct\":{:.2},\"alt_pct\":{:.2},\"inroll_pct\":{:.2},\"effort\":{:.4},\"total_bigrams\":{}}}",
            json_escape(&self.name),
            json_escape(&self.keys),
            self.sfb_pct,
            self.sfs_pct,
            self.alt_pct,
            self.inroll_pct,
            self.effort,
            self.total_bigrams
        )
    }
}

impl LayoutComparison {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"qwerty\":{},\"colemak_dh\":{},\"sa_opt\":{},\"elapsed_ms\":{:.2}}}",
            self.qwerty.to_json(),
            self.colemak_dh.to_json(),
            self.sa_opt.to_json(),
            self.elapsed_ms
        )
    }
}
