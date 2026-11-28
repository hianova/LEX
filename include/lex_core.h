/* SPDX-License-Identifier: MIT */
#ifndef LEX_CORE_H
#define LEX_CORE_H

#include "lex_bopomofo.h"
#include "lex_geom.h"
#include "lex_ppm.h"
#include "lex_sound.h"
#include "lex_time.h"
#include "lex_viterbi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX v2 Unified `SOUND x Time` Engine on FLOW (`lex_core`)
 * ============================================================================ */

#define LEX_MAX_LINE_TOKENS    32u
#define LEX_MAX_LINE_OUT       512u
#define LEX_DISAMBIG_MAX_CASES 16u

typedef struct {
    lex_layout_t geom;
    lex_ppm_t    ppm;
    lex_time_t   time_evo;
    uint32_t     bigram_counts[26][26];
    uint32_t     decoded_tokens;
    uint32_t     total_chars;
    uint32_t     saved_keystrokes;
} lex_engine_t;

typedef struct {
    char              raw[LEX_VIT_MAX_TOK];
    uint32_t          cand_count;
    uint32_t          lattice_pad;
    lex_decode_cand_t cands[LEX_VIT_MAX_CANDS];
} lex_token_lattice_t;

typedef struct {
    char                decoded_text[LEX_MAX_LINE_OUT];
    uint32_t            token_count;
    uint32_t            res_pad;
    lex_token_lattice_t tokens[LEX_MAX_LINE_TOKENS];
    int32_t             online_bpc_q16;
    uint32_t            ksr_bps;
    uint8_t             sound_b4;
    uint8_t             sound_force;
    uint16_t            sheaf_h1_obstructions;
    uint16_t            aspect_violations;
    uint16_t            time_phase_shifts;
    uint32_t            time_scars;
    uint32_t            time_impulses;
    int32_t             time_jsd_q16;
    uint32_t            topic_conflicts;
} lex_line_result_t;

typedef struct {
    uint32_t tokens_tested;
    uint32_t bytes_trained;
    int32_t  online_bpc_q16;
    uint32_t ksr_bps;
    uint32_t acc_clean_bps;
    uint32_t acc_5pct_bps;
    uint32_t acc_10pct_bps;
    uint32_t acc_15pct_bps;
    uint32_t bopo_ok;
    uint32_t bopo_total;
    uint32_t time_scars;
    uint32_t builtin_zh_syllables;
} lex_corpus_bench_t;

typedef struct {
    uint32_t start_units;
    uint32_t start_scars;
    uint32_t end_units;
    uint32_t end_scars;
    uint32_t epoch1_surviving_scars;
    uint32_t phase_shifts;
    int32_t  cold_bpc_q16;
    int32_t  warm_bpc_q16;
    int32_t  peak_jsd_q16;
    uint32_t sound_checks_ok;
    uint32_t sound_checks_total;
    uint32_t compositional_bopo_ok;
    uint32_t probed_units;
    uint32_t fibered_units;
} lex_evo_report_t;

typedef struct {
    char     prompt[64];
    char     expected[32];
    char     baseline_pred[32];
    char     sound_pred[32];
    uint64_t ctx_fiber;
    uint64_t good_fiber;
    uint64_t bad_fiber;
    uint32_t h1_obstructions_caught;
    uint8_t  baseline_ok;
    uint8_t  sound_ok;
    uint8_t  good_induced_aspect;
    uint8_t  bad_induced_aspect;
} lex_disambig_case_t;

typedef struct {
    uint32_t            start_units_a;
    uint32_t            start_units_b;
    uint32_t            total_cases;
    uint32_t            baseline_freq_ok;
    uint32_t            sound_sheaf_ok;
    uint32_t            h1_obstructions_caught;
    uint32_t            fiber_overlaps_ok;
    uint32_t            corpus_bytes;
    lex_disambig_case_t cases[LEX_DISAMBIG_MAX_CASES];
} lex_disambig_report_t;

/** Initialize strictly blank-slate engine (0 words, 0 scars, 0 PPM bytes). */
void lex_engine_init_blank(lex_engine_t *eng);

/** Initialize engine cleanly via causal bootstrap stream replay (zero hardcoded phrases). */
void lex_engine_init(lex_engine_t *eng);

/** Incrementally train online PPM-D + Time ΔMDL + bigram table on `buf[0..len-1]`. */
uint64_t lex_engine_train(lex_engine_t *eng, const uint8_t *buf, uint32_t len);

/** Decode line with Viterbi MAP + SOUND Sheaf H^1 / Vendler Aspect + Time telemetry. */
void lex_engine_decode_line(lex_engine_t *eng,
                            const uint8_t *line,
                            uint32_t len,
                            bool learn_online,
                            lex_line_result_t *out_res);

/** Decode line with explicit toggle for SOUND Sheaf H^1 + probe disambiguation. */
void lex_engine_decode_line_opt(lex_engine_t *eng,
                                const uint8_t *line,
                                uint32_t len,
                                bool learn_online,
                                bool use_sound_sheaf,
                                lex_line_result_t *out_res);

/** Query normalized next-key heatmap probabilities (Q16 summing to 65536) and log2 bits. */
void lex_engine_next_key_probs(const lex_engine_t *eng,
                               const uint8_t *ctx,
                               uint32_t ctx_len,
                               int32_t out_prob_q16[128],
                               int32_t out_bits_q16[128]);

/** Run full built-in or external corpus benchmark (BPC, KSR, 0/5/10/15% noise, zero-switch ZH+EN). */
void lex_engine_eval_corpus(lex_engine_t *eng,
                            const uint8_t *corpus,
                            uint32_t len,
                            uint64_t seed,
                            lex_corpus_bench_t *out_bench);

/** Run strictly blank-slate Time (ΔMDL/Scars/JSD) x SOUND (B4/H1/Vendler) evolution evaluation. */
void lex_engine_eval_evolution(lex_evo_report_t *out_rep);

/** Run controlled blank-slate blind A/B homophone disambiguation benchmark. */
void lex_engine_eval_disambig(lex_disambig_report_t *out_rep);

/** Run layout optimization comparing QWERTY, Colemak-DH, and SEARU-optimized layout. */
void lex_engine_compare_layouts(const lex_engine_t *eng,
                                uint32_t opt_iters,
                                uint64_t seed,
                                lex_layout_metrics_t *out_qwerty,
                                lex_layout_metrics_t *out_colemak,
                                lex_layout_t *out_opt_layout,
                                lex_layout_metrics_t *out_opt_metrics);

/** Return FLOW SCHEMA_HASH tying spec/lex_arena.fspec to compiled C17 & Rust ABIs. */
uint64_t lex_engine_schema_hash(void);

/** Return sizeof(lex_engine_t) for cross-language FFI layout assertions. */
size_t lex_engine_abi_sizeof(void);

/** Return required scratch size (bytes, 64B-aligned) for reentrant FLWA save/load. */
size_t lex_engine_arena_bytes(void);

/** Return worst-case encoded FLWA output buffer size in bytes. */
size_t lex_engine_flwa_max_bytes(void);

/** Serialize engine state (geom + bigrams + PPM-D + Time Scars) into FLOW "FLWA" format. */
bool lex_engine_save_flwa(const lex_engine_t *eng,
                          void *arena_scratch,
                          size_t scratch_bytes,
                          uint8_t *out,
                          size_t out_cap,
                          size_t *out_len);

/** Restore engine state from FLOW "FLWA" snapshot, verifying magic, SCHEMA_HASH & PPM trie. */
bool lex_engine_load_flwa(lex_engine_t *eng,
                          void *arena_scratch,
                          size_t scratch_bytes,
                          const uint8_t *in,
                          size_t in_len);

/** Full C17 + FLOW + SOUND + Time self-test (0 = PASS). */
int lex_engine_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_CORE_H */
