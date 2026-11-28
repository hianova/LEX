/* SPDX-License-Identifier: MIT */
#include "lex_core.h"

/* Freestanding wasm32 wrapper (`-nostdlib`, zero libc, zero heap malloc). */

static lex_engine_t g_lex_eng;
static lex_line_result_t g_line_res;
static char g_in_buf[4096];
static char g_out_buf[16384];
static uint32_t g_out_len = 0u;
static bool g_init_done = false;

#if defined(__wasm32__)
void *memset(void *dst, int c, size_t n);
void *memcpy(void *dst, const void *src, size_t n);
unsigned __int128 __multi3(unsigned __int128 a, unsigned __int128 b);

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t b = (uint8_t)c;
    for (size_t i = 0u; i < n; ++i) p[i] = b;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0u; i < n; ++i) d[i] = s[i];
    return dst;
}

unsigned __int128 __multi3(unsigned __int128 a, unsigned __int128 b) {
    uint64_t al = (uint64_t)a, ah = (uint64_t)(a >> 64U);
    uint64_t bl = (uint64_t)b, bh = (uint64_t)(b >> 64U);
    uint64_t a0 = (uint32_t)al, a1 = al >> 32U;
    uint64_t b0 = (uint32_t)bl, b1 = bl >> 32U;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32U) + (uint32_t)p01 + (uint32_t)p10;
    uint64_t lo = (p00 & UINT64_C(0xFFFFFFFF)) | (mid << 32U);
    uint64_t hi = (mid >> 32U) + (p01 >> 32U) + (p10 >> 32U) + p11 + (al * bh) + (ah * bl);
    return ((unsigned __int128)hi << 64U) | (unsigned __int128)lo;
}
#endif

typedef struct {
    char *buf;
    uint32_t pos;
    uint32_t cap;
} wj_t;

static void wj_ch(wj_t *j, char c) {
    if (j->pos + 1u < j->cap) j->buf[j->pos++] = c;
}
static void wj_raw(wj_t *j, const char *s) {
    if (!s) return;
    for (uint32_t i = 0u; s[i]; ++i) wj_ch(j, s[i]);
}
static void wj_json_str(wj_t *j, const char *s) {
    wj_ch(j, '"');
    if (s) {
        for (uint32_t i = 0u; s[i]; ++i) {
            uint8_t c = (uint8_t)s[i];
            if (c == '"' || c == '\\') { wj_ch(j, '\\'); wj_ch(j, (char)c); }
            else if (c == '\n') wj_raw(j, "\\n");
            else if (c >= 0x20u) wj_ch(j, (char)c);
        }
    }
    wj_ch(j, '"');
}
static void wj_i64(wj_t *j, int64_t v) {
    if (v < 0) { wj_ch(j, '-'); v = -v; }
    char d[24];
    uint32_t n = 0u;
    uint64_t uv = (uint64_t)v;
    do { d[n++] = (char)('0' + (uv % UINT64_C(10))); uv /= UINT64_C(10); } while (uv > 0u && n < 24u);
    while (n > 0u) wj_ch(j, d[--n]);
}
static void wj_hex64(wj_t *j, uint64_t v) {
    static const char kHex[] = "0123456789ABCDEF";
    wj_raw(j, "\"0x");
    for (int shift = 60; shift >= 0; shift -= 4) {
        wj_ch(j, kHex[(uint32_t)((v >> (uint32_t)shift) & UINT64_C(0xF))]);
    }
    wj_ch(j, '"');
}
static void wj_finish(wj_t *j) {
    if (j->pos < j->cap) j->buf[j->pos] = '\0';
    else j->buf[j->cap - 1u] = '\0';
    g_out_len = j->pos;
}

uint32_t lex_wasm_init(void) {
    lex_engine_init(&g_lex_eng);
    g_init_done = true;
    return (lex_engine_selftest() == 0) ? 1u : 0u;
}

char *lex_wasm_input_ptr(void) { return g_in_buf; }
uint32_t lex_wasm_input_cap(void) { return (uint32_t)sizeof(g_in_buf); }
const char *lex_wasm_output_ptr(void) { return g_out_buf; }
uint32_t lex_wasm_output_len(void) { return g_out_len; }
uint32_t lex_wasm_schema_hash_lo(void) { return (uint32_t)(lex_engine_schema_hash() & UINT64_C(0xFFFFFFFF)); }
uint32_t lex_wasm_schema_hash_hi(void) { return (uint32_t)(lex_engine_schema_hash() >> 32U); }

uint32_t lex_wasm_train(uint32_t len) {
    if (!g_init_done) lex_wasm_init();
    uint32_t n = (len < sizeof(g_in_buf)) ? len : (uint32_t)(sizeof(g_in_buf) - 1u);
    lex_engine_train(&g_lex_eng, (const uint8_t *)g_in_buf, n);
    return g_lex_eng.ppm.total_bytes;
}

uint32_t lex_wasm_decode_line_json(uint32_t len, uint32_t learn_online) {
    if (!g_init_done) lex_wasm_init();
    uint32_t n = (len < sizeof(g_in_buf)) ? len : (uint32_t)(sizeof(g_in_buf) - 1u);
    lex_engine_decode_line(&g_lex_eng, (const uint8_t *)g_in_buf, n, learn_online != 0u, &g_line_res);

    wj_t j = { g_out_buf, 0u, sizeof(g_out_buf) };
    wj_raw(&j, "{\"decoded\":");
    wj_json_str(&j, g_line_res.decoded_text);
    wj_raw(&j, ",\"bpc_x100\":");
    wj_i64(&j, ((int64_t)g_line_res.online_bpc_q16 * INT64_C(100)) >> 16);
    wj_raw(&j, ",\"ksr_bps\":");
    wj_i64(&j, (int64_t)g_line_res.ksr_bps);
    wj_raw(&j, ",\"ppm_bytes\":");
    wj_i64(&j, (int64_t)g_lex_eng.ppm.total_bytes);
    wj_raw(&j, ",\"sound_b4\":");
    wj_i64(&j, (int64_t)g_line_res.sound_b4);
    wj_raw(&j, ",\"h1_obs\":");
    wj_i64(&j, (int64_t)g_line_res.sheaf_h1_obstructions);
    wj_raw(&j, ",\"topic_conflicts\":");
    wj_i64(&j, (int64_t)g_line_res.topic_conflicts);
    wj_raw(&j, ",\"aspect_viol\":");
    wj_i64(&j, (int64_t)g_line_res.aspect_violations);
    wj_raw(&j, ",\"scars\":");
    wj_i64(&j, (int64_t)g_line_res.time_scars);
    wj_raw(&j, ",\"impulses\":");
    wj_i64(&j, (int64_t)g_line_res.time_impulses);
    wj_raw(&j, ",\"jsd_x100\":");
    wj_i64(&j, ((int64_t)g_line_res.time_jsd_q16 * INT64_C(100)) >> 16);
    wj_raw(&j, ",\"peak_jsd_x100\":");
    wj_i64(&j, ((int64_t)g_lex_eng.time_evo.peak_jsd_q16 * INT64_C(100)) >> 16);
    wj_raw(&j, ",\"phase_shifts\":");
    wj_i64(&j, (int64_t)g_line_res.time_phase_shifts);
    wj_raw(&j, ",\"tokens\":[");
    for (uint32_t t = 0u; t < g_line_res.token_count; ++t) {
        const lex_token_lattice_t *tl = &g_line_res.tokens[t];
        if (t > 0u) wj_ch(&j, ',');
        wj_raw(&j, "{\"raw\":"); wj_json_str(&j, tl->raw);
        wj_raw(&j, ",\"cands\":[");
        for (uint32_t c = 0u; c < tl->cand_count; ++c) {
            const lex_decode_cand_t *dc = &tl->cands[c];
            if (c > 0u) wj_ch(&j, ',');
            wj_raw(&j, "{\"text\":"); wj_json_str(&j, dc->text);
            wj_raw(&j, ",\"mode\":"); wj_i64(&j, (int64_t)dc->mode);
            wj_raw(&j, ",\"b4\":"); wj_i64(&j, (int64_t)dc->b4_state);
            wj_raw(&j, ",\"phase\":"); wj_i64(&j, (int64_t)dc->phase);
            wj_raw(&j, ",\"induced_aspect\":"); wj_i64(&j, (int64_t)dc->induced_aspect);
            wj_raw(&j, ",\"has_probe\":"); wj_i64(&j, (int64_t)dc->has_probe);
            wj_raw(&j, ",\"fiber\":"); wj_hex64(&j, dc->topic_fiber);
            wj_raw(&j, ",\"lm_x100\":"); wj_i64(&j, ((int64_t)dc->lm_bits_q16 * INT64_C(100)) >> 16);
            wj_raw(&j, ",\"ch_x100\":"); wj_i64(&j, ((int64_t)dc->channel_bits_q16 * INT64_C(100)) >> 16);
            wj_raw(&j, ",\"tot_x100\":"); wj_i64(&j, ((int64_t)dc->total_bits_q16 * INT64_C(100)) >> 16);
            wj_ch(&j, '}');
        }
        wj_raw(&j, "]}");
    }
    wj_raw(&j, "]}");
    wj_finish(&j);
    return g_out_len;
}

uint32_t lex_wasm_eval_disambig_json(void) {
    static lex_disambig_report_t rep;
    lex_engine_eval_disambig(&rep);
    wj_t j = { g_out_buf, 0u, sizeof(g_out_buf) };
    wj_raw(&j, "{\"start_units_a\":"); wj_i64(&j, (int64_t)rep.start_units_a);
    wj_raw(&j, ",\"start_units_b\":"); wj_i64(&j, (int64_t)rep.start_units_b);
    wj_raw(&j, ",\"total_cases\":"); wj_i64(&j, (int64_t)rep.total_cases);
    wj_raw(&j, ",\"baseline_freq_ok\":"); wj_i64(&j, (int64_t)rep.baseline_freq_ok);
    wj_raw(&j, ",\"sound_sheaf_ok\":"); wj_i64(&j, (int64_t)rep.sound_sheaf_ok);
    wj_raw(&j, ",\"h1_obstructions_caught\":"); wj_i64(&j, (int64_t)rep.h1_obstructions_caught);
    wj_raw(&j, ",\"fiber_overlaps_ok\":"); wj_i64(&j, (int64_t)rep.fiber_overlaps_ok);
    wj_raw(&j, ",\"corpus_bytes\":"); wj_i64(&j, (int64_t)rep.corpus_bytes);
    wj_raw(&j, ",\"cases\":[");
    for (uint32_t i = 0u; i < rep.total_cases && i < LEX_DISAMBIG_MAX_CASES; ++i) {
        const lex_disambig_case_t *c = &rep.cases[i];
        if (i > 0u) wj_ch(&j, ',');
        wj_raw(&j, "{\"prompt\":"); wj_json_str(&j, c->prompt);
        wj_raw(&j, ",\"expected\":"); wj_json_str(&j, c->expected);
        wj_raw(&j, ",\"baseline_pred\":"); wj_json_str(&j, c->baseline_pred);
        wj_raw(&j, ",\"sound_pred\":"); wj_json_str(&j, c->sound_pred);
        wj_raw(&j, ",\"baseline_ok\":"); wj_i64(&j, (int64_t)c->baseline_ok);
        wj_raw(&j, ",\"sound_ok\":"); wj_i64(&j, (int64_t)c->sound_ok);
        wj_raw(&j, ",\"h1_caught\":"); wj_i64(&j, (int64_t)c->h1_obstructions_caught);
        wj_raw(&j, ",\"good_aspect\":"); wj_i64(&j, (int64_t)c->good_induced_aspect);
        wj_raw(&j, ",\"bad_aspect\":"); wj_i64(&j, (int64_t)c->bad_induced_aspect);
        wj_raw(&j, ",\"ctx_fiber\":"); wj_hex64(&j, c->ctx_fiber);
        wj_raw(&j, ",\"good_fiber\":"); wj_hex64(&j, c->good_fiber);
        wj_raw(&j, ",\"bad_fiber\":"); wj_hex64(&j, c->bad_fiber);
        wj_ch(&j, '}');
    }
    wj_raw(&j, "]}");
    wj_finish(&j);
    return g_out_len;
}

uint32_t lex_wasm_eval_evolution_json(void) {
    static lex_evo_report_t ev;
    lex_engine_eval_evolution(&ev);
    wj_t j = { g_out_buf, 0u, sizeof(g_out_buf) };
    wj_raw(&j, "{\"start_units\":"); wj_i64(&j, (int64_t)ev.start_units);
    wj_raw(&j, ",\"end_units\":"); wj_i64(&j, (int64_t)ev.end_units);
    wj_raw(&j, ",\"end_scars\":"); wj_i64(&j, (int64_t)ev.end_scars);
    wj_raw(&j, ",\"epoch1_surviving_scars\":"); wj_i64(&j, (int64_t)ev.epoch1_surviving_scars);
    wj_raw(&j, ",\"phase_shifts\":"); wj_i64(&j, (int64_t)ev.phase_shifts);
    wj_raw(&j, ",\"peak_jsd_x100\":"); wj_i64(&j, ((int64_t)ev.peak_jsd_q16 * INT64_C(100)) >> 16);
    wj_raw(&j, ",\"probed_units\":"); wj_i64(&j, (int64_t)ev.probed_units);
    wj_raw(&j, ",\"fibered_units\":"); wj_i64(&j, (int64_t)ev.fibered_units);
    wj_raw(&j, ",\"sound_checks_ok\":"); wj_i64(&j, (int64_t)ev.sound_checks_ok);
    wj_raw(&j, ",\"sound_checks_total\":"); wj_i64(&j, (int64_t)ev.sound_checks_total);
    wj_raw(&j, ",\"compositional_bopo_ok\":"); wj_i64(&j, (int64_t)ev.compositional_bopo_ok);
    wj_ch(&j, '}');
    wj_finish(&j);
    return g_out_len;
}

uint32_t lex_wasm_next_key_heat_json(uint32_t len) {
    if (!g_init_done) lex_wasm_init();
    uint32_t n = (len < sizeof(g_in_buf)) ? len : (uint32_t)(sizeof(g_in_buf) - 1u);
    int32_t probs[128], bits[128];
    lex_engine_next_key_probs(&g_lex_eng, (const uint8_t *)g_in_buf, n, probs, bits);

    wj_t j = { g_out_buf, 0u, sizeof(g_out_buf) };
    wj_raw(&j, "{\"keys\":[");
    for (uint32_t s = 0u; s < LEX_GEOM_KEYS; ++s) {
        if (s > 0u) wj_ch(&j, ',');
        uint8_t ch = g_lex_eng.geom.key_ch[s];
        char ks[2] = { (char)ch, '\0' };
        int64_t p_bps = (ch < 128u) ? (((int64_t)probs[ch] * INT64_C(10000)) >> 16) : 0;
        int64_t b_x100 = (ch < 128u) ? (((int64_t)bits[ch] * INT64_C(100)) >> 16) : 1000;
        wj_raw(&j, "{\"ch\":"); wj_json_str(&j, ks);
        wj_raw(&j, ",\"p_bps\":"); wj_i64(&j, p_bps);
        wj_raw(&j, ",\"bits_x100\":"); wj_i64(&j, b_x100);
        wj_ch(&j, '}');
    }
    int64_t sp_bps = ((int64_t)probs[(uint8_t)' '] * INT64_C(10000)) >> 16;
    wj_raw(&j, "],\"space_bps\":"); wj_i64(&j, sp_bps);
    wj_ch(&j, '}');
    wj_finish(&j);
    return g_out_len;
}

uint32_t lex_wasm_optimize_layout_json(uint32_t iters) {
    if (!g_init_done) lex_wasm_init();
    lex_layout_metrics_t mq, mc, mo;
    lex_layout_t best;
    uint32_t steps = (iters > 0u && iters <= 40000u) ? iters : 6000u;
    lex_engine_compare_layouts(&g_lex_eng, steps, UINT64_C(0x4C455831), &mq, &mc, &best, &mo);

    wj_t j = { g_out_buf, 0u, sizeof(g_out_buf) };
    wj_raw(&j, "{\"qwerty\":{\"sfb_bps\":"); wj_i64(&j, (int64_t)mq.sfb_bps);
    wj_raw(&j, ",\"sfs_bps\":"); wj_i64(&j, (int64_t)mq.sfs_bps);
    wj_raw(&j, ",\"alt_bps\":"); wj_i64(&j, (int64_t)mq.alt_bps);
    wj_raw(&j, ",\"inroll_bps\":"); wj_i64(&j, (int64_t)mq.inroll_bps);
    wj_raw(&j, ",\"effort\":"); wj_i64(&j, (int64_t)(mq.effort_q16 >> 10));
    wj_raw(&j, "},\"colemak\":{\"sfb_bps\":"); wj_i64(&j, (int64_t)mc.sfb_bps);
    wj_raw(&j, ",\"sfs_bps\":"); wj_i64(&j, (int64_t)mc.sfs_bps);
    wj_raw(&j, ",\"alt_bps\":"); wj_i64(&j, (int64_t)mc.alt_bps);
    wj_raw(&j, ",\"inroll_bps\":"); wj_i64(&j, (int64_t)mc.inroll_bps);
    wj_raw(&j, ",\"effort\":"); wj_i64(&j, (int64_t)(mc.effort_q16 >> 10));
    wj_raw(&j, "},\"opt\":{\"sfb_bps\":"); wj_i64(&j, (int64_t)mo.sfb_bps);
    wj_raw(&j, ",\"sfs_bps\":"); wj_i64(&j, (int64_t)mo.sfs_bps);
    wj_raw(&j, ",\"alt_bps\":"); wj_i64(&j, (int64_t)mo.alt_bps);
    wj_raw(&j, ",\"inroll_bps\":"); wj_i64(&j, (int64_t)mo.inroll_bps);
    wj_raw(&j, ",\"effort\":"); wj_i64(&j, (int64_t)(mo.effort_q16 >> 10));
    wj_raw(&j, ",\"keys\":\"");
    for (uint32_t s = 0u; s < LEX_GEOM_KEYS; ++s) wj_ch(&j, (char)best.key_ch[s]);
    wj_raw(&j, "\"}}");
    wj_finish(&j);
    return g_out_len;
}
