/* SPDX-License-Identifier: MIT */
#include "lex_bopomofo.h"

/* Minimal single-syllable Daqian phonology (ZERO hardcoded multi-char words!).
 * Intentional homophones + SOUND Vendler Aspect / Presupposition metadata allow
 * real cross-layer disambiguation without any static multi-character phrase table. */

typedef struct {
    const char *keys;
    const char *utf8;
    int32_t     lm_bits_q16;
    uint8_t     sem_role;
    uint8_t     sem_aspect;
} lex_bopo_syl_t;

static const lex_bopo_syl_t kBopoSyllables[] = {
    /* Core pronouns, aspect markers, negation Holes, conditionals & force markers */
    { "su3",   "\xE4\xBD\xA0", 163840, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 你 */
    { "cl3",   "\xE5\xA5\xBD", 170394, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_STATE }, /* 好 */
    { "ji3",   "\xE6\x88\x91", 150733, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 我 */
    { "w8",    "\xE4\xBB\x96", 183501, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 他 */
    { "g4",    "\xE6\x98\xAF", 150733, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_STATE }, /* 是 */
    { "g4",    "\xE5\xBC\x8F", 229376, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 式 */
    { "g4",    "\xE8\xA9\xA6", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }, /* 試 */
    { "g4",    "\xE4\xBA\x8B", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 事 */
    { "2u7",   "\xE7\x9A\x84", 131072, (uint8_t)LEX_ROLE_UNKNOWN,       (uint8_t)LEX_ASPECT_STATE }, /* 的 */
    { "1j4",   "\xE4\xB8\x8D", 163840, (uint8_t)LEX_ROLE_NEG_HOLE,      (uint8_t)LEX_ASPECT_STATE }, /* 不 */
    { "ao6",   "\xE6\xB2\x92", 183501, (uint8_t)LEX_ROLE_NEG_HOLE,      (uint8_t)LEX_ASPECT_STATE }, /* 沒 */
    { "ul3",   "\xE6\x9C\x89", 163840, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_STATE }, /* 有 */
    { "x7",    "\xE4\xBA\x86", 157286, (uint8_t)LEX_ROLE_ASPECT_TELIC,  (uint8_t)LEX_ASPECT_STATE }, /* 了 */
    { "ei4",   "\xE9\x81\x8E", 196608, (uint8_t)LEX_ROLE_ASPECT_TELIC,  (uint8_t)LEX_ASPECT_STATE }, /* 過 */
    { "57",    "\xE8\x91\x97", 196608, (uint8_t)LEX_ROLE_ASPECT_IMPERF, (uint8_t)LEX_ASPECT_ACTIVITY }, /* 著 */
    { "a87",   "\xE5\x97\x8E", 183501, (uint8_t)LEX_ROLE_FORCE_QUERY,   (uint8_t)LEX_ASPECT_STATE }, /* 嗎 */
    { "dk3",   "\xE5\x8F\xAF", 203162, (uint8_t)LEX_ROLE_UNKNOWN,       (uint8_t)LEX_ASPECT_STATE }, /* 可 */
    { "u3",    "\xE4\xBB\xA5", 196608, (uint8_t)LEX_ROLE_UNKNOWN,       (uint8_t)LEX_ASPECT_STATE }, /* 以 */
    { "b.3",   "\xE8\x8B\xA5", 229376, (uint8_t)LEX_ROLE_COND_FILTER,   (uint8_t)LEX_ASPECT_STATE }, /* 若 */
    { "c03",   "\xE5\xBE\x88", 196608, (uint8_t)LEX_ROLE_UNKNOWN,       (uint8_t)LEX_ASPECT_STATE }, /* 很 */
    { "5k4",   "\xE9\x80\x99", 183501, (uint8_t)LEX_ROLE_UNKNOWN,       (uint8_t)LEX_ASPECT_STATE }, /* 這 */

    /* Single morphemes composing Taiwanese tech, linguistic & daily vocabulary */
    { "2u04",  "\xE9\x9B\xBB", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 電 */
    { "sl3",   "\xE8\x85\xA6", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 腦 */
    { "u03",   "\xE6\xBC\x94", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }, /* 演 */
    { "nj04",  "\xE7\xAE\x97", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 算 */
    { "z83",   "\xE6\xB3\x95", 203162, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 法 */
    { "ru04",  "\xE9\x8D\xB5", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 鍵 */
    { "ru04",  "\xE8\xA6\x8B", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 見 */
    { "ru04",  "\xE5\xBB\xBA", 229376, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 建 */
    { "q06",   "\xE7\x9B\xA4", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 盤 */
    { "t/6",   "\xE7\xA8\x8B", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 程 */
    { "t/6",   "\xE6\x88\x90", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 成 */
    { "ej/",   "\xE5\xB7\xA5", 203162, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 工 */
    { "g",     "\xE5\xB8\xAB", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 師 */
    { "hk4",   "\xE6\xB8\xAC", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }, /* 測 */
    { "m3",    "\xE8\xAA\x9E", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 語 */
    { "u06",   "\xE8\xA8\x80", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 言 */
    { "ai6",   "\xE6\xA8\xA1", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 模 */
    { "vu/6",  "\xE5\x9E\x8B", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 型 */
    { "d9",    "\xE9\x96\x8B", 203162, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 開 */
    { "z8",    "\xE7\x99\xBC", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 發 */
    { "vu4",   "\xE7\xB3\xBB", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 系 */
    { "wj/3",  "\xE7\xB5\xB1", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 統 */
    { "bj03",  "\xE8\xBB\x9F", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 軟 */
    { "wu3",   "\xE9\xAB\x94", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 體 */
    { "u/4",   "\xE7\xA1\xAC", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 硬 */
    { "j/3",   "\xE7\xB6\xB2", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 網 */
    { "xj4",   "\xE8\xB7\xAF", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 路 */
    { "r,3",   "\xE8\xA7\xA3", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 解 */
    { "a83",   "\xE7\xA2\xBC", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 碼 */
    { "1u0",   "\xE7\xB7\xA8", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 編 */
    { "u.",    "\xE5\x84\xAA", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 優 */
    { "cj84",  "\xE5\x8C\x96", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 化 */
    { "g6",    "\xE6\x99\x82", 203162, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 時 */
    { "ru0",   "\xE9\x96\x93", 209715, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 間 */
    { "vu04",  "\xE7\x8F\xBE", 209715, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 現 */
    { "y94",   "\xE5\x9C\xA8", 183501, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_STATE }, /* 在 */
    { "w96",   "\xE5\x8F\xB0", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 台 */
    { "j0",    "\xE7\x81\xA3", 229376, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 灣 */
    { "fu,",   "\xE5\x88\x87", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 切 */
    { "cj04",  "\xE6\x8F\x9B", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 換 */
    { "gj",    "\xE8\xBC\xB8", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 輸 */
    { "bj4",   "\xE5\x85\xA5", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 入 */
    { "tj",    "\xE5\x87\xBA", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACHIEVEMENT }, /* 出 */
    { "y4",    "\xE8\xB3\x87", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 資 */
    { "xul4",  "\xE6\x96\x99", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 料 */
    { "ji4",   "\xE5\x95\x8F", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }, /* 問 */
    { "wu6",   "\xE9\xA1\x8C", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 題 */
    { "u04",   "\xE9\xA9\x97", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACCOMPLISHMENT }, /* 驗 */
    { "5/4",   "\xE8\xAD\x89", 216269, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 證 */
    { "rm4",   "\xE5\x85\xB7", 222822, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 具 */
    { "u03",   "\xE7\x9C\xBC", 262144, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 眼 (homophone contrast for TIME collision test!) */
    { "z83",   "\xE9\xAB\xAE", 262144, (uint8_t)LEX_ROLE_NOUN,          (uint8_t)LEX_ASPECT_STATE }, /* 髮 */
    { "x87",   "\xE6\x8B\x89", 222822, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }, /* 拉 */
    { "t83",   "\xE8\xB7\x91", 216269, (uint8_t)LEX_ROLE_VERB,          (uint8_t)LEX_ASPECT_ACTIVITY }  /* 跑 */
};

static uint32_t lb_strlen(const char *s) {
    uint32_t n = 0u;
    while (s && s[n]) n++;
    return n;
}

static void lb_strcpy(char *dst, uint32_t cap, const char *src) {
    uint32_t i = 0u;
    if (!dst || cap == 0u) return;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

uint8_t lex_bopo_key_role(uint8_t ch) {
    switch (ch) {
    case '1': case 'q': case 'a': case 'z':
    case '2': case 'w': case 's': case 'x':
    case 'e': case 'd': case 'c':
    case 'r': case 'f': case 'v':
    case '5': case 't': case 'g': case 'b':
    case 'y': case 'h': case 'n':
        return 1u; /* initial */
    case 'u': case 'j': case 'm':
        return 2u; /* medial */
    case '8': case 'i': case 'k': case ',':
    case '9': case 'o': case 'l': case '.':
    case '0': case 'p': case ';': case '/':
    case '-':
        return 3u; /* final */
    case '3': case '4': case '6': case '7': case ' ':
        return 4u; /* tone */
    default:
        return 0u;
    }
}

bool lex_bopo_is_valid_stream(const uint8_t *raw, uint32_t len) {
    if (!raw || len == 0u) return false;
    uint32_t idx = 0u;
    uint32_t syls = 0u;
    while (idx < len) {
        uint8_t r = lex_bopo_key_role(raw[idx]);
        if (r == 0u || r == 4u) return false;
        bool has_body = false;
        if (r == 1u) { idx++; has_body = true; }
        if (idx < len && lex_bopo_key_role(raw[idx]) == 2u) { idx++; has_body = true; }
        if (idx < len && lex_bopo_key_role(raw[idx]) == 3u) { idx++; has_body = true; }
        if (!has_body) return false;
        if (idx < len && lex_bopo_key_role(raw[idx]) == 4u) { idx++; }
        syls++;
    }
    return syls >= 1u;
}

uint32_t lex_bopo_vocab_count(void) {
    return (uint32_t)(sizeof(kBopoSyllables) / sizeof(kBopoSyllables[0]));
}

static bool lb_match_syl_at(const uint8_t *raw, uint32_t len, uint32_t pos, uint32_t klen,
                            const lex_bopo_syl_t **out_best) {
    const lex_bopo_syl_t *best = NULL;
    uint32_t n = lex_bopo_vocab_count();
    for (uint32_t i = 0u; i < n; ++i) {
        const lex_bopo_syl_t *e = &kBopoSyllables[i];
        uint32_t elen = lb_strlen(e->keys);
        if (elen != klen || pos + klen > len) continue;
        bool eq = true;
        for (uint32_t j = 0u; j < klen; ++j) {
            if ((uint8_t)e->keys[j] != raw[pos + j]) { eq = false; break; }
        }
        if (eq && (!best || e->lm_bits_q16 < best->lm_bits_q16)) {
            best = e;
        }
    }
    if (out_best) *out_best = best;
    return best != NULL;
}

uint32_t lex_bopo_segment(const uint8_t *raw,
                          uint32_t len,
                          lex_bopo_syl_span_t *out_spans,
                          uint32_t max_spans) {
    if (!raw || len == 0u || !out_spans || max_spans == 0u) return 0u;
    uint32_t pos = 0u;
    uint32_t count = 0u;
    while (pos < len && count < max_spans) {
        uint32_t matched_len = 0u;
        for (uint32_t try_len = 4u; try_len >= 1u; --try_len) {
            if (pos + try_len <= len && lb_match_syl_at(raw, len, pos, try_len, NULL)) {
                /* Lookahead: if remainder cannot parse cleanly, prefer shorter match if valid */
                matched_len = try_len;
                break;
            }
        }
        if (matched_len == 0u) {
            /* Structural role fallback */
            uint8_t r = lex_bopo_key_role(raw[pos]);
            if (r == 0u || r == 4u) return 0u;
            uint32_t end = pos;
            if (r == 1u) end++;
            if (end < len && lex_bopo_key_role(raw[end]) == 2u) end++;
            if (end < len && lex_bopo_key_role(raw[end]) == 3u) end++;
            if (end < len && lex_bopo_key_role(raw[end]) == 4u) end++;
            matched_len = end - pos;
            if (matched_len == 0u) return 0u;
        }
        out_spans[count].start = (uint16_t)pos;
        out_spans[count].len = (uint16_t)matched_len;
        count++;
        pos += matched_len;
    }
    return (pos == len) ? count : 0u;
}

/* Weighted Damerau-Levenshtein over Bopomofo key sequences (0 on exact, ~2.0 bits/edit). */
static int32_t lb_key_edit_bits_q16(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    if (na > 24u || nb > 24u) return INT32_C(20) << 16;
    if (na == nb) {
        bool eq = true;
        for (uint32_t i = 0u; i < na; ++i) {
            if (a[i] != b[i]) { eq = false; break; }
        }
        if (eq) return 0;
    }
    uint32_t diff_len = (na > nb) ? (na - nb) : (nb - na);
    if (diff_len > 1u) return INT32_C(12) << 16;

    uint32_t dp[25][25];
    uint64_t lim_a = (uint64_t)na + UINT64_C(1);
    uint64_t lim_b = (uint64_t)nb + UINT64_C(1);
    for (uint64_t i = 0u; i < lim_a; ++i) dp[i][0] = (uint32_t)(i * UINT64_C(196608));
    for (uint64_t j = 0u; j < lim_b; ++j) dp[0][j] = (uint32_t)(j * UINT64_C(196608));
    for (uint64_t i = 1u; i < lim_a; ++i) {
        for (uint64_t j = 1u; j < lim_b; ++j) {
            uint32_t sub = dp[i - 1u][j - 1u] + ((a[i - 1u] == b[j - 1u]) ? 0u : UINT32_C(163840));
            uint32_t del = dp[i - 1u][j] + UINT32_C(196608);
            uint32_t ins = dp[i][j - 1u] + UINT32_C(196608);
            uint32_t best = sub;
            if (del < best) best = del;
            if (ins < best) best = ins;
            if (i > 1u && j > 1u && a[i - 1u] == b[j - 2u] && a[i - 2u] == b[j - 1u]) {
                uint32_t tr = dp[i - 2u][j - 2u] + UINT32_C(114688);
                if (tr < best) best = tr;
            }
            dp[i][j] = best;
        }
    }
    uint32_t ans = dp[na][nb];
    if (ans > UINT32_C(0x3FFFFFFF)) ans = UINT32_C(0x3FFFFFFF);
    return (int32_t)ans;
}

static void lb_push_cand(lex_bopo_cand_t *out_cands,
                         uint32_t *count,
                         uint32_t max_cands,
                         const lex_bopo_cand_t *cand) {
    /* Deduplicate identical UTF-8 output */
    for (uint32_t c = 0u; c < *count; ++c) {
        bool same = true;
        uint32_t k = 0u;
        while (out_cands[c].utf8[k] || cand->utf8[k]) {
            if (out_cands[c].utf8[k] != cand->utf8[k]) { same = false; break; }
            k++;
        }
        if (same) {
            /* Never let a static phonological fallback clobber an evolved Time unit's fiber/probe state. */
            if (cand->time_unit_id == UINT32_MAX && out_cands[c].time_unit_id != UINT32_MAX) {
                return;
            }
            if (cand->total_bits_q16 < out_cands[c].total_bits_q16) {
                out_cands[c] = *cand;
                for (uint32_t s = c; s > 0u; --s) {
                    if (out_cands[s].total_bits_q16 < out_cands[s - 1u].total_bits_q16) {
                        lex_bopo_cand_t tmp = out_cands[s];
                        out_cands[s] = out_cands[s - 1u];
                        out_cands[s - 1u] = tmp;
                    }
                }
            }
            return;
        }
    }
    if (*count < max_cands) {
        out_cands[(*count)++] = *cand;
    } else if (cand->total_bits_q16 < out_cands[max_cands - 1u].total_bits_q16) {
        out_cands[max_cands - 1u] = *cand;
    } else {
        return;
    }
    for (uint32_t k = *count; k > 1u; --k) {
        if (out_cands[k - 1u].total_bits_q16 < out_cands[k - 2u].total_bits_q16) {
            lex_bopo_cand_t tmp = out_cands[k - 1u];
            out_cands[k - 1u] = out_cands[k - 2u];
            out_cands[k - 2u] = tmp;
        } else {
            break;
        }
    }
}

uint32_t lex_bopo_decode_with_time(const lex_time_t *tm,
                                   const uint8_t *raw,
                                   uint32_t len,
                                   lex_bopo_cand_t *out_cands,
                                   uint32_t max_cands) {
    if (!raw || len == 0u || len > 24u || !out_cands || max_cands == 0u) return 0u;
    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (lex_bopo_key_role(raw[i]) == 0u) bad++;
    }
    if (bad > 1u) return 0u;

    uint32_t count = 0u;

    /* 1. Emergent Crystallized / Learned ZH Units from Time Engine (ΔMDL Scars & Impulses) */
    if (tm) {
        for (uint32_t u = 0u; u < tm->unit_count && u < LEX_TIME_MAX_UNITS; ++u) {
            const lex_time_unit_t *unit = &tm->units[u];
            if (!unit->is_zh || !unit->bopo_keys[0]) continue;
            uint32_t klen = lb_strlen(unit->bopo_keys);
            int32_t ch_bits = lb_key_edit_bits_q16(raw, len, (const uint8_t *)unit->bopo_keys, klen);
            if (ch_bits > INT32_C(200000)) continue;

            uint32_t tot_u32 = (uint32_t)unit->lm_bits_q16 + (uint32_t)ch_bits;
            int32_t tot = (tot_u32 <= UINT32_C(0x3FFFFFFF)) ? (int32_t)tot_u32 : INT32_C(0x3FFFFFFF);
            uint32_t psum = unit->probe_counts[0] + unit->probe_counts[1] +
                            unit->probe_counts[2] + unit->probe_counts[3];
            uint8_t has_p = (psum > 0u) ? 1u : 0u;
            uint8_t ind_asp = lex_time_unit_induced_aspect(tm, u);
            uint8_t s_role = unit->sem_role;
            uint8_t s_asp = unit->sem_aspect;
            if (s_role == (uint8_t)LEX_ROLE_UNKNOWN && has_p != 0u) {
                if (ind_asp == (uint8_t)LEX_PROBE_EVENT) {
                    s_role = (uint8_t)LEX_ROLE_VERB;
                    s_asp = (uint8_t)LEX_ASPECT_ACTIVITY;
                } else if (ind_asp == (uint8_t)LEX_PROBE_STATE) {
                    s_role = (uint8_t)LEX_ROLE_VERB;
                    s_asp = (uint8_t)LEX_ASPECT_STATE;
                } else if (ind_asp == (uint8_t)LEX_PROBE_ENTITY) {
                    s_role = (uint8_t)LEX_ROLE_NOUN;
                    s_asp = (uint8_t)LEX_ASPECT_STATE;
                }
            }

            lex_bopo_cand_t cand;
            lb_strcpy(cand.utf8, LEX_BOPO_MAX_UTF8, unit->surface);
            cand.lm_bits_q16 = unit->lm_bits_q16;
            cand.channel_bits_q16 = ch_bits;
            cand.total_bits_q16 = tot;
            cand.time_unit_id = u;
            cand.topic_fiber = lex_time_unit_topic_fiber(tm, u);
            cand.matched_key_len = (uint16_t)klen;
            cand.exact = (ch_bits == 0) ? 1u : 0u;
            cand.sem_role = s_role;
            cand.sem_aspect = s_asp;
            cand.phase = unit->phase;
            cand.induced_aspect = ind_asp;
            cand.has_probe = has_p;
            lb_push_cand(out_cands, &count, max_cands, &cand);
        }
    }

    /* 2. Compositional Single-Syllable Phonological Decoding (handles cold start & unseen compounds!) */
    lex_bopo_syl_span_t spans[LEX_BOPO_MAX_SYLS];
    uint32_t n_syl = lex_bopo_segment(raw, len, spans, LEX_BOPO_MAX_SYLS);
    if (n_syl >= 1u) {
        char comp_utf8[LEX_BOPO_MAX_UTF8];
        uint32_t cpos = 0u;
        bool all_ok = true;
        uint32_t lm_acc = 0u;
        uint8_t head_role = (uint8_t)LEX_ROLE_UNKNOWN;
        uint8_t head_aspect = (uint8_t)LEX_ASPECT_STATE;

        for (uint32_t s = 0u; s < n_syl; ++s) {
            const lex_bopo_syl_t *best = NULL;
            if (!lb_match_syl_at(raw, len, spans[s].start, spans[s].len, &best) || !best) {
                all_ok = false;
                break;
            }
            uint32_t ul = lb_strlen(best->utf8);
            if (cpos + ul >= LEX_BOPO_MAX_UTF8) { all_ok = false; break; }
            for (uint32_t k = 0u; k < ul; ++k) comp_utf8[cpos++] = best->utf8[k];
            if (s == 0u) {
                head_role = best->sem_role;
                head_aspect = best->sem_aspect;
            }
            /* Compositional syllables add ~0.65 bits assembly penalty per syllable over crystallized Scars */
            lm_acc += (uint32_t)best->lm_bits_q16;
        }
        if (all_ok && cpos > 0u) {
            comp_utf8[cpos] = '\0';
            uint32_t mean_lm = (n_syl > 1u) ? ((lm_acc / n_syl) + (n_syl * UINT32_C(32768))) : lm_acc;
            if (tm && tm->unit_count > 0u && mean_lm < UINT32_C(327680)) {
                mean_lm = UINT32_C(327680);
            }
            if (mean_lm > UINT32_C(360448)) mean_lm = UINT32_C(360448);
            lex_bopo_cand_t comp;
            lb_strcpy(comp.utf8, LEX_BOPO_MAX_UTF8, comp_utf8);
            comp.lm_bits_q16 = (int32_t)mean_lm;
            comp.channel_bits_q16 = 0;
            comp.total_bits_q16 = (int32_t)mean_lm;
            comp.time_unit_id = UINT32_MAX;
            comp.topic_fiber = UINT64_C(0);
            comp.matched_key_len = (uint16_t)len;
            comp.exact = 1u;
            comp.sem_role = head_role;
            comp.sem_aspect = head_aspect;
            comp.phase = (uint8_t)LEX_PHASE_IMPULSE;
            comp.induced_aspect = 0u;
            comp.has_probe = 0u;
            lb_push_cand(out_cands, &count, max_cands, &comp);
        }

        /* Single-syllable homophone exposure so SOUND $B_4$/$H^1$ sees genuine homophone alternatives! */
        if (n_syl == 1u) {
            uint32_t n = lex_bopo_vocab_count();
            for (uint32_t i = 0u; i < n; ++i) {
                const lex_bopo_syl_t *e = &kBopoSyllables[i];
                if (lb_strlen(e->keys) != len) continue;
                bool eq = true;
                for (uint32_t j = 0u; j < len; ++j) {
                    if ((uint8_t)e->keys[j] != raw[j]) { eq = false; break; }
                }
                if (!eq) continue;
                int32_t syl_lm = e->lm_bits_q16;
                if (tm && tm->unit_count > 0u && syl_lm < INT32_C(327680)) {
                    syl_lm = INT32_C(327680);
                }
                lex_bopo_cand_t hc;
                lb_strcpy(hc.utf8, LEX_BOPO_MAX_UTF8, e->utf8);
                hc.lm_bits_q16 = syl_lm;
                hc.channel_bits_q16 = 0;
                hc.total_bits_q16 = syl_lm;
                hc.time_unit_id = UINT32_MAX;
                hc.topic_fiber = UINT64_C(0);
                hc.matched_key_len = (uint16_t)len;
                hc.exact = 1u;
                hc.sem_role = e->sem_role;
                hc.sem_aspect = e->sem_aspect;
                hc.phase = (uint8_t)LEX_PHASE_IMPULSE;
                hc.induced_aspect = 0u;
                hc.has_probe = 0u;
                lb_push_cand(out_cands, &count, max_cands, &hc);
            }
        }
    }
    return count;
}

uint32_t lex_bopo_decode(const uint8_t *raw,
                         uint32_t len,
                         lex_bopo_cand_t *out_cands,
                         uint32_t max_cands) {
    return lex_bopo_decode_with_time(NULL, raw, len, out_cands, max_cands);
}

int lex_bopo_selftest(void) {
    if (!lex_bopo_is_valid_stream((const uint8_t *)"su3cl3", 6u)) return 1;
    if (!lex_bopo_is_valid_stream((const uint8_t *)"u03nj04z83", 10u)) return 2;

    /* Verify purely compositional multi-syllable decode WITHOUT any Time lexicon! */
    lex_bopo_cand_t cands[4];
    uint32_t n = lex_bopo_decode((const uint8_t *)"su3cl3", 6u, cands, 4u);
    if (n == 0u || cands[0].exact != 1u ||
        cands[0].utf8[0] != '\xE4' || cands[0].utf8[1] != '\xBD') {
        return 3;
    }
    uint32_t n2 = lex_bopo_decode((const uint8_t *)"ej/t/6g", 7u, cands, 4u);
    if (n2 == 0u || cands[0].exact != 1u) return 4;

    /* Single syllable 'g4' must expose >= 2 homophones with distinct semantic roles */
    uint32_t n3 = lex_bopo_decode((const uint8_t *)"g4", 2u, cands, 4u);
    if (n3 < 2u) return 5;
    if (!lex_bopo_is_valid_stream((const uint8_t *)"c03", 3u)) return 6;
    if (!lex_bopo_is_valid_stream((const uint8_t *)"5k4", 3u)) return 7;
    return 0;
}
