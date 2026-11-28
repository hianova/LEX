/* SPDX-License-Identifier: MIT */
#include "lex_viterbi.h"

/* Zero-libc, zero-hardcode Noisy-Channel Viterbi Decoder powered by `Time` & `SOUND`. */

static uint32_t lv_strlen(const char *s) {
    uint32_t n = 0u;
    while (s && s[n]) n++;
    return n;
}

static void lv_strcpy(char *dst, uint32_t cap, const char *src) {
    uint32_t i = 0u;
    if (!dst || cap == 0u) return;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

static uint8_t lv_lower(uint8_t c) {
    if (c >= (uint8_t)'A' && c <= (uint8_t)'Z') return (uint8_t)(c + 32u);
    return c;
}

static bool lv_streq_exact(const char *a, const char *b) {
    uint32_t i = 0u;
    while (a && b && (a[i] || b[i])) {
        if (a[i] != b[i]) return false;
        i++;
    }
    return true;
}

/* Keyboard-physics weighted Damerau-Levenshtein edit channel (in Q16.16 bits). */
static int32_t lv_channel_cost_q16(const lex_layout_t *geom,
                                   const uint8_t *raw,
                                   uint32_t nr,
                                   const char *cand,
                                   uint32_t nc) {
    if (nr >= LEX_VIT_MAX_TOK || nc >= LEX_VIT_MAX_TOK) return LEX_GEOM_MAX_BITS * 4;
    if (nr == nc) {
        bool exact = true;
        for (uint32_t i = 0u; i < nr; ++i) {
            if (lv_lower(raw[i]) != lv_lower((uint8_t)cand[i])) { exact = false; break; }
        }
        if (exact) return 0;
    }
    uint32_t diff_len = (nr > nc) ? (nr - nc) : (nc - nr);
    if (diff_len > 2u) return LEX_GEOM_MAX_BITS * 2;

    uint32_t dp[LEX_VIT_MAX_TOK][LEX_VIT_MAX_TOK];
    const uint32_t kInsDel = UINT32_C(176947); /* 2.7 bits insertion/deletion */
    const uint32_t kTrans  = UINT32_C(108134); /* 1.65 bits adjacent transposition */

    uint64_t lim_r = (uint64_t)nr + UINT64_C(1);
    uint64_t lim_c = (uint64_t)nc + UINT64_C(1);
    for (uint64_t i = 0u; i < lim_r; ++i) dp[i][0] = (uint32_t)(i * (uint64_t)kInsDel);
    for (uint64_t j = 0u; j < lim_c; ++j) dp[0][j] = (uint32_t)(j * (uint64_t)kInsDel);

    for (uint64_t i = 1u; i < lim_r; ++i) {
        for (uint64_t j = 1u; j < lim_c; ++j) {
            uint8_t rc = lv_lower(raw[i - 1u]);
            uint8_t cc = lv_lower((uint8_t)cand[j - 1u]);
            uint32_t sub_cost = 0u;
            if (rc != cc) {
                int32_t sb = lex_geom_slip_bits_q16(geom, rc, cc);
                sub_cost = (sb > 0) ? (uint32_t)sb : UINT32_C(65536);
            }
            uint32_t sub = dp[i - 1u][j - 1u] + sub_cost;
            uint32_t del = dp[i - 1u][j] + kInsDel;
            uint32_t ins = dp[i][j - 1u] + kInsDel;
            uint32_t best = sub;
            if (del < best) best = del;
            if (ins < best) best = ins;
            if (i > 1u && j > 1u &&
                lv_lower(raw[i - 1u]) == lv_lower((uint8_t)cand[j - 2u]) &&
                lv_lower(raw[i - 2u]) == lv_lower((uint8_t)cand[j - 1u])) {
                uint32_t tr = dp[i - 2u][j - 2u] + kTrans;
                if (tr < best) best = tr;
            }
            dp[i][j] = best;
        }
    }
    uint32_t ans = dp[nr][nc];
    if (ans > UINT32_C(0x3FFFFFFF)) ans = UINT32_C(0x3FFFFFFF);
    return (int32_t)ans;
}

static void lv_insert_cand(lex_decode_cand_t *arr,
                           uint32_t *cnt,
                           uint32_t max_cands,
                           const lex_decode_cand_t *c) {
    for (uint32_t i = 0u; i < *cnt; ++i) {
        if (lv_streq_exact(arr[i].text, c->text)) {
            if (c->total_bits_q16 < arr[i].total_bits_q16) {
                arr[i] = *c;
                for (uint32_t s = i; s > 0u; --s) {
                    if (arr[s].total_bits_q16 < arr[s - 1u].total_bits_q16) {
                        lex_decode_cand_t tmp = arr[s];
                        arr[s] = arr[s - 1u];
                        arr[s - 1u] = tmp;
                    }
                }
            }
            return;
        }
    }
    if (*cnt < max_cands) {
        arr[(*cnt)++] = *c;
    } else if (c->total_bits_q16 < arr[max_cands - 1u].total_bits_q16) {
        arr[max_cands - 1u] = *c;
    } else {
        return;
    }
    for (uint32_t k = *cnt; k > 1u; --k) {
        if (arr[k - 1u].total_bits_q16 < arr[k - 2u].total_bits_q16) {
            lex_decode_cand_t tmp = arr[k - 1u];
            arr[k - 1u] = arr[k - 2u];
            arr[k - 2u] = tmp;
        } else {
            break;
        }
    }
}

static int32_t lv_context_lm_bits(const lex_ppm_t *ppm,
                                    const uint8_t *ctx,
                                    uint32_t ctx_len,
                                    const char *word,
                                    int32_t base_lm_q16) {
    if (!ppm || ppm->total_bytes == 0u || !word || !word[0]) return base_lm_q16;
    int32_t lead_bits = lex_ppm_char_bits_q16(ppm, ctx, ctx_len, (uint8_t)word[0]);
    return (int32_t)(((int64_t)base_lm_q16 * 3 + (int64_t)lead_bits) >> 2);
}

static void lv_apply_probe_semantics(const lex_time_unit_t *u,
                                     uint8_t induced_aspect,
                                     uint8_t has_probe,
                                     uint8_t *out_role,
                                     uint8_t *out_aspect) {
    uint8_t role = u->sem_role;
    uint8_t aspect = u->sem_aspect;
    if (role == (uint8_t)LEX_ROLE_UNKNOWN && has_probe != 0u) {
        if (induced_aspect == (uint8_t)LEX_PROBE_EVENT) {
            role = (uint8_t)LEX_ROLE_VERB;
            aspect = (uint8_t)LEX_ASPECT_ACTIVITY;
        } else if (induced_aspect == (uint8_t)LEX_PROBE_STATE) {
            role = (uint8_t)LEX_ROLE_VERB;
            aspect = (uint8_t)LEX_ASPECT_STATE;
        } else if (induced_aspect == (uint8_t)LEX_PROBE_ENTITY) {
            role = (uint8_t)LEX_ROLE_NOUN;
            aspect = (uint8_t)LEX_ASPECT_STATE;
        } else {
            role = (uint8_t)LEX_ROLE_UNKNOWN;
            aspect = (uint8_t)LEX_ASPECT_STATE;
        }
    }
    *out_role = role;
    *out_aspect = aspect;
}

uint32_t lex_viterbi_decode_token(const lex_layout_t *geom,
                                  const lex_ppm_t *ppm,
                                  const lex_time_t *tm,
                                  const uint8_t *ctx,
                                  uint32_t ctx_len,
                                  const uint8_t *raw,
                                  uint32_t raw_len,
                                  lex_decode_cand_t *out_cands,
                                  uint32_t max_cands) {
    if (!geom || !raw || raw_len == 0u || !out_cands || max_cands == 0u) return 0u;
    uint32_t cap_len = (raw_len < LEX_VIT_MAX_TOK) ? raw_len : (LEX_VIT_MAX_TOK - 1u);
    uint32_t count = 0u;

    /* 1. Bopomofo Zero-Switch Channel (Time ZH Scars + Compositional Single-Syllable Phonology) */
    lex_bopo_cand_t bcands[LEX_VIT_MAX_CANDS];
    uint32_t bn = lex_bopo_decode_with_time(tm, raw, cap_len, bcands, LEX_VIT_MAX_CANDS);
    for (uint32_t i = 0u; i < bn; ++i) {
        lex_decode_cand_t c;
        lv_strcpy(c.text, LEX_VIT_MAX_TOK, bcands[i].utf8);
        c.lm_bits_q16 = bcands[i].lm_bits_q16;
        c.channel_bits_q16 = bcands[i].channel_bits_q16;
        c.total_bits_q16 = bcands[i].total_bits_q16;
        c.time_unit_id = bcands[i].time_unit_id;
        c.topic_fiber = bcands[i].topic_fiber;
        c.mode = (uint8_t)LEX_MODE_ZH_BOPO;
        c.exact_match = bcands[i].exact;
        c.b4_state = (uint8_t)LEX_B4_TRUE;
        c.phase = bcands[i].phase;
        c.sem_role = bcands[i].sem_role;
        c.sem_aspect = bcands[i].sem_aspect;
        c.induced_aspect = bcands[i].induced_aspect;
        c.has_probe = bcands[i].has_probe;
        lv_insert_cand(out_cands, &count, max_cands, &c);
    }

    /* 2. Evolved English / Code / Identifier Channel (strictly from Time Engine, zero hardcode) */
    if (tm) {
        for (uint32_t i = 0u; i < tm->unit_count && i < LEX_TIME_MAX_UNITS; ++i) {
            const lex_time_unit_t *u = &tm->units[i];
            if (u->is_zh) continue;
            const char *w = u->surface;
            uint32_t wl = lv_strlen(w);
            uint32_t ldiff = (wl > cap_len) ? (wl - cap_len) : (cap_len - wl);
            if (ldiff > 2u) continue;
            int32_t ch = lv_channel_cost_q16(geom, raw, cap_len, w, wl);
            if (ch > INT32_C(524288)) continue;
            int32_t lm = lv_context_lm_bits(ppm, ctx, ctx_len, w, u->lm_bits_q16);
            uint32_t psum = u->probe_counts[0] + u->probe_counts[1] + u->probe_counts[2] + u->probe_counts[3];
            uint8_t has_p = (psum > 0u) ? 1u : 0u;
            uint8_t ind_asp = lex_time_unit_induced_aspect(tm, i);
            uint8_t s_role = u->sem_role;
            uint8_t s_asp = u->sem_aspect;
            lv_apply_probe_semantics(u, ind_asp, has_p, &s_role, &s_asp);

            lex_decode_cand_t c;
            lv_strcpy(c.text, LEX_VIT_MAX_TOK, w);
            c.lm_bits_q16 = lm;
            c.channel_bits_q16 = ch;
            c.total_bits_q16 = lm + ch;
            c.time_unit_id = i;
            c.topic_fiber = lex_time_unit_topic_fiber(tm, i);
            c.mode = (uint8_t)LEX_MODE_EN_CODE;
            c.exact_match = (ch == 0) ? 1u : 0u;
            c.b4_state = (uint8_t)LEX_B4_TRUE;
            c.phase = u->phase;
            c.sem_role = s_role;
            c.sem_aspect = s_asp;
            c.induced_aspect = ind_asp;
            c.has_probe = has_p;
            lv_insert_cand(out_cands, &count, max_cands, &c);
        }
    }

    /* 3. OOV Raw Echo Candidate (11.5 bits prior, B4_BOT unknown until observed) */
    lex_decode_cand_t oov;
    uint32_t k = 0u;
    for (; k < cap_len && k + 1u < LEX_VIT_MAX_TOK; ++k) oov.text[k] = (char)raw[k];
    oov.text[k] = '\0';
    oov.lm_bits_q16 = INT32_C(753664); /* 11.5 bits */
    oov.channel_bits_q16 = 0;
    oov.total_bits_q16 = oov.lm_bits_q16;
    oov.time_unit_id = UINT32_MAX;
    oov.topic_fiber = UINT64_C(0);
    oov.mode = (uint8_t)LEX_MODE_RAW_OOV;
    oov.exact_match = 0u;
    oov.b4_state = (uint8_t)LEX_B4_BOT;
    oov.phase = (uint8_t)LEX_PHASE_IMPULSE;
    oov.sem_role = (uint8_t)LEX_ROLE_UNKNOWN;
    oov.sem_aspect = (uint8_t)LEX_ASPECT_STATE;
    oov.induced_aspect = 0u;
    oov.has_probe = 0u;
    lv_insert_cand(out_cands, &count, max_cands, &oov);

    /* 4. SOUND Bilattice B4_TOP conflict tagging when top-2 in same mode are within 0.75 bits */
    if (count >= 2u && out_cands[0].mode == out_cands[1].mode &&
        out_cands[0].mode != (uint8_t)LEX_MODE_RAW_OOV) {
        int32_t margin = out_cands[1].total_bits_q16 - out_cands[0].total_bits_q16;
        if (margin <= INT32_C(49152)) {
            out_cands[0].b4_state = (uint8_t)LEX_B4_TOP;
            out_cands[1].b4_state = (uint8_t)LEX_B4_TOP;
        }
    }
    return count;
}

bool lex_viterbi_complete_prefix(const lex_ppm_t *ppm,
                                 const lex_time_t *tm,
                                 const uint8_t *ctx,
                                 uint32_t ctx_len,
                                 const uint8_t *pref,
                                 uint32_t pref_len,
                                 char *out_word,
                                 uint32_t out_cap) {
    if (!tm || !pref || pref_len == 0u || !out_word || out_cap == 0u) return false;
    const char *best_w = NULL;
    int32_t best_bits = INT32_C(0x3FFFFFFF);

    for (uint32_t i = 0u; i < tm->unit_count && i < LEX_TIME_MAX_UNITS; ++i) {
        const lex_time_unit_t *u = &tm->units[i];
        if (u->is_zh) continue;
        const char *w = u->surface;
        uint32_t wl = lv_strlen(w);
        if (wl <= pref_len) continue;
        bool match = true;
        for (uint32_t j = 0u; j < pref_len; ++j) {
            if (lv_lower(pref[j]) != lv_lower((uint8_t)w[j])) { match = false; break; }
        }
        if (!match) continue;
        int32_t b = lv_context_lm_bits(ppm, ctx, ctx_len, w, u->lm_bits_q16);
        if (b < best_bits) {
            best_bits = b;
            best_w = w;
        }
    }
    if (!best_w) return false;
    lv_strcpy(out_word, out_cap, best_w);
    return true;
}

int lex_viterbi_selftest(void) {
    lex_layout_t qw;
    lex_geom_init_qwerty(&qw);
    static lex_ppm_t ppm;
    static lex_time_t tm;
    lex_ppm_init(&ppm);
    lex_time_init(&tm);

    /* Observe a short dynamic stream (zero preloaded words!) */
    static const char *const kStream[] = {
        "git", "commit", "git", "commit", "git", "viterbi", "viterbi", "viterbi"
    };
    for (uint32_t i = 0u; i < 8u; ++i) {
        lex_time_observe_unit(&tm, &ppm, kStream[i], "", i + 1u, (uint8_t)LEX_ROLE_NOUN, 0u);
    }

    lex_decode_cand_t cands[4];
    uint32_t n1 = lex_viterbi_decode_token(&qw, &ppm, &tm, NULL, 0u, (const uint8_t *)"gti", 3u, cands, 4u);
    if (n1 == 0u || !lv_streq_exact(cands[0].text, "git")) return 1;

    uint32_t n2 = lex_viterbi_decode_token(&qw, &ppm, &tm, NULL, 0u, (const uint8_t *)"cmomit", 6u, cands, 4u);
    if (n2 == 0u || !lv_streq_exact(cands[0].text, "commit")) return 2;

    uint32_t n3 = lex_viterbi_decode_token(&qw, &ppm, &tm, NULL, 0u, (const uint8_t *)"su3cl3", 6u, cands, 4u);
    if (n3 == 0u || cands[0].mode != LEX_MODE_ZH_BOPO) return 3;

    char comp[32];
    if (!lex_viterbi_complete_prefix(&ppm, &tm, NULL, 0u, (const uint8_t *)"vit", 3u, comp, sizeof(comp))) return 4;
    if (!lv_streq_exact(comp, "viterbi")) return 5;
    return 0;
}
