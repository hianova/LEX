/* SPDX-License-Identifier: MIT */
#include "lex_geom.h"
#include "lex_flow_slip.h"

#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
#include "searu.h"
#endif

/* Pure-GPR Q16.16 Keyboard Geometry backed by FLOW FIR-emitted slip kernel & SEARU optimizer:
 * zero FPU, zero SIMD, zero sdiv/udiv, zero libc, zero heap allocation. */

/* Physical 3x10 staggered ANSI slot coordinates in Q16.16 mm (19.05mm key pitch). */
static const int32_t kRowXOffQ16[3] = {
    INT32_C(0),        /* Top row: 0.00 mm stagger */
    INT32_C(312115),   /* Home row: +4.7625 mm */
    INT32_C(936346)    /* Bottom row: +14.2875 mm */
};

static const int32_t kPitchQ16 = INT32_C(1248461); /* 19.05 mm */

static const uint8_t kSlotFinger[LEX_GEOM_KEYS] = {
    0u, 1u, 2u, 3u, 3u, 4u, 4u, 5u, 6u, 7u,
    0u, 1u, 2u, 3u, 3u, 4u, 4u, 5u, 6u, 7u,
    0u, 1u, 2u, 3u, 3u, 4u, 4u, 5u, 6u, 7u
};

static const uint8_t kSlotHand[LEX_GEOM_KEYS] = {
    0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u,
    0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u,
    0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u
};

/* Base biomechanical key effort in Q16.16 (home row lowest, pinky & stretch higher). */
static const uint32_t kSlotBaseEffortQ16[LEX_GEOM_KEYS] = {
    144179u, 117965u, 104858u, 111411u, 157286u, 163840u, 111411u, 104858u, 117965u, 144179u,
     98304u,  78643u,  65536u,  65536u, 124518u, 124518u,  65536u,  65536u,  78643u,  98304u,
    176947u, 150733u, 137626u, 111411u, 170394u, 150733u, 104858u, 137626u, 150733u, 176947u
};

static uint64_t lg_udiv64(uint64_t num, uint64_t den) {
    if (den == UINT64_C(0)) return UINT64_C(0);
    if (num < den) return UINT64_C(0);
    uint64_t q = UINT64_C(0);
    uint64_t r = UINT64_C(0);
    for (int i = 63; i >= 0; --i) {
        r = (r << 1u) | ((num >> (uint32_t)i) & UINT64_C(1));
        if (r >= den) {
            r -= den;
            q |= (UINT64_C(1) << (uint32_t)i);
        }
    }
    return q;
}

#if !defined(__SIZEOF_INT128__) || defined(__wasm32__)
static uint64_t lg_splitmix64(uint64_t *state) {
    uint64_t x = *state + UINT64_C(0x9E3779B97F4A7C15);
    *state = x;
    x = (x ^ (x >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31u);
}
#endif

static void lg_copy_str(char *dst, size_t cap, const char *src) {
    size_t i = 0u;
    if (!dst || cap == 0u) return;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

static uint8_t lg_ascii_lower(uint8_t c) {
    if (c >= (uint8_t)'A' && c <= (uint8_t)'Z') {
        return (uint8_t)(c + ((uint8_t)'a' - (uint8_t)'A'));
    }
    return c;
}

static void lg_build_layout(lex_layout_t *l, const uint8_t keys30[LEX_GEOM_KEYS], const char *name) {
    for (uint32_t i = 0u; i < 128u; ++i) l->ch_to_slot[i] = -1;
    for (uint32_t r = 0u; r < 3u; ++r) {
        for (uint32_t c = 0u; c < 10u; ++c) {
            uint32_t s = r * 10u + c;
            uint8_t ch = keys30[s];
            l->x_q16[s] = kRowXOffQ16[r] + (int32_t)c * kPitchQ16;
            l->y_q16[s] = (int32_t)r * kPitchQ16;
            l->key_ch[s] = ch;
            l->finger[s] = kSlotFinger[s];
            l->hand[s] = kSlotHand[s];
            l->row[s] = (uint8_t)r;
            if (ch < 128u) {
                l->ch_to_slot[ch] = (int8_t)s;
                if (ch >= (uint8_t)'a' && ch <= (uint8_t)'z') {
                    l->ch_to_slot[(uint8_t)(ch - 32u)] = (int8_t)s;
                }
            }
        }
    }
    lg_copy_str(l->name, sizeof(l->name), name);
}

void lex_geom_init_qwerty(lex_layout_t *l) {
    if (!l) return;
    static const uint8_t kQwerty[LEX_GEOM_KEYS] = {
        'q','w','e','r','t','y','u','i','o','p',
        'a','s','d','f','g','h','j','k','l',';',
        'z','x','c','v','b','n','m',',','.','/'
    };
    lg_build_layout(l, kQwerty, "QWERTY");
}

void lex_geom_init_colemak_dh(lex_layout_t *l) {
    if (!l) return;
    static const uint8_t kColemakDh[LEX_GEOM_KEYS] = {
        'q','w','f','p','b','j','l','u','y',';',
        'a','r','s','t','g','m','n','e','i','o',
        'z','x','c','d','v','k','h',',','.','/'
    };
    lg_build_layout(l, kColemakDh, "Colemak-DH");
}

static int32_t lg_dist_bits_from_dxy(int64_t dx_q16, int64_t dy_q16) {
    /* Delegate Q16.16 distance-to-Gaussian-bits calculation directly to the Z3-verified
     * FLOW FIR kernel (`lex_flow_slip_eval` generated from `spec/lex_slip_kernel_a.fasm`). */
    const int64_t kMaxD = INT64_C(0x3FFFFFFF);
    int64_t ax = (dx_q16 == INT64_MIN) ? kMaxD : ((dx_q16 < 0) ? -dx_q16 : dx_q16);
    int64_t ay = (dy_q16 == INT64_MIN) ? kMaxD : ((dy_q16 < 0) ? -dy_q16 : dy_q16);
    if (ax > kMaxD) ax = kMaxD;
    if (ay > kMaxD) ay = kMaxD;
    uint64_t in[2] = { (uint64_t)ax, (uint64_t)ay };
    uint64_t out[1] = { UINT64_C(0) };
    lex_flow_slip_eval(in, out);
    return (int32_t)out[0];
}

int32_t lex_geom_slip_bits_q16(const lex_layout_t *l, uint8_t obs_ch, uint8_t intended_ch) {
    uint8_t oc = lg_ascii_lower(obs_ch);
    uint8_t ic = lg_ascii_lower(intended_ch);
    if (oc == ic) return 0;
    if (!l || oc >= 128u || ic >= 128u) return LEX_GEOM_MAX_BITS;
    int8_t s_obs = l->ch_to_slot[oc];
    int8_t s_int = l->ch_to_slot[ic];
    if (s_obs < 0 || s_int < 0) return LEX_GEOM_MAX_BITS;
    int64_t dx = (int64_t)l->x_q16[(uint32_t)s_obs] - (int64_t)l->x_q16[(uint32_t)s_int];
    int64_t dy = (int64_t)l->y_q16[(uint32_t)s_obs] - (int64_t)l->y_q16[(uint32_t)s_int];
    int32_t bits = lg_dist_bits_from_dxy(dx, dy);
    if (bits < INT32_C(65536)) bits = INT32_C(65536); /* >= 1.0 bit minimum non-identical penalty */
    return bits;
}

uint8_t lex_geom_adaptive_tap(const lex_layout_t *l,
                              int32_t tap_x_q16,
                              int32_t tap_y_q16,
                              const int32_t prior_bits_q16[128],
                              int32_t *out_best_score_q16) {
    if (!l) {
        if (out_best_score_q16) *out_best_score_q16 = LEX_GEOM_MAX_BITS;
        return 0u;
    }
    int32_t best_score = INT32_C(0x3FFFFFFF);
    uint8_t best_ch = l->key_ch[0];
    for (uint32_t s = 0u; s < LEX_GEOM_KEYS; ++s) {
        uint8_t ch = l->key_ch[s];
        int64_t dx = (int64_t)tap_x_q16 - (int64_t)l->x_q16[s];
        int64_t dy = (int64_t)tap_y_q16 - (int64_t)l->y_q16[s];
        int32_t ch_bits = lg_dist_bits_from_dxy(dx, dy);
        int32_t lm_bits = (prior_bits_q16 && ch < 128u) ? prior_bits_q16[ch] : 0;
        if (lm_bits < 0) lm_bits = 0;
        int32_t score = ch_bits + lm_bits;
        if (score < best_score) {
            best_score = score;
            best_ch = ch;
        }
    }
    if (out_best_score_q16) *out_best_score_q16 = best_score;
    return best_ch;
}

void lex_geom_eval_layout(const lex_layout_t *l,
                          const uint32_t bigram_counts[26][26],
                          lex_layout_metrics_t *out_metrics) {
    if (!l || !bigram_counts || !out_metrics) return;
    uint64_t total = UINT64_C(0);
    uint64_t sfb = UINT64_C(0);
    uint64_t sfs = UINT64_C(0);
    uint64_t alt = UINT64_C(0);
    uint64_t inroll = UINT64_C(0);
    uint64_t effort_acc = UINT64_C(0);

    for (uint32_t a = 0u; a < 26u; ++a) {
        int8_t sa = l->ch_to_slot[(uint8_t)('a' + a)];
        if (sa < 0) continue;
        uint32_t fa = l->finger[(uint32_t)sa];
        uint32_t ha = l->hand[(uint32_t)sa];
        uint32_t ra = l->row[(uint32_t)sa];
        uint64_t base_a = (uint64_t)kSlotBaseEffortQ16[(uint32_t)sa];

        for (uint32_t b = 0u; b < 26u; ++b) {
            uint32_t cnt = bigram_counts[a][b];
            if (cnt == 0u) continue;
            int8_t sb = l->ch_to_slot[(uint8_t)('a' + b)];
            if (sb < 0) continue;
            total += (uint64_t)cnt;
            effort_acc += (uint64_t)cnt * (base_a >> 8u);

            if (a == b) continue; /* repeated letter is tap, not SFB */
            uint32_t fb = l->finger[(uint32_t)sb];
            uint32_t hb = l->hand[(uint32_t)sb];
            uint32_t rb = l->row[(uint32_t)sb];

            if (ha != hb) {
                alt += (uint64_t)cnt;
            } else {
                if (fa == fb) {
                    sfb += (uint64_t)cnt;
                    uint32_t rdiff = (ra > rb) ? (ra - rb) : (rb - ra);
                    if (rdiff == 2u) {
                        sfs += (uint64_t)cnt;
                        effort_acc += (uint64_t)cnt * UINT64_C(2200);
                    } else {
                        effort_acc += (uint64_t)cnt * UINT64_C(1350);
                    }
                } else {
                    /* Scissor stretch on adjacent non-same fingers with 2-row jump */
                    uint32_t fdiff = (fa > fb) ? (fa - fb) : (fb - fa);
                    uint32_t rdiff = (ra > rb) ? (ra - rb) : (rb - ra);
                    if (fdiff == 1u && rdiff == 2u) {
                        sfs += (uint64_t)cnt;
                        effort_acc += (uint64_t)cnt * UINT64_C(650);
                    }
                    /* Inward roll: outside -> inside finger on same hand */
                    bool inward = (ha == 0u) ? (fa < fb) : (fa > fb);
                    if (inward) {
                        inroll += (uint64_t)cnt;
                    }
                }
            }
        }
    }

    out_metrics->total_bigrams = total;
    if (total == UINT64_C(0)) {
        out_metrics->sfb_bps = 0u;
        out_metrics->sfs_bps = 0u;
        out_metrics->alt_bps = 0u;
        out_metrics->inroll_bps = 0u;
        out_metrics->effort_q16 = 0u;
        return;
    }
    out_metrics->sfb_bps = (uint32_t)lg_udiv64(sfb * UINT64_C(10000), total);
    out_metrics->sfs_bps = (uint32_t)lg_udiv64(sfs * UINT64_C(10000), total);
    out_metrics->alt_bps = (uint32_t)lg_udiv64(alt * UINT64_C(10000), total);
    out_metrics->inroll_bps = (uint32_t)lg_udiv64(inroll * UINT64_C(10000), total);

    /* Composite effort (lower = better): SFB + 0.5*SFS + base_effort - 0.15*InRoll - 0.05*Alt */
    uint64_t mean_base_q16 = lg_udiv64(effort_acc << 8u, total);
    int64_t score = (int64_t)mean_base_q16 +
                    ((int64_t)out_metrics->sfb_bps * INT64_C(180)) +
                    ((int64_t)out_metrics->sfs_bps * INT64_C(90)) -
                    ((int64_t)out_metrics->inroll_bps * INT64_C(18)) -
                    ((int64_t)out_metrics->alt_bps * INT64_C(6));
    out_metrics->effort_q16 = (score > 0) ? (uint32_t)score : 0u;
}

static void lg_copy_layout(lex_layout_t *dst, const lex_layout_t *src) {
    for (uint32_t i = 0u; i < LEX_GEOM_KEYS; ++i) {
        dst->x_q16[i] = src->x_q16[i];
        dst->y_q16[i] = src->y_q16[i];
        dst->key_ch[i] = src->key_ch[i];
        dst->finger[i] = src->finger[i];
        dst->hand[i] = src->hand[i];
        dst->row[i] = src->row[i];
    }
    for (uint32_t i = 0u; i < 128u; ++i) dst->ch_to_slot[i] = src->ch_to_slot[i];
    lg_copy_str(dst->name, sizeof(dst->name), src->name);
}

static void lg_swap_slots(lex_layout_t *l, uint32_t a, uint32_t b) {
    uint8_t ca = l->key_ch[a];
    uint8_t cb = l->key_ch[b];
    if (ca == cb) return;
    l->key_ch[a] = cb;
    l->key_ch[b] = ca;
    if (ca < 128u) {
        l->ch_to_slot[ca] = (int8_t)b;
        if (ca >= (uint8_t)'a' && ca <= (uint8_t)'z') l->ch_to_slot[(uint8_t)(ca - 32u)] = (int8_t)b;
    }
    if (cb < 128u) {
        l->ch_to_slot[cb] = (int8_t)a;
        if (cb >= (uint8_t)'a' && cb <= (uint8_t)'z') l->ch_to_slot[(uint8_t)(cb - 32u)] = (int8_t)a;
    }
}

void lex_geom_optimize_layout(const lex_layout_t *init_layout,
                              const uint32_t bigram_counts[26][26],
                              uint32_t iters,
                              uint64_t seed,
                              lex_layout_t *out_best,
                              lex_layout_metrics_t *out_metrics) {
    if (!init_layout || !bigram_counts || !out_best || !out_metrics) return;
    lex_layout_t cur;
    lg_copy_layout(&cur, init_layout);
    lg_copy_layout(out_best, init_layout);

    lex_layout_metrics_t cur_m;
    lex_geom_eval_layout(&cur, bigram_counts, &cur_m);
    *out_metrics = cur_m;

    uint32_t best_eff = cur_m.effort_q16;
    uint32_t cur_eff = cur_m.effort_q16;
    uint64_t rng = seed ? seed : UINT64_C(0x4C45585F4F505431);
    uint32_t total_iters = (iters > 0u) ? iters : 1u;
    uint32_t stagnation = 0u;

    for (uint32_t step = 0u; step < total_iters; ++step) {
        uint32_t swap_s1[4], swap_s2[4];
        uint32_t n_swaps = 1u;
#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
        uint64_t bar_mask = UINT64_C(0) - (uint64_t)(stagnation >= 64u);
        uint32_t chaos_q8 = searu_adapt_chaos_q8(stagnation, bar_mask);
        uint64_t black_swan = UINT64_C(0);
        uint64_t jump = searu_zipf_jump(&rng, chaos_q8, &black_swan);
        n_swaps = 1u + (uint32_t)((jump - UINT64_C(1)) & UINT64_C(3));
        if (!black_swan && n_swaps > 2u) n_swaps = 1u;
#else
        (void)stagnation;
#endif

        uint32_t done_swaps = 0u;
        for (uint32_t k = 0u; k < n_swaps; ++k) {
            uint32_t s1 = 0u, s2 = 0u;
            for (uint32_t t = 0u; t < 4u; ++t) {
#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
                s1 = searu_Bounded_u32(searu_rng_next(&rng), LEX_GEOM_KEYS);
#else
                uint32_t r1 = (uint32_t)(lg_splitmix64(&rng) >> 32u);
                s1 = (uint32_t)(((uint64_t)r1 * (uint64_t)LEX_GEOM_KEYS) >> 32u);
#endif
                if (s1 >= LEX_GEOM_KEYS) s1 = 0u;
                uint8_t ch1 = cur.key_ch[s1];
                if (ch1 >= (uint8_t)'a' && ch1 <= (uint8_t)'z') break;
            }
            for (uint32_t t = 0u; t < 4u; ++t) {
#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
                s2 = searu_Bounded_u32(searu_rng_next(&rng), LEX_GEOM_KEYS);
#else
                uint32_t r2 = (uint32_t)(lg_splitmix64(&rng) >> 32u);
                s2 = (uint32_t)(((uint64_t)r2 * (uint64_t)LEX_GEOM_KEYS) >> 32u);
#endif
                if (s2 >= LEX_GEOM_KEYS) s2 = 1u;
                uint8_t ch2 = cur.key_ch[s2];
                if (s2 != s1 && ch2 >= (uint8_t)'a' && ch2 <= (uint8_t)'z') break;
            }
            if (s1 == s2 || cur.key_ch[s1] < (uint8_t)'a' || cur.key_ch[s2] < (uint8_t)'a') continue;
            lg_swap_slots(&cur, s1, s2);
            swap_s1[done_swaps] = s1;
            swap_s2[done_swaps] = s2;
            done_swaps++;
        }
        if (done_swaps == 0u) continue;

        lex_layout_metrics_t cand_m;
        lex_geom_eval_layout(&cur, bigram_counts, &cand_m);

        uint64_t rem = (uint64_t)(total_iters - step);
        uint32_t temp = (uint32_t)lg_udiv64(rem * UINT64_C(12000), (uint64_t)total_iters);
#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
        uint64_t r_acc = searu_rng_next(&rng);
#else
        uint64_t r_acc = lg_splitmix64(&rng);
#endif
        uint32_t accept_thr = cur_eff + ((uint32_t)(r_acc & UINT64_C(0xFF)) * (temp >> 8u));
        if (cand_m.effort_q16 <= cur_eff || cand_m.effort_q16 <= accept_thr) {
            cur_eff = cand_m.effort_q16;
            if (cur_eff < best_eff) {
                best_eff = cur_eff;
                lg_copy_layout(out_best, &cur);
                *out_metrics = cand_m;
                stagnation = 0u;
            } else {
                stagnation++;
            }
        } else {
            while (done_swaps > 0u) {
                --done_swaps;
                lg_swap_slots(&cur, swap_s1[done_swaps], swap_s2[done_swaps]);
            }
            stagnation++;
        }
    }
    lg_copy_str(out_best->name, sizeof(out_best->name), "LEX-Opt");
}

int lex_geom_selftest(void) {
    lex_layout_t qw, cm;
    lex_geom_init_qwerty(&qw);
    lex_geom_init_colemak_dh(&cm);
    if (lex_geom_slip_bits_q16(&qw, 't', 't') != 0) return 1;
    int32_t adj = lex_geom_slip_bits_q16(&qw, 'y', 't');
    int32_t far = lex_geom_slip_bits_q16(&qw, 'p', 'q');
    if (!(adj > 0 && adj < far)) return 2;

    /* Adaptive Hitbox test: tap halfway between 'e' (col 2, row 0) and 'r' (col 3, row 0).
     * Stronger prior on 'r' must win the midpoint tap! */
    int32_t prior[128];
    for (uint32_t i = 0u; i < 128u; ++i) prior[i] = INT32_C(8) * LEX_GEOM_Q16_ONE;
    prior[(uint8_t)'e'] = INT32_C(5) * LEX_GEOM_Q16_ONE;
    prior[(uint8_t)'r'] = INT32_C(1) * LEX_GEOM_Q16_ONE;
    int32_t mid_x = (qw.x_q16[2] + qw.x_q16[3]) >> 1;
    int32_t mid_y = qw.y_q16[2];
    uint8_t hit = lex_geom_adaptive_tap(&qw, mid_x, mid_y, prior, NULL);
    if (hit != (uint8_t)'r') return 3;

    /* Layout optimizer test: synthetic high-'ed'/'de' corpus should eliminate QWERTY SFB */
    uint32_t bg[26][26];
    for (uint32_t a = 0u; a < 26u; ++a) {
        for (uint32_t b = 0u; b < 26u; ++b) bg[a][b] = 0u;
    }
    bg['e' - 'a']['d' - 'a'] = 500u;
    bg['d' - 'a']['e' - 'a'] = 500u;
    bg['t' - 'a']['h' - 'a'] = 400u;
    bg['h' - 'a']['e' - 'a'] = 400u;
    lex_layout_metrics_t m0, m1;
    lex_geom_eval_layout(&qw, bg, &m0);
    lex_layout_t best;
    lex_geom_optimize_layout(&qw, bg, 1500u, UINT64_C(0x1234), &best, &m1);
    if (!(m1.sfb_bps < m0.sfb_bps && m1.effort_q16 < m0.effort_q16)) return 4;
    return 0;
}
