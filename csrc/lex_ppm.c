/* SPDX-License-Identifier: MIT */
#include "lex_ppm.h"

/* Pure-GPR Order-4 PPM-D Context-Tree Language Model:
 * zero FPU, zero SIMD, zero sdiv/udiv, zero libc, zero heap allocation. */

/* 16-segment lookup table for log2(1 + i/16) in Q16.16 (linearly interpolated). */
static const int32_t kLog2FracQ16[17] = {
    0, 5728, 11136, 16264, 21149, 25820, 30301, 34614,
    38776, 42802, 46704, 50493, 54178, 57766, 61266, 64683,
    65536
};

static uint64_t lp_udiv64(uint64_t num, uint64_t den) {
    if (den == UINT64_C(0) || num < den) return UINT64_C(0);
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

static uint32_t lp_clz32(uint32_t x) {
    uint32_t v = x | 1u;
    uint32_t c = 0u;
    for (uint32_t i = 0u; i < 31u; ++i) {
        if ((v & UINT32_C(0x80000000)) != 0u) break;
        v <<= 1u;
        c++;
    }
    return c;
}

static int32_t lp_log2_u32_q16(uint32_t x) {
    if (x <= 1u) return 0;
    uint32_t k = 31u - lp_clz32(x);
    /* Shift x so bit `k` lands at bit 16 -> top 4 frac bits in bits [15..12], rest [11..0]. */
    uint64_t norm = (k >= 16u) ? ((uint64_t)x >> (k - 16u)) : ((uint64_t)x << (16u - k));
    uint32_t frac16 = (uint32_t)(norm & UINT64_C(0xFFFF));
    uint32_t seg = (frac16 >> 12u) & 15u;
    uint32_t sub = frac16 & UINT32_C(0xFFF);
    int32_t lo = kLog2FracQ16[seg];
    int32_t hi = (seg == 15u) ? INT32_C(65536) : kLog2FracQ16[seg + 1u];
    int32_t interp = lo + (int32_t)(((int64_t)(hi - lo) * (int64_t)sub) >> 12);
    return (int32_t)(k << 16u) + interp;
}

int32_t lex_ppm_neg_log2_ratio_q16(uint32_t num, uint32_t den) {
    if (den == 0u || num == 0u) return INT32_C(12) << 16;
    if (num >= den) return 0;
    int32_t diff = lp_log2_u32_q16(den) - lp_log2_u32_q16(num);
    return (diff > 0) ? diff : 0;
}

void lex_ppm_init(lex_ppm_t *p) {
    if (!p) return;
    for (uint32_t i = 0u; i < LEX_PPM_MAX_NODES; ++i) {
        p->nodes[i].child = LEX_PPM_NULL_IDX;
        p->nodes[i].sibling = LEX_PPM_NULL_IDX;
        p->nodes[i].count = 0u;
        p->nodes[i].distinct = 0u;
        p->nodes[i].sym = 0u;
        p->nodes[i].depth = 0u;
    }
    p->node_count = 1u; /* index 0 is root */
    p->root_sum = 0u;
    p->total_bytes = 0u;
}

static uint16_t lp_find_child(const lex_ppm_t *p, uint16_t parent, uint8_t sym) {
    if (parent == LEX_PPM_NULL_IDX || parent >= p->node_count) return LEX_PPM_NULL_IDX;
    uint16_t cur = p->nodes[parent].child;
    while (cur != LEX_PPM_NULL_IDX && cur < p->node_count) {
        if (p->nodes[cur].sym == sym) return cur;
        cur = p->nodes[cur].sibling;
    }
    return LEX_PPM_NULL_IDX;
}

static void lp_rescale_children(lex_ppm_t *p, uint16_t parent) {
    uint16_t new_dist = 0u;
    uint16_t cur = p->nodes[parent].child;
    while (cur != LEX_PPM_NULL_IDX && cur < p->node_count) {
        uint16_t c = (uint16_t)((p->nodes[cur].count + 1u) >> 1u);
        p->nodes[cur].count = (c > 0u) ? c : 1u;
        new_dist++;
        cur = p->nodes[cur].sibling;
    }
    p->nodes[parent].distinct = new_dist;
}

static uint16_t lp_add_or_inc_child(lex_ppm_t *p, uint16_t parent, uint8_t sym, uint8_t depth) {
    uint16_t cur = lp_find_child(p, parent, sym);
    if (cur != LEX_PPM_NULL_IDX) {
        if (p->nodes[cur].count >= UINT16_C(8192)) lp_rescale_children(p, parent);
        p->nodes[cur].count++;
        return cur;
    }
    if (p->node_count >= LEX_PPM_MAX_NODES) return LEX_PPM_NULL_IDX;
    uint16_t idx = p->node_count++;
    p->nodes[idx].child = LEX_PPM_NULL_IDX;
    p->nodes[idx].sibling = p->nodes[parent].child;
    p->nodes[idx].count = 1u;
    p->nodes[idx].distinct = 0u;
    p->nodes[idx].sym = sym;
    p->nodes[idx].depth = depth;
    p->nodes[parent].child = idx;
    p->nodes[parent].distinct++;
    return idx;
}

void lex_ppm_observe_byte(lex_ppm_t *p, const uint8_t *ctx, uint32_t ctx_len, uint8_t ch) {
    if (!p) return;
    uint32_t use_len = (ctx_len <= LEX_PPM_ORDER) ? ctx_len : LEX_PPM_ORDER;
    uint32_t start = (ctx && ctx_len > use_len) ? (ctx_len - use_len) : 0u;

    /* Update each suffix length 0..use_len along the trie */
    lp_add_or_inc_child(p, 0u, ch, 1u);
    if (p->root_sum < UINT16_C(65000)) p->root_sum++;

    for (uint32_t suf = 1u; suf <= use_len; ++suf) {
        uint16_t node = 0u;
        bool ok = true;
        for (uint32_t k = use_len - suf; k < use_len; ++k) {
            node = lp_find_child(p, node, ctx[start + k]);
            if (node == LEX_PPM_NULL_IDX) {
                ok = false;
                break;
            }
        }
        if (ok) {
            lp_add_or_inc_child(p, node, ch, (uint8_t)(suf + 1u));
        }
    }
    p->total_bytes++;
}

uint64_t lex_ppm_train_bytes(lex_ppm_t *p, const uint8_t *buf, uint32_t len) {
    if (!p || !buf) return UINT64_C(0);
    uint64_t total_bits = UINT64_C(0);
    for (uint32_t i = 0u; i < len; ++i) {
        uint32_t cl = (i <= LEX_PPM_ORDER) ? i : LEX_PPM_ORDER;
        const uint8_t *cptr = (cl > 0u) ? (buf + (i - cl)) : buf;
        total_bits += (uint64_t)(uint32_t)lex_ppm_char_bits_q16(p, cptr, cl, buf[i]);
        lex_ppm_observe_byte(p, cptr, cl, buf[i]);
    }
    return total_bits;
}

int32_t lex_ppm_char_bits_q16(const lex_ppm_t *p, const uint8_t *ctx, uint32_t ctx_len, uint8_t ch) {
    if (!p || p->total_bytes == 0u) {
        return lp_log2_u32_q16(LEX_PPM_ALPHA_SIZE);
    }
    uint32_t use_len = (ctx_len <= LEX_PPM_ORDER) ? ctx_len : LEX_PPM_ORDER;
    uint32_t start = (ctx && ctx_len > use_len) ? (ctx_len - use_len) : 0u;

    uint8_t excluded[256];
    for (uint32_t i = 0u; i < 256u; ++i) excluded[i] = 0u;

    int32_t bits_acc = 0;

    for (int32_t suf = (int32_t)use_len; suf >= 0; --suf) {
        uint16_t node = 0u;
        bool ok = true;
        if (suf > 0) {
            for (uint32_t k = use_len - (uint32_t)suf; k < use_len; ++k) {
                node = lp_find_child(p, node, ctx[start + k]);
                if (node == LEX_PPM_NULL_IDX) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok || p->nodes[node].child == LEX_PPM_NULL_IDX) continue;

        uint32_t c_sum = 0u;
        uint32_t dist = 0u;
        uint32_t match_cnt = 0u;
        uint16_t cur = p->nodes[node].child;
        while (cur != LEX_PPM_NULL_IDX && cur < p->node_count) {
            uint8_t sym = p->nodes[cur].sym;
            if (!excluded[sym]) {
                c_sum += (uint32_t)p->nodes[cur].count;
                dist++;
                if (sym == ch) match_cnt = (uint32_t)p->nodes[cur].count;
            }
            cur = p->nodes[cur].sibling;
        }
        if (c_sum == 0u || dist == 0u) continue;

        uint32_t denom = c_sum << 1u; /* Method-D scaling */
        if (match_cnt > 0u) {
            uint32_t numer = (match_cnt << 1u) - 1u;
            return bits_acc + lex_ppm_neg_log2_ratio_q16(numer, denom);
        }
        bits_acc += lex_ppm_neg_log2_ratio_q16(dist, denom);

        cur = p->nodes[node].child;
        while (cur != LEX_PPM_NULL_IDX && cur < p->node_count) {
            excluded[p->nodes[cur].sym] = 1u;
            cur = p->nodes[cur].sibling;
        }
    }

    uint32_t unseen = 0u;
    for (uint32_t c = 32u; c < 127u; ++c) {
        if (!excluded[c]) unseen++;
    }
    if (!excluded[10u]) unseen++;
    if (unseen == 0u) unseen = 1u;
    return bits_acc + lp_log2_u32_q16(unseen);
}

void lex_ppm_next_key_prior(const lex_ppm_t *p,
                            const uint8_t *ctx,
                            uint32_t ctx_len,
                            int32_t out_prob_q16[128],
                            int32_t out_bits_q16[128]) {
    uint64_t weights[128];
    for (uint32_t c = 0u; c < 128u; ++c) weights[c] = UINT64_C(0);

    uint64_t sum_w = UINT64_C(0);
    for (uint32_t c = 32u; c < 127u; ++c) {
        int32_t bits = lex_ppm_char_bits_q16(p, ctx, ctx_len, (uint8_t)c);
        if (out_bits_q16) out_bits_q16[c] = bits;
        /* Convert bits (Q16) -> integer weight w = 2^(12 - bits): shift integer & linear frac */
        int32_t b_clamp = (bits > (12 << 16)) ? (12 << 16) : ((bits < 0) ? 0 : bits);
        uint32_t int_b = (uint32_t)(b_clamp >> 16);
        uint32_t frac = (uint32_t)(b_clamp & 0xFFFF);
        uint64_t base = UINT64_C(1) << (16u - (int_b > 15u ? 15u : int_b));
        uint64_t w = base - ((base * (uint64_t)frac) >> 17u);
        if (w < UINT64_C(1)) w = UINT64_C(1);
        weights[c] = w;
        sum_w += w;
    }
    for (uint32_t c = 0u; c < 32u; ++c) {
        if (out_bits_q16) out_bits_q16[c] = (c == 10u) ? lex_ppm_char_bits_q16(p, ctx, ctx_len, 10u) : (10 << 16);
        if (out_prob_q16) out_prob_q16[c] = 0;
    }
    if (out_bits_q16) out_bits_q16[127] = 10 << 16;
    if (out_prob_q16) {
        out_prob_q16[127] = 0;
        uint64_t norm_sum = UINT64_C(0);
        for (uint32_t c = 32u; c < 127u; ++c) {
            uint64_t pq = lp_udiv64(weights[c] << 16u, (sum_w > 0u) ? sum_w : UINT64_C(1));
            out_prob_q16[c] = (int32_t)pq;
            norm_sum += pq;
        }
        /* Assign tiny rounding residual to space key (' ') so total sums cleanly to 65536 */
        if (norm_sum < UINT64_C(65536)) {
            out_prob_q16[(uint8_t)' '] += (int32_t)(UINT64_C(65536) - norm_sum);
        }
    }
}

int lex_ppm_selftest(void) {
    static lex_ppm_t ppm;
    lex_ppm_init(&ppm);
    const char *sample = "viterbi lattice decoding adapts online; viterbi lattice decoding adapts online; ";
    uint32_t slen = 0u;
    while (sample[slen]) slen++;

    int32_t before = lex_ppm_char_bits_q16(&ppm, (const uint8_t *)"viter", 5u, (uint8_t)'b');
    uint64_t b1 = lex_ppm_train_bytes(&ppm, (const uint8_t *)sample, slen >> 1u);
    uint64_t b2 = lex_ppm_train_bytes(&ppm, (const uint8_t *)sample + (slen >> 1u), slen - (slen >> 1u));
    int32_t after = lex_ppm_char_bits_q16(&ppm, (const uint8_t *)"viter", 5u, (uint8_t)'b');

    if (!(after < before && b2 < b1)) return 1;
    int32_t probs[128], bits[128];
    lex_ppm_next_key_prior(&ppm, (const uint8_t *)"viter", 5u, probs, bits);
    int64_t psum = 0;
    for (uint32_t i = 0u; i < 128u; ++i) psum += probs[i];
    if (psum != 65536 || probs[(uint8_t)'b'] <= probs[(uint8_t)'z']) return 2;
    return 0;
}
