/* SPDX-License-Identifier: MIT */
#include "lex_time.h"

/* Freestanding Pure-C17 Diachronic Evolution Engine (`Time` aligned):
 * zero libc, zero heap, zero FPU/SIMD, zero sdiv/udiv, zero NSW UB. */

#define LT_SHORT_IMPULSE_UNIT UINT32_C(16)
#define LT_JSD_SHIFT_Q16      INT32_C(16384) /* 0.25 bits regime-shift trigger */
#define LT_JSD_COOLDOWN_TICKS UINT32_C(10)

static uint32_t lt_strlen(const char *s) {
    uint32_t n = 0u;
    while (s && s[n]) n++;
    return n;
}

static void lt_copy_trunc(char *dst, uint32_t cap, const char *src) {
    if (!dst || cap == 0u) return;
    uint32_t i = 0u;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    while (i < cap) dst[i++] = '\0';
}

static bool lt_streq(const char *a, const char *b) {
    uint32_t i = 0u;
    while (a && b && (a[i] || b[i])) {
        if (a[i] != b[i]) return false;
        i++;
    }
    return true;
}

static uint32_t lt_popcnt32(uint32_t x) {
    x = x - ((x >> 1u) & UINT32_C(0x55555555));
    x = (x & UINT32_C(0x33333333)) + ((x >> 2u) & UINT32_C(0x33333333));
    return (((x + (x >> 4u)) & UINT32_C(0x0F0F0F0F)) * UINT32_C(0x01010101)) >> 24u;
}

static uint32_t lt_popcnt64(uint64_t x) {
    return lt_popcnt32((uint32_t)(x & UINT64_C(0xFFFFFFFF))) +
           lt_popcnt32((uint32_t)(x >> 32u));
}

static uint64_t lt_udiv64(uint64_t num, uint64_t den) {
    if (den == UINT64_C(0) || num < den) return UINT64_C(0);
    uint64_t q = UINT64_C(0), r = UINT64_C(0);
    for (int i = 63; i >= 0; --i) {
        r = (r << 1u) | ((num >> (uint32_t)i) & UINT64_C(1));
        if (r >= den) { r -= den; q |= (UINT64_C(1) << (uint32_t)i); }
    }
    return q;
}

/* Reset non-identity emergent metadata for a freshly allocated/evicted unit slot. */
static void lt_reset_unit_metadata(lex_time_unit_t *u) {
    for (uint32_t s = 0u; s < LEX_TIME_PROBE_SLOTS; ++s) {
        u->probe_counts[s] = 0u;
    }
    u->fiber_obs = 0u;
    u->topic_fiber = UINT64_C(0);
    u->induced_aspect = 0u;
    u->pad[0] = 0u;
    u->pad[1] = 0u;
    u->pad[2] = 0u;
}

/* Compute exact per-unit discrete Jensen-Shannon Divergence in Q16.16 bits:
 * P_i = short_count_i / sum(short_count), Q_i = count_i / sum(count).
 * Pure unsigned Q16/Q32 arithmetic with zero division-by-zero and zero NSW UB. */
static int32_t lt_compute_unit_jsd_q16(const lex_time_t *tm) {
    if (!tm || tm->unit_count == 0u) return 0;
    uint32_t n = tm->unit_count;
    if (n > LEX_TIME_MAX_UNITS) n = LEX_TIME_MAX_UNITS;

    uint64_t s_tot = UINT64_C(0);
    uint64_t l_tot = UINT64_C(0);
    for (uint32_t i = 0u; i < n; ++i) {
        s_tot += (uint64_t)tm->units[i].short_count;
        l_tot += (uint64_t)tm->units[i].count;
    }
    if (s_tot == UINT64_C(0) || l_tot == UINT64_C(0)) return 0;

    uint64_t jsd2_q32 = UINT64_C(0);
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t sc = tm->units[i].short_count;
        uint32_t lc = tm->units[i].count;
        if (sc == 0u && lc == 0u) continue;

        uint32_t p = (sc > 0u)
            ? (uint32_t)lt_udiv64((uint64_t)sc * UINT64_C(65536), s_tot)
            : 0u;
        uint32_t q = (lc > 0u)
            ? (uint32_t)lt_udiv64((uint64_t)lc * UINT64_C(65536), l_tot)
            : 0u;
        if (p == 0u && q == 0u) continue;

        /* 0.5*(p*log2(p/m) + q*log2(q/m)), m=(p+q)/2:
         * p*log2(2p/m2) + q*log2(2q/m2) = (p+q) - p*log2(m2/p) - q*log2(m2/q). */
        uint32_t m2 = p + q;
        uint64_t pos = ((uint64_t)m2) << 16u;
        uint64_t neg = UINT64_C(0);
        if (p > 0u) {
            int32_t lr_p = lex_ppm_neg_log2_ratio_q16(p, m2);
            if (lr_p > 0) neg += (uint64_t)p * (uint64_t)(uint32_t)lr_p;
        }
        if (q > 0u) {
            int32_t lr_q = lex_ppm_neg_log2_ratio_q16(q, m2);
            if (lr_q > 0) neg += (uint64_t)q * (uint64_t)(uint32_t)lr_q;
        }
        if (pos > neg) {
            jsd2_q32 += (pos - neg);
        }
    }

    uint64_t jsd_q16 = jsd2_q32 >> 17u;
    if (jsd_q16 > UINT64_C(655360)) jsd_q16 = UINT64_C(655360);
    return (int32_t)jsd_q16;
}

static int32_t lt_eval_mdl_gain_q16(const lex_ppm_t *ppm,
                                    const char *surface,
                                    const char *bopo_keys,
                                    uint32_t count,
                                    uint32_t dipole_components,
                                    uint32_t total_obs) {
    /* Estimate per-occurrence encoding cost as character/syllable stream vs atomic lexical unit.
     * byte_bits_q16: either exact PPM-D cross-entropy sum or key-stream coding floor (~2.8 bits/sym). */
    uint32_t slen = lt_strlen(surface);
    uint32_t klen = lt_strlen(bopo_keys);
    uint32_t sym_len = (klen > 0u) ? klen : slen;
    if (sym_len == 0u) return 0;

    uint32_t seq_u = 0u;
    if (ppm && ppm->total_bytes > 16u && klen == 0u) {
        for (uint32_t i = 0u; i < slen && i < 24u; ++i) {
            uint32_t clen = (i >= LEX_PPM_ORDER) ? LEX_PPM_ORDER : i;
            const uint8_t *ctx = (clen > 0u) ? (const uint8_t *)(surface + (i - clen)) : NULL;
            int32_t cb = lex_ppm_char_bits_q16(ppm, ctx, clen, (uint8_t)surface[i]);
            if (cb > 0) seq_u += (uint32_t)cb;
        }
    } else {
        uint32_t capped_len = (sym_len <= 64u) ? sym_len : 64u;
        seq_u = capped_len * UINT32_C(185000) + UINT32_C(65536);
    }
    if (seq_u < UINT32_C(131072)) seq_u = UINT32_C(131072); /* at least 2.0 bits */

    /* Unit code bits = -log2((count * dipole) / (total_obs + 16)) amortized + 6-bit schema overhead */
    uint32_t den = (total_obs <= UINT32_C(0x3FFFFFFF)) ? (total_obs + 16u) : UINT32_C(0x4000000F);
    uint32_t eff_num = count + (dipole_components > 1u ? (dipole_components - 1u) : 0u);
    if (eff_num > den) eff_num = den;
    int32_t unit_bits = lex_ppm_neg_log2_ratio_q16(eff_num, den);
    uint32_t unit_u = (unit_bits > 0) ? (uint32_t)unit_bits : 0u;
    uint32_t amort_u = (uint32_t)lt_udiv64(UINT64_C(6) * UINT64_C(65536), (uint64_t)(count > 0u ? count : 1u));
    uint32_t cost_u = unit_u + amort_u;

    /* ΔMDL > 0 iff grouping this unit compresses future streams more than storing the schema entry */
    if (seq_u >= cost_u) {
        uint32_t diff = seq_u - cost_u;
        if (diff > UINT32_C(0x3FFFFFFF)) diff = UINT32_C(0x3FFFFFFF);
        return (int32_t)diff;
    } else {
        uint32_t diff = cost_u - seq_u;
        if (diff > UINT32_C(0x3FFFFFFF)) diff = UINT32_C(0x3FFFFFFF);
        return -(int32_t)diff;
    }
}

static int32_t lt_compute_lm_bits(uint32_t count,
                                    uint32_t dipole_components,
                                    uint8_t phase,
                                    int32_t delta_mdl_q16,
                                    uint32_t is_zh) {
    /* Smooth frequency-plus-structure LM bits in [1.5 .. 5.5] bits */
    uint32_t eff = count + dipole_components;
    if (eff > 128u) eff = 128u;
    uint32_t base = is_zh ? UINT32_C(310000) : UINT32_C(340000); /* ~4.7..5.2 bits cold */
    int32_t disc_s = lex_ppm_neg_log2_ratio_q16(1u, eff + 1u);
    uint32_t discount = (disc_s > 0) ? ((uint32_t)disc_s >> 2u) : 0u;
    uint32_t phase_bonus = (phase == (uint8_t)LEX_PHASE_SCAR) ? UINT32_C(45000)
                         : ((phase == (uint8_t)LEX_PHASE_CRYSTALLIZING) ? UINT32_C(20000) : 0u);
    uint32_t mdl_bonus = (delta_mdl_q16 > 0) ? ((uint32_t)delta_mdl_q16 >> 4u) : 0u;
    if (mdl_bonus > UINT32_C(32768)) mdl_bonus = UINT32_C(32768);
    uint32_t sub = discount + phase_bonus + mdl_bonus;
    uint32_t bits = (base > sub) ? (base - sub) : 0u;
    if (bits < UINT32_C(98304)) bits = UINT32_C(98304);   /* >= 1.50 bits */
    if (bits > UINT32_C(360448)) bits = UINT32_C(360448); /* <= 5.50 bits (matches Z3 invariant!) */
    return (int32_t)bits;
}

void lex_time_init(lex_time_t *tm) {
    if (!tm) return;
    tm->unit_count = 0u;
    tm->tick = 0u;
    tm->scar_count = 0u;
    tm->impulse_count = 0u;
    tm->phase_shifts = 0u;
    tm->short_total = 0u;
    tm->long_total = 0u;
    tm->last_shift_tick = 0u;
    tm->last_jsd_q16 = 0;
    tm->peak_jsd_q16 = 0;
}

void lex_time_refresh_counts(lex_time_t *tm) {
    if (!tm) return;
    uint32_t sc = 0u, imp = 0u, stot = 0u, ltot = 0u;
    uint32_t n = (tm->unit_count <= LEX_TIME_MAX_UNITS) ? tm->unit_count : LEX_TIME_MAX_UNITS;
    for (uint32_t i = 0u; i < n; ++i) {
        if (tm->units[i].phase == (uint8_t)LEX_PHASE_SCAR) sc++;
        else imp++;
        if (stot <= UINT32_C(0x7FFFFFFF) - tm->units[i].short_count) {
            stot += tm->units[i].short_count;
        }
        if (ltot <= UINT32_C(0x7FFFFFFF) - tm->units[i].count) {
            ltot += tm->units[i].count;
        }
    }
    tm->scar_count = sc;
    tm->impulse_count = imp;
    tm->short_total = stot;
    tm->long_total = ltot;
}

uint32_t lex_time_find_surface(const lex_time_t *tm, const char *surface) {
    if (!tm || !surface || !surface[0]) return UINT32_MAX;
    uint32_t n = (tm->unit_count <= LEX_TIME_MAX_UNITS) ? tm->unit_count : LEX_TIME_MAX_UNITS;
    for (uint32_t i = 0u; i < n; ++i) {
        if (lt_streq(tm->units[i].surface, surface)) return i;
    }
    return UINT32_MAX;
}

static uint32_t lt_evict_stalest_impulse(const lex_time_t *tm) {
    /* Protect Scars: only evict Scars if all 512 slots are Scars. Prefer lowest delta_mdl / oldest tick. */
    uint32_t best_idx = 0u;
    uint8_t best_phase = UINT8_C(255);
    int32_t worst_mdl = INT32_MAX;
    uint32_t oldest_tick = UINT32_MAX;
    uint32_t n = (tm->unit_count <= LEX_TIME_MAX_UNITS) ? tm->unit_count : LEX_TIME_MAX_UNITS;
    for (uint32_t i = 0u; i < n; ++i) {
        const lex_time_unit_t *u = &tm->units[i];
        if (u->phase < best_phase ||
            (u->phase == best_phase &&
             (u->delta_mdl_q16 < worst_mdl ||
              (u->delta_mdl_q16 == worst_mdl && u->last_tick < oldest_tick)))) {
            best_idx = i;
            best_phase = u->phase;
            worst_mdl = u->delta_mdl_q16;
            oldest_tick = u->last_tick;
        }
    }
    return best_idx;
}

uint32_t lex_time_observe_unit(lex_time_t *tm,
                               const lex_ppm_t *ppm,
                               const char *surface,
                               const char *bopo_keys,
                               uint32_t ctx_hash,
                               uint8_t sem_role,
                               uint8_t sem_aspect) {
    if (!tm || !surface || !surface[0]) return UINT32_MAX;
    tm->tick++;

    /* Exponential decay (7/8 per tick) on fast recency counts across all active units */
    uint32_t cur_n = (tm->unit_count <= LEX_TIME_MAX_UNITS) ? tm->unit_count : LEX_TIME_MAX_UNITS;
    for (uint32_t i = 0u; i < cur_n; ++i) {
        tm->units[i].short_count = (tm->units[i].short_count * UINT32_C(7)) >> 3u;
    }

    uint32_t idx = lex_time_find_surface(tm, surface);
    uint32_t ctx_bit = UINT32_C(1) << (ctx_hash & 31u);
    bool is_zh = (bopo_keys && bopo_keys[0]) || (((uint8_t)surface[0]) >= 0x80u);

    if (idx == UINT32_MAX) {
        if (tm->unit_count < LEX_TIME_MAX_UNITS) {
            idx = tm->unit_count++;
        } else {
            idx = lt_evict_stalest_impulse(tm);
        }
        lex_time_unit_t *u = &tm->units[idx];
        lt_copy_trunc(u->surface, LEX_TIME_SURF_MAX, surface);
        lt_copy_trunc(u->bopo_keys, LEX_TIME_KEYS_MAX, bopo_keys ? bopo_keys : "");
        u->count = 1u;
        u->short_count = LT_SHORT_IMPULSE_UNIT;
        u->ctx_mask = ctx_bit;
        u->first_tick = tm->tick;
        u->last_tick = tm->tick;
        u->phase = (uint8_t)LEX_PHASE_IMPULSE;
        u->is_zh = is_zh ? 1u : 0u;
        u->sem_role = sem_role;
        u->sem_aspect = sem_aspect;
        lt_reset_unit_metadata(u);
    } else {
        lex_time_unit_t *u = &tm->units[idx];
        if (u->count < UINT32_C(1000000)) u->count++;
        if (u->short_count <= UINT32_C(1000000) - LT_SHORT_IMPULSE_UNIT) {
            u->short_count += LT_SHORT_IMPULSE_UNIT;
        }
        u->ctx_mask |= ctx_bit;
        u->last_tick = tm->tick;
        if (bopo_keys && bopo_keys[0] && !u->bopo_keys[0]) {
            lt_copy_trunc(u->bopo_keys, LEX_TIME_KEYS_MAX, bopo_keys);
            u->is_zh = 1u;
        }
        if (sem_role != (uint8_t)LEX_ROLE_UNKNOWN) u->sem_role = sem_role;
        if (sem_aspect != 0u) u->sem_aspect = sem_aspect;
    }

    lex_time_unit_t *u = &tm->units[idx];
    uint32_t dipoles = lt_popcnt32(u->ctx_mask);
    u->delta_mdl_q16 = lt_eval_mdl_gain_q16(ppm, u->surface, u->bopo_keys,
                                            u->count, dipoles, tm->tick);

    uint32_t age = tm->tick - u->first_tick;
    if (dipoles >= 2u && u->count >= 3u && age >= 2u && u->delta_mdl_q16 >= INT32_C(32768)) {
        u->phase = (uint8_t)LEX_PHASE_SCAR;
    } else if (dipoles >= 2u && u->count >= 2u && u->delta_mdl_q16 >= 0) {
        if (u->phase < (uint8_t)LEX_PHASE_CRYSTALLIZING) {
            u->phase = (uint8_t)LEX_PHASE_CRYSTALLIZING;
        }
    }
    u->lm_bits_q16 = lt_compute_lm_bits(u->count, dipoles, u->phase, u->delta_mdl_q16, u->is_zh);
    lex_time_refresh_counts(tm);

    /* Per-unit JSD phase-shift detector: compares fast recency (short_count) vs long horizon (count) */
    if (tm->tick >= 24u && tm->long_total >= 24u && tm->short_total > 0u) {
        tm->last_jsd_q16 = lt_compute_unit_jsd_q16(tm);
        if (tm->last_jsd_q16 > tm->peak_jsd_q16) {
            tm->peak_jsd_q16 = tm->last_jsd_q16;
        }
        if (tm->last_jsd_q16 > LT_JSD_SHIFT_Q16 &&
            (tm->last_shift_tick == 0u || tm->tick - tm->last_shift_tick >= LT_JSD_COOLDOWN_TICKS)) {
            tm->phase_shifts++;
            tm->last_shift_tick = tm->tick;
            /* Decay un-crystallized Impulses on regime shift while protecting Scars */
            uint32_t n_units = (tm->unit_count <= LEX_TIME_MAX_UNITS) ? tm->unit_count : LEX_TIME_MAX_UNITS;
            for (uint32_t i = 0u; i < n_units; ++i) {
                if (tm->units[i].phase == (uint8_t)LEX_PHASE_IMPULSE && tm->units[i].count > 1u) {
                    tm->units[i].count >>= 1u;
                }
            }
            lex_time_refresh_counts(tm);
        }
    }

    return idx;
}

uint32_t lex_time_observe_collision(lex_time_t *tm,
                                    const lex_ppm_t *ppm,
                                    const char *surf_a,
                                    const char *keys_a,
                                    const char *surf_b,
                                    const char *keys_b,
                                    uint32_t ctx_hash,
                                    uint8_t sem_role,
                                    uint8_t sem_aspect) {
    if (!tm || !surf_a || !surf_b || !surf_a[0] || !surf_b[0]) return UINT32_MAX;
    uint32_t la = lt_strlen(surf_a), lb = lt_strlen(surf_b);
    if (la + lb >= LEX_TIME_SURF_MAX) return UINT32_MAX;

    char joined_surf[LEX_TIME_SURF_MAX];
    for (uint32_t i = 0u; i < la; ++i) joined_surf[i] = surf_a[i];
    for (uint32_t j = 0u; j < lb; ++j) joined_surf[la + j] = surf_b[j];
    joined_surf[la + lb] = '\0';

    char joined_keys[LEX_TIME_KEYS_MAX];
    joined_keys[0] = '\0';
    if (keys_a && keys_a[0] && keys_b && keys_b[0]) {
        uint32_t ka = lt_strlen(keys_a), kb = lt_strlen(keys_b);
        if (ka + kb < LEX_TIME_KEYS_MAX) {
            for (uint32_t i = 0u; i < ka; ++i) joined_keys[i] = keys_a[i];
            for (uint32_t j = 0u; j < kb; ++j) joined_keys[ka + j] = keys_b[j];
            joined_keys[ka + kb] = '\0';
        }
    }
    return lex_time_observe_unit(tm, ppm, joined_surf, joined_keys, ctx_hash, sem_role, sem_aspect);
}

void lex_time_observe_probe(lex_time_t *tm,
                            uint32_t unit_id,
                            uint8_t probe_slot,
                            uint64_t fiber_ctx) {
    if (!tm || unit_id >= tm->unit_count || unit_id >= LEX_TIME_MAX_UNITS) return;
    lex_time_unit_t *u = &tm->units[unit_id];

    if (probe_slot < (uint8_t)LEX_TIME_PROBE_SLOTS) {
        if (u->probe_counts[probe_slot] < UINT32_C(1000000)) {
            u->probe_counts[probe_slot]++;
        }
        uint32_t best_cnt = 0u;
        uint8_t best_slot = u->induced_aspect;
        for (uint32_t s = 0u; s < LEX_TIME_PROBE_SLOTS; ++s) {
            if (u->probe_counts[s] > best_cnt) {
                best_cnt = u->probe_counts[s];
                best_slot = (uint8_t)s;
            }
        }
        if (best_cnt > 0u) {
            u->induced_aspect = best_slot;
        }
    }

    if (fiber_ctx != UINT64_C(0)) {
        if (lt_popcnt64(u->topic_fiber) >= 16u && (u->topic_fiber & fiber_ctx) == UINT64_C(0)) {
            u->topic_fiber = fiber_ctx;
        } else {
            u->topic_fiber |= fiber_ctx;
        }
        if (u->fiber_obs < UINT32_C(1000000)) {
            u->fiber_obs++;
        }
    }
}

uint8_t lex_time_unit_induced_aspect(const lex_time_t *tm, uint32_t unit_id) {
    if (!tm || unit_id >= tm->unit_count || unit_id >= LEX_TIME_MAX_UNITS) return 0u;
    return tm->units[unit_id].induced_aspect;
}

uint64_t lex_time_unit_topic_fiber(const lex_time_t *tm, uint32_t unit_id) {
    if (!tm || unit_id >= tm->unit_count || unit_id >= LEX_TIME_MAX_UNITS) return UINT64_C(0);
    return tm->units[unit_id].topic_fiber;
}

bool lex_time_restore_scar(lex_time_t *tm,
                           const char *surface,
                           const char *bopo_keys,
                           uint32_t count,
                           uint32_t ctx_mask) {
    if (!tm || !surface || !surface[0] || tm->unit_count >= LEX_TIME_MAX_UNITS) return false;
    uint32_t idx = tm->unit_count++;
    lex_time_unit_t *u = &tm->units[idx];
    lt_copy_trunc(u->surface, LEX_TIME_SURF_MAX, surface);
    lt_copy_trunc(u->bopo_keys, LEX_TIME_KEYS_MAX, bopo_keys ? bopo_keys : "");
    u->count = (count > 0u) ? count : 1u;
    u->short_count = 0u;
    u->ctx_mask = (ctx_mask != 0u) ? ctx_mask : 3u;
    u->first_tick = 1u;
    u->last_tick = (tm->tick > 0u) ? tm->tick : 1u;
    uint32_t dipoles = lt_popcnt32(u->ctx_mask);
    u->is_zh = ((bopo_keys && bopo_keys[0]) || (((uint8_t)surface[0]) >= 0x80u)) ? 1u : 0u;
    u->phase = (dipoles >= 2u && u->count >= 3u) ? (uint8_t)LEX_PHASE_SCAR
                                                 : (uint8_t)LEX_PHASE_CRYSTALLIZING;
    u->sem_role = (uint8_t)LEX_ROLE_UNKNOWN;
    u->sem_aspect = 0u;
    lt_reset_unit_metadata(u);
    u->delta_mdl_q16 = lt_eval_mdl_gain_q16(NULL, u->surface, u->bopo_keys,
                                            u->count, dipoles, (tm->tick > 0u) ? tm->tick : u->count);
    u->lm_bits_q16 = lt_compute_lm_bits(u->count, dipoles, u->phase, u->delta_mdl_q16, u->is_zh);
    lex_time_refresh_counts(tm);
    return true;
}

int lex_time_selftest(void) {
    static lex_time_t s_tm;
    lex_time_init(&s_tm);
    if (s_tm.unit_count != 0u || s_tm.scar_count != 0u) return 1;

    /* 1. Single-context repetition must NOT immediately crystallize into a Scar (monopole impulse) */
    for (uint32_t i = 0u; i < 4u; ++i) {
        lex_time_observe_unit(&s_tm, NULL, "transient", "", 1u, (uint8_t)LEX_ROLE_NOUN, 0u);
    }
    uint32_t idx_t = lex_time_find_surface(&s_tm, "transient");
    if (idx_t == UINT32_MAX || s_tm.units[idx_t].phase == (uint8_t)LEX_PHASE_SCAR) return 2;

    /* 2. Cross-context repetition + ΔMDL > 0 promotes to persistent SCAR */
    lex_time_observe_unit(&s_tm, NULL, "\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95", "u03nj04z83", 1u, (uint8_t)LEX_ROLE_NOUN, 0u);
    lex_time_observe_unit(&s_tm, NULL, "\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95", "u03nj04z83", 2u, (uint8_t)LEX_ROLE_NOUN, 0u);
    lex_time_observe_unit(&s_tm, NULL, "\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95", "u03nj04z83", 5u, (uint8_t)LEX_ROLE_NOUN, 0u);
    uint32_t idx_s = lex_time_find_surface(&s_tm, "\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95");
    if (idx_s == UINT32_MAX || s_tm.units[idx_s].phase != (uint8_t)LEX_PHASE_SCAR || s_tm.scar_count == 0u) {
        return 3;
    }

    /* 3. Adjacent-Possible collision synthesizes compound phrases dynamically */
    uint32_t idx_c = lex_time_observe_collision(&s_tm, NULL, "\xE4\xBD\xA0", "su3",
                                                "\xE5\xA5\xBD", "cl3", 7u, (uint8_t)LEX_ROLE_NOUN, 0u);
    if (idx_c == UINT32_MAX || !lt_streq(s_tm.units[idx_c].bopo_keys, "su3cl3")) return 4;

    /* 4. (a)+(b) Epoch 1 -> Epoch 2 unit-level JSD shift + Scar restoration/protection across shifts */
    lex_time_init(&s_tm);
    if (!lex_time_restore_scar(&s_tm, "epoch0_scar", "u03", 5u, UINT32_C(0x07))) return 5;
    uint32_t idx_restored = lex_time_find_surface(&s_tm, "epoch0_scar");
    if (idx_restored == UINT32_MAX || s_tm.units[idx_restored].phase != (uint8_t)LEX_PHASE_SCAR) {
        return 6;
    }

    static const char *const kEp1[] = { "kernel", "sheaf", "viterbi", "bilattice", "lattice" };
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t k = 0u; k < 5u; ++k) {
            lex_time_observe_unit(&s_tm, NULL, kEp1[k], "", r + 1u, (uint8_t)LEX_ROLE_NOUN, 0u);
        }
    }
    uint32_t idx_ep1_scar = lex_time_find_surface(&s_tm, "kernel");
    if (idx_ep1_scar == UINT32_MAX || s_tm.units[idx_ep1_scar].phase != (uint8_t)LEX_PHASE_SCAR) {
        return 7;
    }
    uint32_t ep1_scar_count = s_tm.units[idx_ep1_scar].count;

    static const char *const kEp2[] = { "coffee", "garden", "piano", "morning", "banana" };
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t k = 0u; k < 5u; ++k) {
            lex_time_observe_unit(&s_tm, NULL, kEp2[k], "", r + 10u, (uint8_t)LEX_ROLE_NOUN, 0u);
        }
    }
    if (s_tm.phase_shifts < 1u || s_tm.peak_jsd_q16 < INT32_C(19660)) {
        return 8;
    }
    if (s_tm.units[idx_restored].phase != (uint8_t)LEX_PHASE_SCAR ||
        s_tm.units[idx_restored].count != 5u ||
        s_tm.units[idx_ep1_scar].phase != (uint8_t)LEX_PHASE_SCAR ||
        s_tm.units[idx_ep1_scar].count != ep1_scar_count) {
        return 9;
    }

    /* 5. (c) Unsupervised distributional probes + 64-bit topic_fiber emergence (zero hardcoded aspect table) */
    uint32_t idx_w1 = lex_time_observe_unit(&s_tm, NULL, "zorkon", "", 1u, (uint8_t)LEX_ROLE_UNKNOWN, 0u);
    uint32_t idx_w2 = lex_time_observe_unit(&s_tm, NULL, "blixify", "", 2u, (uint8_t)LEX_ROLE_UNKNOWN, 0u);
    uint32_t idx_w3 = lex_time_observe_unit(&s_tm, NULL, "mellowa", "", 3u, (uint8_t)LEX_ROLE_UNKNOWN, 0u);
    if (idx_w1 == UINT32_MAX || idx_w2 == UINT32_MAX || idx_w3 == UINT32_MAX) return 10;

    uint64_t reg_a_shared = UINT64_C(0x0000000000000005);
    uint64_t reg_a_pair   = UINT64_C(0x0000000000000003);
    uint64_t reg_c_other  = UINT64_C(0x0000010000000000);

    lex_time_observe_probe(&s_tm, idx_w1, (uint8_t)LEX_PROBE_ENTITY, reg_a_shared);
    lex_time_observe_probe(&s_tm, idx_w1, (uint8_t)LEX_PROBE_ENTITY, UINT64_C(0x0000000000000008));
    lex_time_observe_probe(&s_tm, idx_w2, (uint8_t)LEX_PROBE_EVENT, reg_a_pair);
    lex_time_observe_probe(&s_tm, idx_w2, (uint8_t)LEX_PROBE_EVENT, UINT64_C(0x0000000000000010));
    lex_time_observe_probe(&s_tm, idx_w3, (uint8_t)LEX_PROBE_STATE, reg_c_other);

    uint8_t asp1 = lex_time_unit_induced_aspect(&s_tm, idx_w1);
    uint8_t asp2 = lex_time_unit_induced_aspect(&s_tm, idx_w2);
    uint8_t asp3 = lex_time_unit_induced_aspect(&s_tm, idx_w3);
    if (asp1 == asp2 || asp2 == asp3 || asp1 == asp3) {
        return 11;
    }

    uint64_t fib_a = lex_time_unit_topic_fiber(&s_tm, idx_w1);
    uint64_t fib_b = lex_time_unit_topic_fiber(&s_tm, idx_w2);
    uint64_t fib_c = lex_time_unit_topic_fiber(&s_tm, idx_w3);
    if (fib_a == UINT64_C(0) || fib_b == UINT64_C(0) || fib_c == UINT64_C(0)) return 12;
    if ((fib_a & fib_b) == UINT64_C(0) || (fib_a & fib_c) != UINT64_C(0)) return 13;

    return 0;
}
