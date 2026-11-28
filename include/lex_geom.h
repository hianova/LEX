/* SPDX-License-Identifier: MIT */
#ifndef LEX_GEOM_H
#define LEX_GEOM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Geometry & Pure-GPR Keyboard Physics Channel (`lex_geom`)
 * ============================================================================
 * Zero FPU, zero SIMD, zero sdiv/udiv, zero libc, zero heap allocation.
 *   - 30-slot staggered 3x10 keyboard matrix (Q16.16 mm coordinates, finger 0..7)
 *   - Exact 2D Gaussian finger-slip channel cost in Q16.16 bits (-log2 P(o|c))
 *   - Bayes-optimal Adaptive Hitbox (MAP tap selection combining distance + LM)
 *   - SplitMix64 Simulated Annealing layout optimizer (SFB / SFS / Alt / InRoll)
 * ============================================================================ */

#define LEX_GEOM_KEYS      30u
#define LEX_GEOM_Q16_ONE   INT32_C(65536)
#define LEX_GEOM_MAX_BITS  (INT32_C(10) * LEX_GEOM_Q16_ONE)

typedef struct {
    int32_t x_q16[LEX_GEOM_KEYS];
    int32_t y_q16[LEX_GEOM_KEYS];
    uint8_t key_ch[LEX_GEOM_KEYS]; /* lowercase ASCII char assigned to physical slot 0..29 */
    uint8_t finger[LEX_GEOM_KEYS]; /* 0..7 (L pinky..index = 0..3, R index..pinky = 4..7) */
    uint8_t hand[LEX_GEOM_KEYS];   /* 0 = left, 1 = right */
    uint8_t row[LEX_GEOM_KEYS];    /* 0 = top, 1 = home, 2 = bottom */
    int8_t  ch_to_slot[128];       /* ASCII -> physical slot index (-1 if unmapped) */
    char    name[24];
} lex_layout_t;

typedef struct {
    uint32_t sfb_bps;    /* Same-Finger Bigram rate (basis points 0..10000) */
    uint32_t sfs_bps;    /* Same-Finger Skipgram proxy rate / stretched jump bps */
    uint32_t alt_bps;    /* Hand alternation rate (bps) */
    uint32_t inroll_bps; /* Same-hand inward roll rate (bps) */
    uint32_t effort_q16; /* Total biomechanical effort score (lower = better) */
    uint64_t total_bigrams;
} lex_layout_metrics_t;

/** Initialize physical staggered 3x10 QWERTY geometry and mapping. */
void lex_geom_init_qwerty(lex_layout_t *l);

/** Initialize physical staggered 3x10 Colemak-DH geometry and mapping. */
void lex_geom_init_colemak_dh(lex_layout_t *l);

/** Compute 2D Gaussian slip channel cost -log2 P(obs | intended) in Q16.16 bits. */
int32_t lex_geom_slip_bits_q16(const lex_layout_t *l, uint8_t obs_ch, uint8_t intended_ch);

/**
 * Bayes-optimal Adaptive Hitbox key selection:
 * Given physical tap coordinate (tap_x_q16, tap_y_q16) in mm and LM prior bits (-log2 P(ch))
 * per ASCII character, select key minimizing (distance_bits(tap, key) + prior_bits[ch]).
 */
uint8_t lex_geom_adaptive_tap(const lex_layout_t *l,
                              int32_t tap_x_q16,
                              int32_t tap_y_q16,
                              const int32_t prior_bits_q16[128],
                              int32_t *out_best_score_q16);

/** Evaluate layout ergonomics against a 26x26 lowercase bigram frequency table (`a`..`z`). */
void lex_geom_eval_layout(const lex_layout_t *l,
                          const uint32_t bigram_counts[26][26],
                          lex_layout_metrics_t *out_metrics);

/**
 * Optimize key assignment over `iters` deterministic SplitMix64 Simulated Annealing steps,
 * starting from `init_layout`, preserving physical key geometry while minimizing effort & SFB.
 */
void lex_geom_optimize_layout(const lex_layout_t *init_layout,
                              const uint32_t bigram_counts[26][26],
                              uint32_t iters,
                              uint64_t seed,
                              lex_layout_t *out_best,
                              lex_layout_metrics_t *out_metrics);

/** Pure-GPR self-test (0 = PASS). */
int lex_geom_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_GEOM_H */
