/* SPDX-License-Identifier: MIT */
#ifndef LEX_PPM_H
#define LEX_PPM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Online Adaptive Order-4 PPM-D Context-Tree Language Model (`lex_ppm`)
 * ============================================================================
 * Pure-GPR fixed-arena implementation: zero FPU, zero SIMD, zero sdiv/udiv,
 * zero malloc/free. Adapts online in O(order) per byte with full Exclusion.
 * Computes exact information-theoretic -log2 P(ch | ctx) in Q16.16 bits and
 * next-key probability distributions for dynamic heatmaps & adaptive hitboxes.
 * ============================================================================ */

#define LEX_PPM_ORDER      4u
#define LEX_PPM_MAX_NODES  16384u
#define LEX_PPM_NULL_IDX   UINT16_C(0xFFFF)
#define LEX_PPM_ALPHA_SIZE 96u /* Printable ASCII 32..126 + newline fallback */

typedef struct {
    uint16_t child;
    uint16_t sibling;
    uint16_t count;
    uint16_t distinct;
    uint8_t  sym;
    uint8_t  depth;
} lex_ppm_node_t;

typedef struct {
    lex_ppm_node_t nodes[LEX_PPM_MAX_NODES];
    uint16_t       node_count;
    uint16_t       root_sum;
    uint32_t       total_bytes;
} lex_ppm_t;

/** Initialize empty Order-4 PPM-D arena (root node = 0). */
void lex_ppm_init(lex_ppm_t *p);

/** Update PPM-D tree online with next byte given preceding context bytes. */
void lex_ppm_observe_byte(lex_ppm_t *p, const uint8_t *ctx, uint32_t ctx_len, uint8_t ch);

/** Feed an entire buffer sequentially (returns total online cross-entropy bits in Q16.16). */
uint64_t lex_ppm_train_bytes(lex_ppm_t *p, const uint8_t *buf, uint32_t len);

/** Compute -log2 P(ch | ctx) in Q16.16 bits using PPM-D with full Exclusion. */
int32_t lex_ppm_char_bits_q16(const lex_ppm_t *p, const uint8_t *ctx, uint32_t ctx_len, uint8_t ch);

/** Compute exact normalized next-byte distribution over ASCII 0..127 (prob sums to 65536). */
void lex_ppm_next_key_prior(const lex_ppm_t *p,
                            const uint8_t *ctx,
                            uint32_t ctx_len,
                            int32_t out_prob_q16[128],
                            int32_t out_bits_q16[128]);

/** Compute Pure-GPR Q16.16 approximation to log2(den / num) >= 0 (for num <= den). */
int32_t lex_ppm_neg_log2_ratio_q16(uint32_t num, uint32_t den);

/** Pure-GPR self-test (0 = PASS). */
int lex_ppm_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_PPM_H */
