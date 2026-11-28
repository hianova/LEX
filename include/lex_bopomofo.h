/* SPDX-License-Identifier: MIT */
#ifndef LEX_BOPOMOFO_H
#define LEX_BOPOMOFO_H

#include "lex_time.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Taiwan Daqian Bopomofo Phonological Substrate (`lex_bopomofo`)
 * ============================================================================
 * ZERO hardcoded multi-character word tables.
 * Contains ONLY minimal single-syllable Daqian -> single-char phonology plus
 * Vendler Aktionsart / grammatical role tags. Multi-character words emerge
 * strictly from `Time` ΔMDL crystallization & Adjacent-Possible collisions, or
 * decode compositionally via single-syllable segmentation.
 * ============================================================================ */

#define LEX_BOPO_MAX_UTF8  48u
#define LEX_BOPO_MAX_SYLS  12u

typedef struct {
    char     utf8[LEX_BOPO_MAX_UTF8];
    int32_t  lm_bits_q16;
    int32_t  channel_bits_q16;
    int32_t  total_bits_q16;
    uint32_t time_unit_id;
    uint64_t topic_fiber;
    uint16_t matched_key_len;
    uint8_t  exact;
    uint8_t  sem_role;
    uint8_t  sem_aspect;
    uint8_t  phase;
    uint8_t  induced_aspect;
    uint8_t  has_probe;
} lex_bopo_cand_t;

typedef struct {
    uint16_t start;
    uint16_t len;
} lex_bopo_syl_span_t;

/** Map ASCII key to Daqian Bopomofo role: 0=invalid, 1=initial, 2=medial, 3=final, 4=tone. */
uint8_t lex_bopo_key_role(uint8_t ch);

/** Return true if `raw[0..len-1]` parses cleanly as >=1 Daqian Bopomofo syllables. */
bool lex_bopo_is_valid_stream(const uint8_t *raw, uint32_t len);

/** Segment raw Daqian stream into phonological syllable spans (0..max_spans). */
uint32_t lex_bopo_segment(const uint8_t *raw,
                          uint32_t len,
                          lex_bopo_syl_span_t *out_spans,
                          uint32_t max_spans);

/**
 * Decode raw Daqian stream competing crystallized `Time` ZH units against
 * compositional single-syllable decoding (exact + bounded 1-edit recovery).
 */
uint32_t lex_bopo_decode_with_time(const lex_time_t *tm,
                                   const uint8_t *raw,
                                   uint32_t len,
                                   lex_bopo_cand_t *out_cands,
                                   uint32_t max_cands);

/** Compositional-only helper (`tm == NULL`). */
uint32_t lex_bopo_decode(const uint8_t *raw,
                         uint32_t len,
                         lex_bopo_cand_t *out_cands,
                         uint32_t max_cands);

/** Single-syllable base table size (phonology only, zero multi-char words). */
uint32_t lex_bopo_vocab_count(void);

/** Freestanding self-test (0 = PASS). */
int lex_bopo_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_BOPOMOFO_H */
