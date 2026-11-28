/* SPDX-License-Identifier: MIT */
#ifndef LEX_VITERBI_H
#define LEX_VITERBI_H

#include "lex_bopomofo.h"
#include "lex_geom.h"
#include "lex_ppm.h"
#include "lex_sound.h"
#include "lex_time.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Noisy-Channel Viterbi Decoder (`lex_viterbi`) — Zero-Hardcode v2
 * ============================================================================
 * All lexical units emerge from `Time` (ΔMDL crystallization + Scars) and
 * minimal phonology (`lex_bopomofo`), competing via FLOW FIR 2D Gaussian slip,
 * Order-4 PPM-D context priors, and SOUND B4 ambiguity tagging.
 * ============================================================================ */

#define LEX_VIT_MAX_TOK   48u
#define LEX_VIT_MAX_CANDS 6u

typedef enum {
    LEX_MODE_EN_CODE = 0u,
    LEX_MODE_ZH_BOPO = 1u,
    LEX_MODE_RAW_OOV = 2u
} lex_decode_mode_t;

typedef struct {
    char     text[LEX_VIT_MAX_TOK];
    int32_t  lm_bits_q16;
    int32_t  channel_bits_q16;
    int32_t  total_bits_q16;
    uint32_t time_unit_id;
    uint64_t topic_fiber;
    uint8_t  mode;           /* lex_decode_mode_t */
    uint8_t  exact_match;
    uint8_t  b4_state;       /* SOUND B4 truth/conflict state */
    uint8_t  phase;          /* Time phase: IMPULSE / CRYSTALLIZING / SCAR */
    uint8_t  sem_role;       /* lex_sem_role_t */
    uint8_t  sem_aspect;     /* lex_aspect_t */
    uint8_t  induced_aspect; /* Unsupervised probe-induced aspect */
    uint8_t  has_probe;      /* 1 iff probe_counts sum > 0 in Time */
} lex_decode_cand_t;

/**
 * Decode a single whitespace-delimited raw token using Noisy-Channel Viterbi +
 * Order-4 PPM-D prior + Time evolutionary lexicon + Daqian phonology.
 */
uint32_t lex_viterbi_decode_token(const lex_layout_t *geom,
                                  const lex_ppm_t *ppm,
                                  const lex_time_t *tm,
                                  const uint8_t *ctx,
                                  uint32_t ctx_len,
                                  const uint8_t *raw,
                                  uint32_t raw_len,
                                  lex_decode_cand_t *out_cands,
                                  uint32_t max_cands);

/** Autocomplete top candidate matching exact lowercase prefix from evolved `Time` units. */
bool lex_viterbi_complete_prefix(const lex_ppm_t *ppm,
                                 const lex_time_t *tm,
                                 const uint8_t *ctx,
                                 uint32_t ctx_len,
                                 const uint8_t *pref,
                                 uint32_t pref_len,
                                 char *out_word,
                                 uint32_t out_cap);

int lex_viterbi_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_VITERBI_H */
