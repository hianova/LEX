/* SPDX-License-Identifier: MIT */
#ifndef LEX_SOUND_H
#define LEX_SOUND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Synchronic Semantic Layer — Aligned with `SOUND v3.0.0` (Ring-0 Pure-GPR)
 * ============================================================================
 * Zero libc, zero malloc, zero FPU/SIMD, zero division, zero NSW UB.
 *   - 4-Valued Belnap Bilattice B4 (BOT, F, T, TOP) with Klein-V4 involution
 *   - Discrete Cech Sheaf Cohomology H^1(G, Z4) sentence gluing verification
 *   - Vendler Aktionsart (State, Activity, Accomplishment, Achievement) firewall
 *   - 4-Valued Presupposition Projection (Hole / Plug / Filter) & Force
 * ============================================================================ */

typedef enum {
    LEX_B4_BOT   = 0u, /* Unknown / New OOV pattern */
    LEX_B4_FALSE = 1u, /* Semantic / Aspect / Sheaf violation */
    LEX_B4_TRUE  = 2u, /* Globally consistent section (H^1 = 0) */
    LEX_B4_TOP   = 3u  /* Genuine homophone / bilattice conflict */
} lex_b4_t;

typedef enum {
    LEX_ASPECT_STATE          = 0u,
    LEX_ASPECT_ACTIVITY       = 1u,
    LEX_ASPECT_ACCOMPLISHMENT = 2u,
    LEX_ASPECT_ACHIEVEMENT    = 3u
} lex_aspect_t;

typedef enum {
    LEX_FORCE_ASSERTION   = 0u,
    LEX_FORCE_QUERY       = 1u,
    LEX_FORCE_DIRECTIVE   = 2u,
    LEX_FORCE_DECLARATIVE = 3u,
    LEX_FORCE_IRREALIS    = 4u
} lex_force_t;

typedef enum {
    LEX_ROLE_UNKNOWN       = 0u,
    LEX_ROLE_NOUN          = 1u,
    LEX_ROLE_VERB          = 2u,
    LEX_ROLE_ASPECT_TELIC  = 3u, /* 了 / 過 */
    LEX_ROLE_ASPECT_IMPERF = 4u, /* 著 */
    LEX_ROLE_NEG_HOLE      = 5u, /* 不 / 沒 */
    LEX_ROLE_COND_FILTER   = 6u, /* 如果 / 若 */
    LEX_ROLE_FORCE_QUERY   = 7u  /* 嗎 / ? */
} lex_sem_role_t;

typedef struct {
    uint8_t  b4_state;           /* Overall Belnap B4 truth state (0..3) */
    uint8_t  force;              /* Detected illocutionary force */
    uint16_t h1_obstructions;    /* Count of non-zero Z4 sheaf holonomies */
    uint16_t aspect_violations;  /* Vendler +/-Telic firewall violations */
    uint16_t pad;
    int32_t  sem_penalty_q16;    /* Semantic penalty in Q16.16 bits */
    uint32_t topic_conflicts;    /* Pairwise disjoint topic-fiber Cech obstructions */
} lex_sound_verdict_t;

/** Klein-V4 truth negation on B4: BOT->BOT, F->T, T->F, TOP->TOP. */
uint8_t lex_sound_b4_not(uint8_t a);

/** Bilattice knowledge-order join via FLOW FIR kernel: kjoin(a, b) = (a | b) & 3. */
uint8_t lex_sound_b4_kjoin(uint8_t a, uint8_t b);

/** Discrete Z4 Cech Sheaf 1-cochain holonomy via FLOW FIR kernel (0 iff H^1 = 0). */
uint8_t lex_sound_sheaf_holonomy_z4(uint8_t g01, uint8_t g12, uint8_t g02);

/** Vendler Aktionsart compatibility check (+/-Dynamic x +/-Telic vs Telic/Imperf marker). */
uint8_t lex_sound_aspect_firewall(uint8_t pred_aspect, uint8_t marker_role);

/** Presupposition projection operator (Hole / Plug / Filter) over B4. */
uint8_t lex_sound_presup_project(uint8_t inner_b4, uint8_t op_role);

/** Evaluate full token sequence under SOUND B4 + Sheaf H^1 + Vendler Aspect algebra. */
void lex_sound_eval_sentence(const uint8_t *roles,
                             const uint8_t *aspects,
                             const uint8_t *local_b4,
                             uint32_t len,
                             lex_sound_verdict_t *out);

/** Evaluate multi-token Topic-Fiber Cech Sheaf H^1(G, Z4) cover over B4 + Vendler Aspect. */
void lex_sound_eval_sheaf_cover(const uint8_t *roles,
                                const uint8_t *aspects,
                                const uint8_t *local_b4,
                                const uint64_t *topic_fibers,
                                uint32_t len,
                                lex_sound_verdict_t *out);

/** Ring-0 self-test (0 = PASS). */
int lex_sound_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_SOUND_H */
