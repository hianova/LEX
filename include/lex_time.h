/* SPDX-License-Identifier: MIT */
#ifndef LEX_TIME_H
#define LEX_TIME_H

#include "lex_ppm.h"
#include "lex_sound.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * LEX Diachronic Evolution Layer — Aligned with `Time` Causal Phase Dynamics
 * ============================================================================
 * Zero libc, zero malloc, zero FPU/SIMD, zero division-instruction dependency:
 *   - Blank-slate initialization (no hardcoded multi-char lexicon or aspect table!)
 *   - Strict causal ΔMDL unit crystallization (PPM byte cost vs unit code + overhead)
 *   - 32-bit context-dipole dispersion (`popcnt(ctx_mask)` >= 2 required for Scar)
 *   - Impulse -> Crystallizing -> Scar persistence & phase-transition eviction
 *   - Unit-level Jensen-Shannon Divergence (JSD) regime-shift detection (short vs long)
 *   - Unsupervised closed-class distributional probe induction & 64-bit topic_fiber
 *   - Adjacent-Possible collision (`A x B` morpheme fusion)
 * ============================================================================ */

#define LEX_TIME_MAX_UNITS   512u
#define LEX_TIME_SURF_MAX    32u
#define LEX_TIME_KEYS_MAX    24u
#define LEX_TIME_PROBE_SLOTS 4u

typedef enum {
    LEX_PHASE_IMPULSE       = 0u,
    LEX_PHASE_CRYSTALLIZING = 1u,
    LEX_PHASE_SCAR          = 2u
} lex_time_phase_t;

typedef enum {
    LEX_PROBE_ENTITY   = 0u, /* Entity / Nominal */
    LEX_PROBE_EVENT    = 1u, /* Event / Dynamic */
    LEX_PROBE_STATE    = 2u, /* State / Modifier */
    LEX_PROBE_FUNCTION = 3u  /* Function / Quantifier */
} lex_time_probe_slot_t;

typedef struct {
    char     surface[LEX_TIME_SURF_MAX];
    char     bopo_keys[LEX_TIME_KEYS_MAX];
    uint32_t count;
    uint32_t short_count;    /* Fast-decaying recency accumulator for unit-level JSD */
    uint32_t ctx_mask;       /* 32-bit independent context-group dipole bitmap */
    uint32_t first_tick;
    uint32_t last_tick;
    int32_t  delta_mdl_q16;  /* Per-occurrence net MDL gain in Q16.16 bits */
    int32_t  lm_bits_q16;    /* Adaptive causal LM cost in Q16.16 bits */
    uint32_t probe_counts[LEX_TIME_PROBE_SLOTS]; /* 0=Entity, 1=Event, 2=State, 3=Function */
    uint32_t fiber_obs;      /* Number of topic_fiber observations */
    uint64_t topic_fiber;    /* 64-bit discourse topic-fiber Bloom accumulator */
    uint8_t  phase;          /* lex_time_phase_t */
    uint8_t  is_zh;          /* 1 iff Chinese/Bopomofo unit */
    uint8_t  sem_role;       /* lex_sem_role_t */
    uint8_t  sem_aspect;     /* lex_aspect_t */
    uint8_t  induced_aspect; /* Unsupervised probe-induced aspect */
    uint8_t  pad[3];
} lex_time_unit_t;

typedef struct {
    lex_time_unit_t units[LEX_TIME_MAX_UNITS];
    uint32_t        unit_count;
    uint32_t        tick;
    uint32_t        scar_count;
    uint32_t        impulse_count;
    uint32_t        phase_shifts;
    uint32_t        short_total;
    uint32_t        long_total;
    uint32_t        last_shift_tick;
    int32_t         last_jsd_q16;
    int32_t         peak_jsd_q16;
} lex_time_t;

/** Initialize blank-slate Time evolution engine (0 preloaded units). */
void lex_time_init(lex_time_t *tm);

/**
 * Strict-causal observation at current tick: updates context dipoles, ΔMDL compression
 * gain, Impulse -> Scar promotion, and unit-level JSD short-vs-long regime divergence.
 * Returns index inside `tm->units` or `UINT32_MAX` on invalid input.
 */
uint32_t lex_time_observe_unit(lex_time_t *tm,
                               const lex_ppm_t *ppm,
                               const char *surface,
                               const char *bopo_keys,
                               uint32_t ctx_hash,
                               uint8_t sem_role,
                               uint8_t sem_aspect);

/**
 * Adjacent-Possible collision (`A x B`): proposes composite morpheme fusion into the
 * causal stream so multi-character Chinese words / compounds crystallize without hardcoding.
 */
uint32_t lex_time_observe_collision(lex_time_t *tm,
                                    const lex_ppm_t *ppm,
                                    const char *surf_a,
                                    const char *keys_a,
                                    const char *surf_b,
                                    const char *keys_b,
                                    uint32_t ctx_hash,
                                    uint8_t sem_role,
                                    uint8_t sem_aspect);

/**
 * Unsupervised closed-class distributional probe observation:
 * increments `probe_counts[probe_slot]` (0=Entity, 1=Event, 2=State, 3=Function),
 * updates `induced_aspect` when non-zero evidence accumulates, and blends `fiber_ctx`
 * into the unit's 64-bit `topic_fiber` Bloom accumulator.
 */
void lex_time_observe_probe(lex_time_t *tm,
                            uint32_t unit_id,
                            uint8_t probe_slot,
                            uint64_t fiber_ctx);

/** Query unsupervised probe-induced aspect for `unit_id` (0 if absent/unprobed). */
uint8_t lex_time_unit_induced_aspect(const lex_time_t *tm, uint32_t unit_id);

/** Query 64-bit discourse topic_fiber for `unit_id` (0ULL if absent/unobserved). */
uint64_t lex_time_unit_topic_fiber(const lex_time_t *tm, uint32_t unit_id);

/** Restore a persisted Scar directly from a verified FLOW FLWA snapshot. */
bool lex_time_restore_scar(lex_time_t *tm,
                           const char *surface,
                           const char *bopo_keys,
                           uint32_t count,
                           uint32_t ctx_mask);

/** Recompute summary scar, impulse, short_total, and long_total counts. */
void lex_time_refresh_counts(lex_time_t *tm);

/** Query unit index by exact surface string (UINT32_MAX if absent). */
uint32_t lex_time_find_surface(const lex_time_t *tm, const char *surface);

/** Self-test verifying blank init, ΔMDL Scars, unit JSD shock & probe/fiber emergence (0 = PASS). */
int lex_time_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* LEX_TIME_H */
