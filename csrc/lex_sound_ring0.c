/* SPDX-License-Identifier: MIT */
#include "lex_sound.h"
#include "lex_flow_sound_b4.h"
#include "flow_lat4_holonomy_ring0.h"

/* Pure-GPR Ring-0 Synchronic Semantics (`SOUND v3.0.0` aligned):
 * zero libc, zero FPU/SIMD, zero division, zero indirect calls, zero NSW UB. */

uint8_t lex_sound_b4_not(uint8_t a) {
    return flow_lat4_flip(a);
}

uint8_t lex_sound_b4_kjoin(uint8_t a, uint8_t b) {
    uint64_t in[5] = { 0u, 0u, 0u, (uint64_t)(a & 3u), (uint64_t)(b & 3u) };
    uint64_t out[1] = { 0u };
    lex_flow_sound_b4_eval(in, out);
    return (uint8_t)((out[0] >> 2u) & UINT64_C(3));
}

uint8_t lex_sound_sheaf_holonomy_z4(uint8_t g01, uint8_t g12, uint8_t g02) {
    uint64_t in[5] = {
        (uint64_t)(g01 & 3u),
        (uint64_t)(g12 & 3u),
        (uint64_t)(g02 & 3u),
        0u,
        0u
    };
    uint64_t out[1] = { 0u };
    lex_flow_sound_b4_eval(in, out);
    return (uint8_t)(out[0] & UINT64_C(3));
}

uint8_t lex_sound_aspect_firewall(uint8_t pred_aspect, uint8_t marker_role) {
    /* Vendler Homogeneity vs Quantization + Imperfective-to-Constitutive firewall:
     *   STATE (0)          + IMPERF(著) -> FALSE (stative cannot carry progressive)
     *   ACHIEVEMENT (3)    + IMPERF(著) -> FALSE (punctual achievement resists ongoing '著')
     *   ACTIVITY (1)       + IMPERF(著) -> TRUE
     *   ACCOMPLISHMENT (2) + TELIC(了/過) -> TRUE
     *   ACHIEVEMENT (3)    + TELIC(了/過) -> TRUE
     *   STATE (0)          + TELIC(過)  -> TRUE (experiential allowed, default valid) */
    if (marker_role == (uint8_t)LEX_ROLE_ASPECT_IMPERF) {
        if (pred_aspect == (uint8_t)LEX_ASPECT_STATE ||
            pred_aspect == (uint8_t)LEX_ASPECT_ACHIEVEMENT) {
            return (uint8_t)LEX_B4_FALSE;
        }
        return (uint8_t)LEX_B4_TRUE;
    }
    if (marker_role == (uint8_t)LEX_ROLE_ASPECT_TELIC) {
        return (uint8_t)LEX_B4_TRUE;
    }
    return (uint8_t)LEX_B4_BOT;
}

uint8_t lex_sound_presup_project(uint8_t inner_b4, uint8_t op_role) {
    uint8_t v = inner_b4 & 3u;
    if (op_role == (uint8_t)LEX_ROLE_NEG_HOLE) {
        return lex_sound_b4_not(v);
    }
    if (op_role == (uint8_t)LEX_ROLE_COND_FILTER) {
        /* Karttunen-Heim Filter: keeps consistency unless antecedent itself is conflicted. */
        return (v == (uint8_t)LEX_B4_TOP) ? (uint8_t)LEX_B4_TOP : (uint8_t)LEX_B4_TRUE;
    }
    if (op_role == (uint8_t)LEX_ROLE_FORCE_QUERY) {
        return v;
    }
    return v;
}

void lex_sound_eval_sentence(const uint8_t *roles,
                             const uint8_t *aspects,
                             const uint8_t *local_b4,
                             uint32_t len,
                             lex_sound_verdict_t *out) {
    if (!out) return;
    out->b4_state = (uint8_t)LEX_B4_BOT;
    out->force = (uint8_t)LEX_FORCE_ASSERTION;
    out->h1_obstructions = 0u;
    out->aspect_violations = 0u;
    out->pad = 0u;
    out->sem_penalty_q16 = 0;
    out->topic_conflicts = 0u;
    if (!roles || !aspects || !local_b4 || len == 0u) return;

    uint32_t acc_b4 = (uint32_t)(local_b4[0] & 3u);
    uint32_t h1_obs = 0u;
    uint32_t asp_viol = 0u;
    uint8_t prev_pred_aspect = (uint8_t)LEX_ASPECT_ACTIVITY;
    bool have_pred = false;
    bool saw_neg_hole = false;
    bool saw_irrealis = false;

    for (uint32_t i = 0u; i < len; ++i) {
        uint8_t r = roles[i];
        uint8_t a = aspects[i];
        uint8_t lb = (uint8_t)(local_b4[i] & 3u);

        if (r == (uint8_t)LEX_ROLE_VERB) {
            prev_pred_aspect = a;
            have_pred = true;
        } else if (r == (uint8_t)LEX_ROLE_COND_FILTER) {
            saw_irrealis = true;
            out->force = (uint8_t)LEX_FORCE_IRREALIS;
        } else if (r == (uint8_t)LEX_ROLE_FORCE_QUERY) {
            out->force = (uint8_t)LEX_FORCE_QUERY;
        } else if (r == (uint8_t)LEX_ROLE_NEG_HOLE) {
            saw_neg_hole = true;
        }

        /* Vendler Aspect Firewall check when aspect marker follows a predicate */
        uint8_t g12 = 0u;
        if ((r == (uint8_t)LEX_ROLE_ASPECT_IMPERF || r == (uint8_t)LEX_ROLE_ASPECT_TELIC) && have_pred) {
            uint8_t fw = lex_sound_aspect_firewall(prev_pred_aspect, r);
            if (fw == (uint8_t)LEX_B4_FALSE) {
                asp_viol++;
                lb = (uint8_t)LEX_B4_FALSE;
                g12 = 1u; /* Induce local cochain holonomy mismatch */
            }
        } else if (r == (uint8_t)LEX_ROLE_ASPECT_IMPERF && !have_pred) {
            /* Standalone aspect marker with no predicate introduces dangling holonomy 2 */
            g12 = 2u;
        }

        /* Double negation / negative-telic interaction induces Sheaf cocycle check via FLOW FIR */
        uint8_t g01 = (saw_neg_hole && r == (uint8_t)LEX_ROLE_ASPECT_TELIC) ? 1u : 0u;
        uint8_t g02 = saw_irrealis ? (g01 ^ g12) : 0u;
        if (r == (uint8_t)LEX_ROLE_NEG_HOLE && i + 1u < len &&
            roles[i + 1u] == (uint8_t)LEX_ROLE_ASPECT_TELIC) {
            /* "不 + 了" is ambiguous unless verb bridges it: valid telic negation resets g01=0,
             * whereas "沒 + 著" has non-zero transition edge. */
            g01 = 0u;
        }

        uint64_t fir_in[5] = {
            (uint64_t)(g01 & 3u),
            (uint64_t)(g12 & 3u),
            (uint64_t)(g02 & 3u),
            (uint64_t)(acc_b4 & 3u),
            (uint64_t)(lb & 3u)
        };
        uint64_t fir_out[1] = { 0u };
        lex_flow_sound_b4_eval(fir_in, fir_out);

        uint8_t hol = (uint8_t)(fir_out[0] & UINT64_C(3));
        acc_b4 = (uint32_t)((fir_out[0] >> 2u) & UINT64_C(3));
        if (hol != 0u) h1_obs++;
    }

    /* Negation Hole outside direct aspect conflict flips crisp F<->T only when explicitly asserted,
     * preserving BILATTICE BOT/TOP; here sentence-level consistency treats unobstructed negated clauses
     * as semantically well-formed (TRUE) while preserving TOP ambiguity or FALSE aspect violations. */
    if (saw_neg_hole && asp_viol == 0u && h1_obs == 0u && acc_b4 == (uint32_t)LEX_B4_TRUE) {
        acc_b4 = (uint32_t)LEX_B4_TRUE;
    }

    uint32_t pen = (h1_obs * UINT32_C(196608)) + (asp_viol * UINT32_C(262144));
    if (acc_b4 == (uint32_t)LEX_B4_FALSE) pen += UINT32_C(196608);
    else if (acc_b4 == (uint32_t)LEX_B4_TOP) pen += UINT32_C(49152);
    if (pen > UINT32_C(0x3FFFFFFF)) pen = UINT32_C(0x3FFFFFFF);

    out->b4_state = (uint8_t)(acc_b4 & 3u);
    out->h1_obstructions = (h1_obs <= 65535u) ? (uint16_t)h1_obs : UINT16_C(65535);
    out->aspect_violations = (asp_viol <= 65535u) ? (uint16_t)asp_viol : UINT16_C(65535);
    out->sem_penalty_q16 = (int32_t)pen;
    out->topic_conflicts = 0u;
}

static bool lex_sound_is_functional_role(uint8_t role) {
    return role >= (uint8_t)LEX_ROLE_ASPECT_TELIC &&
           role <= (uint8_t)LEX_ROLE_FORCE_QUERY;
}

void lex_sound_eval_sheaf_cover(const uint8_t *roles,
                                const uint8_t *aspects,
                                const uint8_t *local_b4,
                                const uint64_t *topic_fibers,
                                uint32_t len,
                                lex_sound_verdict_t *out) {
    if (!out) return;
    lex_sound_eval_sentence(roles, aspects, local_b4, len, out);
    if (!roles || !aspects || !local_b4 || !topic_fibers || len < 2u) return;

    uint32_t h1_obs = (uint32_t)out->h1_obstructions;
    uint32_t topic_conf = 0u;
    uint32_t pen = (out->sem_penalty_q16 > 0) ? (uint32_t)out->sem_penalty_q16 : 0u;

    for (uint32_t i = 0u; i < len; ++i) {
        if (topic_fibers[i] == UINT64_C(0) || lex_sound_is_functional_role(roles[i])) {
            continue;
        }
        for (uint32_t j = i + 1u; j < len; ++j) {
            if (topic_fibers[j] == UINT64_C(0) || lex_sound_is_functional_role(roles[j])) {
                continue;
            }
            if ((topic_fibers[i] & topic_fibers[j]) == UINT64_C(0)) {
                uint64_t fir_in[5] = {
                    UINT64_C(1),
                    UINT64_C(0),
                    UINT64_C(0),
                    (uint64_t)(out->b4_state & 3u),
                    (uint64_t)(out->b4_state & 3u)
                };
                uint64_t fir_out[1] = { 0u };
                lex_flow_sound_b4_eval(fir_in, fir_out);
                if ((fir_out[0] & UINT64_C(3)) != UINT64_C(0)) {
                    if (h1_obs < UINT32_C(65535)) {
                        h1_obs++;
                    }
                    if (topic_conf < UINT32_C(0xFFFFFFFF)) {
                        topic_conf++;
                    }
                    if (pen <= UINT32_C(0x3FFFFFFF) - UINT32_C(196608)) {
                        pen += UINT32_C(196608);
                    } else {
                        pen = UINT32_C(0x3FFFFFFF);
                    }
                }
            }
        }
    }

    out->h1_obstructions = (h1_obs <= UINT32_C(65535)) ? (uint16_t)h1_obs : UINT16_C(65535);
    out->topic_conflicts = topic_conf;
    out->sem_penalty_q16 = (int32_t)pen;
}

int lex_sound_selftest(void) {
    /* 1. Verify B4 Klein-V4 involution & De Morgan FIR k-join */
    if (lex_sound_b4_not((uint8_t)LEX_B4_TRUE) != (uint8_t)LEX_B4_FALSE) return 1;
    if (lex_sound_b4_not((uint8_t)LEX_B4_TOP) != (uint8_t)LEX_B4_TOP) return 2;
    if (lex_sound_b4_kjoin((uint8_t)LEX_B4_TRUE, (uint8_t)LEX_B4_FALSE) != (uint8_t)LEX_B4_TOP) return 3;
    if (lex_sound_b4_kjoin((uint8_t)LEX_B4_BOT, (uint8_t)LEX_B4_TRUE) != (uint8_t)LEX_B4_TRUE) return 4;

    /* 2. Verify Z4 Cech Sheaf H^1 holonomy via FLOW FIR kernel and FLOW SDK parity */
    if (lex_sound_sheaf_holonomy_z4(1u, 1u, 2u) != 0u) return 5; /* Exact coboundary H^1=0 */
    if (lex_sound_sheaf_holonomy_z4(1u, 1u, 0u) == 0u) return 6; /* Non-zero closed-loop obstruction */
    for (uint8_t a = 0u; a < 4u; ++a) {
        if (lex_sound_b4_not(a) != flow_lat4_flip(a)) return 12;
        for (uint8_t b = 0u; b < 4u; ++b) {
            if (lex_sound_b4_kjoin(a, b) != flow_lat4_join_k(a, b)) return 13;
            for (uint8_t c = 0u; c < 4u; ++c) {
                if (lex_sound_sheaf_holonomy_z4(a, b, c) != flow_z4_path_defect3(a, b, c)) {
                    return 14;
                }
            }
        }
    }

    /* 3. Verify Vendler Aspect firewall: ACHIEVEMENT + IMPERF must be FALSE, + TELIC TRUE */
    uint8_t roles_bad[2]  = { (uint8_t)LEX_ROLE_VERB, (uint8_t)LEX_ROLE_ASPECT_IMPERF };
    uint8_t asp_ach[2]    = { (uint8_t)LEX_ASPECT_ACHIEVEMENT, 0u };
    uint8_t b4_ok[2]      = { (uint8_t)LEX_B4_TRUE, (uint8_t)LEX_B4_TRUE };
    lex_sound_verdict_t v_bad;
    lex_sound_eval_sentence(roles_bad, asp_ach, b4_ok, 2u, &v_bad);
    if (v_bad.aspect_violations == 0u || v_bad.h1_obstructions == 0u || v_bad.sem_penalty_q16 <= 0) {
        return 7;
    }

    uint8_t roles_good[2] = { (uint8_t)LEX_ROLE_VERB, (uint8_t)LEX_ROLE_ASPECT_TELIC };
    lex_sound_verdict_t v_good;
    lex_sound_eval_sentence(roles_good, asp_ach, b4_ok, 2u, &v_good);
    if (v_good.aspect_violations != 0u || v_good.h1_obstructions != 0u || v_good.b4_state != (uint8_t)LEX_B4_TRUE) {
        return 8;
    }

    /* 4. Verify Topic-Fiber Cech Sheaf H^1 cover */
    uint8_t roles_cov[3]   = { (uint8_t)LEX_ROLE_NOUN, (uint8_t)LEX_ROLE_NEG_HOLE, (uint8_t)LEX_ROLE_VERB };
    uint8_t asp_cov[3]     = { (uint8_t)LEX_ASPECT_STATE, (uint8_t)LEX_ASPECT_STATE, (uint8_t)LEX_ASPECT_ACTIVITY };
    uint8_t b4_cov[3]      = { (uint8_t)LEX_B4_TRUE, (uint8_t)LEX_B4_TRUE, (uint8_t)LEX_B4_TRUE };
    uint64_t fib_ok[3]     = { UINT64_C(0x05), UINT64_C(0x02), UINT64_C(0x03) }; /* Shared bit 0; functional middle ignored */
    uint64_t fib_bad[3]    = { UINT64_C(0x01), UINT64_C(0x02), UINT64_C(0x04) }; /* Content pair (0,2) disjoint */
    uint64_t fib_zero[3]   = { UINT64_C(0x01), UINT64_C(0x02), UINT64_C(0x00) }; /* Zero fiber ignored */
    lex_sound_verdict_t v_cov;

    lex_sound_eval_sheaf_cover(roles_cov, asp_cov, b4_cov, fib_ok, 3u, &v_cov);
    if (v_cov.h1_obstructions != 0u || v_cov.topic_conflicts != 0u || v_cov.sem_penalty_q16 != 0) {
        return 9;
    }

    lex_sound_eval_sheaf_cover(roles_cov, asp_cov, b4_cov, fib_bad, 3u, &v_cov);
    if (v_cov.h1_obstructions < 1u || v_cov.topic_conflicts < 1u || v_cov.sem_penalty_q16 < INT32_C(196608)) {
        return 10;
    }

    lex_sound_eval_sheaf_cover(roles_cov, asp_cov, b4_cov, fib_zero, 3u, &v_cov);
    if (v_cov.h1_obstructions != 0u || v_cov.topic_conflicts != 0u || v_cov.sem_penalty_q16 != 0) {
        return 11;
    }
    return 0;
}
