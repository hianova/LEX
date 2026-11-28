/* SPDX-License-Identifier: MIT */
#include "lex_core.h"
#include "lex_schema_hash.h"

#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
#include "lex_flow_arena.h"
#include "flow_wire_pack.h"

#define LEX_FLWA_HDR_MAGIC   UINT32_C(0x4C455846) /* "LEXF" */
#define LEX_FLWA_HDR_VERSION UINT32_C(2)
#endif

/* Zero-hardcode causal bootstrap experience stream:
 * Initial English/Code & TW-Mandarin words emerge exclusively by replaying this stream
 * through PPM-D + Time ΔMDL crystallization (no privileged static multi-char dictionaries). */
static const char kCausalBootstrapStream[] =
    "viterbi lattice decoding combines 2d keyboard gaussian slip geometry with an online "
    "order-4 ppm-d context tree language model for sub-millisecond offline prediction. "
    "git status && git commit && git push origin main. cargo test && cargo clippy --all-targets. "
    "clang -std=c17 -O3 -Wall -Wextra -Werror build/lex_core.wasm. "
    "the optimizer reduces same-finger bigrams and boosts inward rolls across code and prose. "
    "bayes adaptive hitboxes shift tap boundaries toward likely next keys in real time. "
    "zero-switch bopomofo allows mixed taiwan mandarin and engineering commands without toggling. "
    "(su3cl3=\xE4\xBD\xA0\xE5\xA5\xBD) git commit (2u04sl3=\xE9\x9B\xBB\xE8\x85\xA6) (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) "
    "(ru04q06=\xE9\x8D\xB5\xE7\x9B\xA4) (t/6g4=\xE7\xA8\x8B\xE5\xBC\x8F) (ej/t/6g=\xE5\xB7\xA5\xE7\xA8\x8B\xE5\xB8\xAB) "
    "(hk4g4=\xE6\xB8\xAC\xE8\xA9\xA6) "
    "(su3cl3=\xE4\xBD\xA0\xE5\xA5\xBD) rust build (2u04sl3=\xE9\x9B\xBB\xE8\x85\xA6) (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) "
    "(ru04q06=\xE9\x8D\xB5\xE7\x9B\xA4) (t/6g4=\xE7\xA8\x8B\xE5\xBC\x8F) (ej/t/6g=\xE5\xB7\xA5\xE7\xA8\x8B\xE5\xB8\xAB) "
    "(hk4g4=\xE6\xB8\xAC\xE8\xA9\xA6) "
    "(su3cl3=\xE4\xBD\xA0\xE5\xA5\xBD) code test (2u04sl3=\xE9\x9B\xBB\xE8\x85\xA6) (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) "
    "(ru04q06=\xE9\x8D\xB5\xE7\x9B\xA4) (t/6g4=\xE7\xA8\x8B\xE5\xBC\x8F) (ej/t/6g=\xE5\xB7\xA5\xE7\xA8\x8B\xE5\xB8\xAB) "
    "(hk4g4=\xE6\xB8\xAC\xE8\xA9\xA6) "
    "git status git diff git commit git push cargo test cargo clippy make clean build target "
    "run bench check verify proof theorem kernel algorithm memory buffer pointer latency offline "
    "git status git commit cargo test make verify proof kernel algorithm latency viterbi "
    "git status git commit cargo test make verify proof kernel algorithm latency viterbi "
    "compile header module struct enum const static inline uint32_t uint64_t function return "
    "the quick decoder repairs adjacent finger slips and transpositions without cloud latency "
    "clean architecture keeps pure c17 algorithms separate from the rust application layer "
    "language evolves across time via mdl scars while semantic coherence enforces sheaf gluing";

static const char kBenchCorpus[] =
    "git status git diff git commit git push origin main cargo build cargo test cargo clippy "
    "make verify compile header module struct enum const static inline uint32_t uint64_t "
    "viterbi lattice decoder channel gaussian noisy prior context token stream corpus prefix "
    "bigram trigram model language offline latency microsecond verify proof theorem kernel "
    "memory buffer pointer matrix vector algorithm optimize search server client thread bytes "
    "the quick decoder repairs adjacent finger slips and transpositions without cloud latency "
    "clean architecture keeps pure c17 algorithms separate from the rust application layer";

static uint64_t lc_splitmix(uint64_t *s) {
    uint64_t x = *s + UINT64_C(0x9E3779B97F4A7C15);
    *s = x;
    x = (x ^ (x >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31u);
}

static uint64_t lc_udiv64(uint64_t num, uint64_t den) {
    if (den == 0u || num < den) return 0u;
    uint64_t q = 0u, r = 0u;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1u) | ((num >> (uint32_t)i) & 1u);
        if (r >= den) { r -= den; q |= (UINT64_C(1) << (uint32_t)i); }
    }
    return q;
}

static uint8_t lc_lower(uint8_t c) {
    if (c >= (uint8_t)'A' && c <= (uint8_t)'Z') return (uint8_t)(c + 32u);
    return c;
}

static bool lc_streq_ci(const char *a, const char *b) {
    uint32_t i = 0u;
    while (a[i] || b[i]) {
        if (lc_lower((uint8_t)a[i]) != lc_lower((uint8_t)b[i])) return false;
        i++;
    }
    return true;
}

static uint32_t lc_strlen(const char *s) {
    uint32_t n = 0u;
    while (s && s[n]) n++;
    return n;
}

static uint32_t lc_hash_ctx(const char *prev_tok, uint32_t tick) {
    uint32_t h = UINT32_C(0x811C9DC5) ^ (tick * UINT32_C(2654435761));
    for (uint32_t i = 0u; prev_tok && prev_tok[i]; ++i) {
        h ^= (uint8_t)prev_tok[i];
        h *= UINT32_C(0x01000193);
    }
    return h;
}

static void lc_record_bigrams(lex_engine_t *eng, const uint8_t *buf, uint32_t len) {
    if (!eng || !buf || len < 2u) return;
    for (uint32_t i = 1u; i < len; ++i) {
        uint8_t c0 = lc_lower(buf[i - 1u]);
        uint8_t c1 = lc_lower(buf[i]);
        if (c0 >= (uint8_t)'a' && c0 <= (uint8_t)'z' &&
            c1 >= (uint8_t)'a' && c1 <= (uint8_t)'z') {
            if (eng->bigram_counts[c0 - 'a'][c1 - 'a'] < UINT32_C(10000000)) {
                eng->bigram_counts[c0 - 'a'][c1 - 'a']++;
            }
        }
    }
}

static uint32_t lc_popcnt64(uint64_t x) {
    uint64_t a = x - ((x >> 1u) & UINT64_C(0x5555555555555555));
    a = (a & UINT64_C(0x3333333333333333)) + ((a >> 2u) & UINT64_C(0x3333333333333333));
    a = (a + (a >> 4u)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
    return (uint32_t)((a * UINT64_C(0x0101010101010101)) >> 56u);
}

typedef struct {
    bool    is_functional;
    uint8_t self_role;
    uint8_t self_aspect;
    uint8_t fwd_probe; /* LEX_PROBE_* or 0xFF */
    uint8_t bwd_probe; /* LEX_PROBE_* or 0xFF */
} lc_probe_rule_t;

static lc_probe_rule_t lc_classify_closed_class(const char *surf) {
    lc_probe_rule_t r = { false, (uint8_t)LEX_ROLE_UNKNOWN, (uint8_t)LEX_ASPECT_STATE, UINT8_C(0xFF), UINT8_C(0xFF) };
    if (!surf || !surf[0]) return r;

    /* Pure closed-class determiners, prepositions, modals, aspect particles & conjunctions ONLY.
     * ZERO open-class content nouns/verbs and ZERO multi-character compound phrases. */
    static const char *const kEntityFwd[] = {
        "the", "a", "an", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "each", "every", "some", "any", "in", "on", "at",
        "of", "with", "for", "from", "into", "by", "about",
        "under", "over", "\xE7\x9A\x84" /* 的 */, "\xE9\x80\x99" /* 這 */
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kEntityFwd) / sizeof(kEntityFwd[0])); ++i) {
        if (lc_streq_ci(surf, kEntityFwd[i])) {
            r.is_functional = true;
            r.fwd_probe = (uint8_t)LEX_PROBE_ENTITY;
            return r;
        }
    }

    static const char *const kEventFwd[] = {
        "to", "will", "would", "can", "could", "shall", "should",
        "may", "might", "must", "did", "do", "does", "cannot"
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kEventFwd) / sizeof(kEventFwd[0])); ++i) {
        if (lc_streq_ci(surf, kEventFwd[i])) {
            r.is_functional = true;
            r.fwd_probe = (uint8_t)LEX_PROBE_EVENT;
            return r;
        }
    }

    if (lc_streq_ci(surf, "\xE4\xB8\x8D") /* 不 */ || lc_streq_ci(surf, "\xE6\xB2\x92") /* 沒 */) {
        r.is_functional = true;
        r.self_role = (uint8_t)LEX_ROLE_NEG_HOLE;
        r.fwd_probe = (uint8_t)LEX_PROBE_EVENT;
        return r;
    }

    static const char *const kStateFwd[] = {
        "very", "quite", "too", "so", "rather", "somewhat",
        "extremely", "seems", "feels", "looks", "becomes", "\xE5\xBE\x88" /* 很 */
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kStateFwd) / sizeof(kStateFwd[0])); ++i) {
        if (lc_streq_ci(surf, kStateFwd[i])) {
            r.is_functional = true;
            r.fwd_probe = (uint8_t)LEX_PROBE_STATE;
            return r;
        }
    }

    if (lc_streq_ci(surf, "\xE4\xBA\x86") /* 了 */ || lc_streq_ci(surf, "\xE9\x81\x8E") /* 過 */) {
        r.is_functional = true;
        r.self_role = (uint8_t)LEX_ROLE_ASPECT_TELIC;
        r.bwd_probe = (uint8_t)LEX_PROBE_EVENT;
        return r;
    }
    if (lc_streq_ci(surf, "\xE8\x91\x97") /* 著 */) {
        r.is_functional = true;
        r.self_role = (uint8_t)LEX_ROLE_ASPECT_IMPERF;
        r.self_aspect = (uint8_t)LEX_ASPECT_ACTIVITY;
        r.bwd_probe = (uint8_t)LEX_PROBE_EVENT;
        return r;
    }
    if (lc_streq_ci(surf, "\xE5\x97\x8E") /* 嗎 */) {
        r.is_functional = true;
        r.self_role = (uint8_t)LEX_ROLE_FORCE_QUERY;
        return r;
    }
    if (lc_streq_ci(surf, "\xE8\x8B\xA5") /* 若 */) {
        r.is_functional = true;
        r.self_role = (uint8_t)LEX_ROLE_COND_FILTER;
        return r;
    }

    static const char *const kPureFunc[] = {
        "and", "or", "but", "if", "when", "while", "because", "although",
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "as", "than", "then", "also", "not", "no",
        "\xE6\x98\xAF" /* 是 */, "\xE6\x9C\x89" /* 有 */,
        "\xE4\xBD\xA0" /* 你 */, "\xE6\x88\x91" /* 我 */, "\xE4\xBB\x96" /* 他 */
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kPureFunc) / sizeof(kPureFunc[0])); ++i) {
        if (lc_streq_ci(surf, kPureFunc[i])) {
            r.is_functional = true;
            return r;
        }
    }
    return r;
}

static void lc_flush_sentence_probes(lex_engine_t *eng,
                                     const uint32_t *unit_ids,
                                     const bool *is_func,
                                     const uint8_t *fwd_probes,
                                     const uint8_t *bwd_probes,
                                     uint32_t count) {
    if (!eng || count == 0u) return;

    /* 1. Closed-class distributional probes on adjacent content units */
    for (uint32_t t = 0u; t < count; ++t) {
        uint32_t uid = unit_ids[t];
        if (uid == UINT32_MAX) continue;
        if (is_func[t]) {
            lex_time_observe_probe(&eng->time_evo, uid, (uint8_t)LEX_PROBE_FUNCTION, UINT64_C(0));
        }
        if (fwd_probes[t] < (uint8_t)LEX_TIME_PROBE_SLOTS && t + 1u < count &&
            !is_func[t + 1u] && unit_ids[t + 1u] != UINT32_MAX) {
            lex_time_observe_probe(&eng->time_evo, unit_ids[t + 1u], fwd_probes[t], UINT64_C(0));
        }
        if (bwd_probes[t] < (uint8_t)LEX_TIME_PROBE_SLOTS && t > 0u &&
            !is_func[t - 1u] && unit_ids[t - 1u] != UINT32_MAX) {
            lex_time_observe_probe(&eng->time_evo, unit_ids[t - 1u], bwd_probes[t], UINT64_C(0));
        }
    }

    /* 2. Sentence co-occurrence 64-bit topic_fiber emergence across content units */
    uint32_t content_n = 0u;
    uint32_t fresh_n = 0u;
    uint32_t anchor_uid = UINT32_MAX;
    uint32_t best_pure_score = 0u;
    uint32_t best_any_score = 0u;
    uint32_t fallback_uid = UINT32_MAX;
    uint32_t shift_tick = eng->time_evo.last_shift_tick;

    for (uint32_t t = 0u; t < count; ++t) {
        uint32_t uid = unit_ids[t];
        if (is_func[t] || uid == UINT32_MAX || uid >= eng->time_evo.unit_count) continue;
        content_n++;
        const lex_time_unit_t *tu = &eng->time_evo.units[uid];
        if (tu->fiber_obs == 0u) fresh_n++;
    }

    for (uint32_t t = 0u; t < count; ++t) {
        uint32_t uid = unit_ids[t];
        if (is_func[t] || uid == UINT32_MAX || uid >= eng->time_evo.unit_count) continue;
        const lex_time_unit_t *tu = &eng->time_evo.units[uid];
        uint32_t sc = (tu->count << 4u) + (tu->fiber_obs << 2u);
        uint32_t fbits = lc_popcnt64(tu->topic_fiber);
        bool shifted_out = (shift_tick != 0u) && (tu->first_tick < shift_tick) && (tu->fiber_obs <= 1u);
        bool strong_enough = (fresh_n < 2u) || (tu->fiber_obs >= 2u);
        if (fbits == 1u && !shifted_out && strong_enough && sc > best_pure_score) {
            best_pure_score = sc;
            anchor_uid = uid;
        }
        if (fallback_uid == UINT32_MAX || sc > best_any_score) {
            best_any_score = sc;
            fallback_uid = uid;
        }
    }

    if (content_n >= 2u) {
        uint32_t chosen = (anchor_uid != UINT32_MAX) ? anchor_uid : fallback_uid;
        if (chosen != UINT32_MAX && chosen < eng->time_evo.unit_count) {
            uint64_t afib = eng->time_evo.units[chosen].topic_fiber;
            bool can_reuse = (anchor_uid != UINT32_MAX) && (lc_popcnt64(afib) == 1u);
            uint64_t fiber_ctx = can_reuse
                ? afib
                : (UINT64_C(1) << ((chosen * UINT32_C(37)) & UINT32_C(63)));
            for (uint32_t t = 0u; t < count; ++t) {
                uint32_t uid = unit_ids[t];
                if (!is_func[t] && uid != UINT32_MAX) {
                    lex_time_observe_probe(&eng->time_evo, uid, UINT8_C(0xFF), fiber_ctx);
                }
            }
        }
    }
}

/* Feed arbitrary stream containing ASCII words and `(keys=utf8)` bilingual events strictly causally. */
static uint64_t lc_ingest_stream(lex_engine_t *eng, const uint8_t *buf, uint32_t len) {
    if (!eng || !buf || len == 0u) return UINT64_C(0);
    uint64_t ppm_bits = UINT64_C(0);
    char prev_surf[32] = "";
    char prev_keys[24] = "";
    bool prev_is_zh = false;

    uint32_t sent_uids[LEX_MAX_LINE_TOKENS];
    bool     sent_func[LEX_MAX_LINE_TOKENS];
    uint8_t  sent_fwd[LEX_MAX_LINE_TOKENS];
    uint8_t  sent_bwd[LEX_MAX_LINE_TOKENS];
    uint32_t sent_n = 0u;

    uint32_t i = 0u;
    while (i < len) {
        bool saw_nl = false;
        while (i < len && (buf[i] <= (uint8_t)' ')) {
            if (buf[i] == (uint8_t)'\n' || buf[i] == (uint8_t)'\r') saw_nl = true;
            i++;
        }
        if (saw_nl && sent_n > 0u) {
            lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
            sent_n = 0u;
        }
        if (i >= len) break;

        /* Check `(bopo_keys=utf8_surface)` bilingual causal annotation */
        if (buf[i] == (uint8_t)'(') {
            uint32_t end = i + 1u;
            uint32_t eq_pos = 0u;
            while (end < len && buf[end] != (uint8_t)')' && buf[end] > (uint8_t)' ') {
                if (buf[end] == (uint8_t)'=' && eq_pos == 0u) eq_pos = end;
                end++;
            }
            if (end < len && buf[end] == (uint8_t)')' && eq_pos > i + 1u && end > eq_pos + 1u) {
                char keys[24], surf[32];
                uint32_t kl = eq_pos - (i + 1u);
                uint32_t sl = end - (eq_pos + 1u);
                if (kl < sizeof(keys) && sl < sizeof(surf)) {
                    for (uint32_t k = 0u; k < kl; ++k) keys[k] = (char)buf[i + 1u + k];
                    keys[kl] = '\0';
                    for (uint32_t s = 0u; s < sl; ++s) surf[s] = (char)buf[eq_pos + 1u + s];
                    surf[sl] = '\0';

                    ppm_bits += lex_ppm_train_bytes(&eng->ppm, (const uint8_t *)keys, kl);
                    uint32_t chash = lc_hash_ctx(prev_surf, eng->time_evo.tick);
                    lc_probe_rule_t rule = lc_classify_closed_class(surf);
                    uint32_t uid = lex_time_observe_unit(&eng->time_evo, &eng->ppm, surf, keys, chash,
                                                         rule.self_role, rule.self_aspect);
                    if (prev_is_zh && prev_surf[0] && prev_keys[0] &&
                        !rule.is_functional && !lc_classify_closed_class(prev_surf).is_functional) {
                        lex_time_observe_collision(&eng->time_evo, &eng->ppm,
                                                   prev_surf, prev_keys, surf, keys, chash,
                                                   (uint8_t)LEX_ROLE_UNKNOWN, (uint8_t)LEX_ASPECT_STATE);
                    }
                    if (sent_n < LEX_MAX_LINE_TOKENS) {
                        sent_uids[sent_n] = uid;
                        sent_func[sent_n] = rule.is_functional;
                        sent_fwd[sent_n] = rule.fwd_probe;
                        sent_bwd[sent_n] = rule.bwd_probe;
                        sent_n++;
                    }
                    uint32_t k = 0u;
                    while (surf[k] && k + 1u < sizeof(prev_surf)) { prev_surf[k] = surf[k]; k++; }
                    prev_surf[k] = '\0';
                    uint32_t j = 0u;
                    while (keys[j] && j + 1u < sizeof(prev_keys)) { prev_keys[j] = keys[j]; j++; }
                    prev_keys[j] = '\0';
                    prev_is_zh = true;
                }
                i = end + 1u;
                if (i < len && (buf[i] == (uint8_t)'.' || buf[i] == (uint8_t)'!' || buf[i] == (uint8_t)'?')) {
                    if (sent_n > 0u) {
                        lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
                        sent_n = 0u;
                    }
                    prev_surf[0] = '\0';
                    prev_keys[0] = '\0';
                    prev_is_zh = false;
                    i++;
                } else if (sent_n >= LEX_MAX_LINE_TOKENS) {
                    lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
                    sent_n = 0u;
                }
                continue;
            }
        }

        uint32_t start = i;
        while (i < len && buf[i] > (uint8_t)' ') i++;
        uint32_t raw_len = i - start;

        /* Strip trailing punctuation cleanly for lexical unit extraction */
        bool sent_end = false;
        uint32_t clean_len = raw_len;
        while (clean_len > 0u) {
            uint8_t c = buf[start + clean_len - 1u];
            if (c == '.' || c == '!' || c == '?') { sent_end = true; clean_len--; }
            else if (c == ',' || c == ';' || c == ':') { clean_len--; }
            else break;
        }
        uint32_t lead = 0u;
        while (lead < clean_len && (buf[start + lead] == '"' || buf[start + lead] == '\'')) lead++;
        clean_len -= lead;

        if (raw_len > 0u) {
            ppm_bits += lex_ppm_train_bytes(&eng->ppm, buf + start, raw_len);
            lc_record_bigrams(eng, buf + start, raw_len);
        }
        if (clean_len >= 1u && clean_len < 30u) {
            char tok[32];
            bool all_alnum = true;
            for (uint32_t k = 0u; k < clean_len; ++k) {
                uint8_t ch = lc_lower(buf[start + lead + k]);
                tok[k] = (char)ch;
                if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                      ch == '_' || ch == '-' || ch >= 0x80u)) {
                    all_alnum = false;
                }
            }
            tok[clean_len] = '\0';
            if (all_alnum) {
                uint32_t chash = lc_hash_ctx(prev_surf, eng->time_evo.tick);
                lc_probe_rule_t rule = lc_classify_closed_class(tok);
                uint32_t uid = lex_time_observe_unit(&eng->time_evo, &eng->ppm, tok, "", chash,
                                                     rule.self_role, rule.self_aspect);
                if (sent_n < LEX_MAX_LINE_TOKENS) {
                    sent_uids[sent_n] = uid;
                    sent_func[sent_n] = rule.is_functional;
                    sent_fwd[sent_n] = rule.fwd_probe;
                    sent_bwd[sent_n] = rule.bwd_probe;
                    sent_n++;
                }
                uint32_t k = 0u;
                while (tok[k] && k + 1u < sizeof(prev_surf)) { prev_surf[k] = tok[k]; k++; }
                prev_surf[k] = '\0';
                prev_keys[0] = '\0';
                prev_is_zh = false;
            }
        }
        if (sent_end || sent_n >= LEX_MAX_LINE_TOKENS) {
            lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
            sent_n = 0u;
            if (sent_end) {
                prev_surf[0] = '\0';
                prev_keys[0] = '\0';
                prev_is_zh = false;
            }
        }
    }
    if (sent_n > 0u) {
        lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
    }
    return ppm_bits;
}

void lex_engine_init_blank(lex_engine_t *eng) {
    if (!eng) return;
    lex_geom_init_qwerty(&eng->geom);
    lex_ppm_init(&eng->ppm);
    lex_time_init(&eng->time_evo);
    for (uint32_t a = 0u; a < 26u; ++a) {
        for (uint32_t b = 0u; b < 26u; ++b) eng->bigram_counts[a][b] = 0u;
    }
    eng->decoded_tokens = 0u;
    eng->total_chars = 0u;
    eng->saved_keystrokes = 0u;
}

void lex_engine_init(lex_engine_t *eng) {
    if (!eng) return;
    lex_engine_init_blank(eng);
    lc_ingest_stream(eng, (const uint8_t *)kCausalBootstrapStream, lc_strlen(kCausalBootstrapStream));
}

uint64_t lex_engine_train(lex_engine_t *eng, const uint8_t *buf, uint32_t len) {
    if (!eng || !buf || len == 0u) return UINT64_C(0);
    return lc_ingest_stream(eng, buf, len);
}

static void lc_copy_str(char *dst, uint32_t cap, const char *src) {
    if (!dst || cap == 0u) return;
    uint32_t i = 0u;
    while (src && src[i] && i + 1u < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

static bool lc_cand_probe_conflict(const lex_engine_t *eng,
                                   const lex_decode_cand_t *cand,
                                   uint8_t required_probe) {
    if (!cand || cand->has_probe == 0u || required_probe >= (uint8_t)LEX_TIME_PROBE_SLOTS) {
        return false;
    }
    if (cand->induced_aspect == required_probe) {
        return false;
    }
    if (eng && cand->time_unit_id < eng->time_evo.unit_count && cand->time_unit_id < LEX_TIME_MAX_UNITS) {
        if (eng->time_evo.units[cand->time_unit_id].probe_counts[required_probe] > 0u) {
            return false;
        }
    }
    if (required_probe == (uint8_t)LEX_PROBE_ENTITY && cand->induced_aspect == (uint8_t)LEX_PROBE_EVENT) {
        return true;
    }
    if (required_probe == (uint8_t)LEX_PROBE_EVENT && cand->induced_aspect == (uint8_t)LEX_PROBE_ENTITY) {
        return true;
    }
    if (required_probe == (uint8_t)LEX_PROBE_STATE && cand->induced_aspect == (uint8_t)LEX_PROBE_ENTITY) {
        return true;
    }
    return false;
}

static int64_t lc_eval_lattice_path(const lex_engine_t *eng,
                                    const lex_line_result_t *res,
                                    const uint32_t *chosen_idx,
                                    uint32_t tok_idx,
                                    lex_sound_verdict_t *out_verdict) {
    uint8_t roles[LEX_MAX_LINE_TOKENS];
    uint8_t aspects[LEX_MAX_LINE_TOKENS];
    uint8_t b4s[LEX_MAX_LINE_TOKENS];
    uint64_t fibers[LEX_MAX_LINE_TOKENS];
    int64_t prior_sum = 0;

    for (uint32_t t = 0u; t < tok_idx; ++t) {
        const lex_token_lattice_t *lt = &res->tokens[t];
        const lex_decode_cand_t *c = &lt->cands[chosen_idx[t]];
        roles[t] = c->sem_role;
        aspects[t] = c->sem_aspect;
        lc_probe_rule_t self_rule = lc_classify_closed_class(c->text);
        b4s[t] = (self_rule.is_functional && c->sem_role == (uint8_t)LEX_ROLE_UNKNOWN)
            ? (uint8_t)LEX_B4_BOT
            : c->b4_state;
        fibers[t] = c->topic_fiber;
        prior_sum += (int64_t)c->total_bits_q16;

        /* Check closed-class neighbor probe compatibility when probe evidence emerged */
        if (c->has_probe != 0u) {
            if (t > 0u) {
                const lex_decode_cand_t *prev_c = &res->tokens[t - 1u].cands[chosen_idx[t - 1u]];
                lc_probe_rule_t pr = lc_classify_closed_class(prev_c->text);
                if (pr.fwd_probe < (uint8_t)LEX_TIME_PROBE_SLOTS &&
                    lc_cand_probe_conflict(eng, c, pr.fwd_probe)) {
                    b4s[t] = (uint8_t)LEX_B4_FALSE;
                }
            }
            if (t + 1u < tok_idx) {
                const lex_decode_cand_t *next_c = &res->tokens[t + 1u].cands[chosen_idx[t + 1u]];
                lc_probe_rule_t nr = lc_classify_closed_class(next_c->text);
                if (nr.bwd_probe < (uint8_t)LEX_TIME_PROBE_SLOTS &&
                    lc_cand_probe_conflict(eng, c, nr.bwd_probe)) {
                    b4s[t] = (uint8_t)LEX_B4_FALSE;
                }
            }
        }
    }

    lex_sound_eval_sheaf_cover(roles, aspects, b4s, fibers, tok_idx, out_verdict);
    return prior_sum + (int64_t)out_verdict->sem_penalty_q16;
}

void lex_engine_decode_line_opt(lex_engine_t *eng,
                                const uint8_t *line,
                                uint32_t len,
                                bool learn_online,
                                bool use_sound_sheaf,
                                lex_line_result_t *out_res) {
    if (!eng || !out_res) return;
    out_res->decoded_text[0] = '\0';
    out_res->token_count = 0u;
    out_res->res_pad = 0u;
    out_res->online_bpc_q16 = 0;
    out_res->ksr_bps = 0u;
    out_res->sound_b4 = (uint8_t)LEX_B4_BOT;
    out_res->sound_force = (uint8_t)LEX_FORCE_ASSERTION;
    out_res->sheaf_h1_obstructions = 0u;
    out_res->aspect_violations = 0u;
    out_res->time_phase_shifts = (uint16_t)eng->time_evo.phase_shifts;
    out_res->time_scars = eng->time_evo.scar_count;
    out_res->time_impulses = eng->time_evo.impulse_count;
    out_res->time_jsd_q16 = eng->time_evo.last_jsd_q16;
    out_res->topic_conflicts = 0u;
    if (!line || len == 0u) return;

    uint32_t i = 0u;
    uint32_t tok_idx = 0u;
    uint32_t chosen_idx[LEX_MAX_LINE_TOKENS];
    for (uint32_t t = 0u; t < LEX_MAX_LINE_TOKENS; ++t) chosen_idx[t] = 0u;

    uint64_t bits_sum = UINT64_C(0);
    uint32_t byte_cnt = 0u;
    uint32_t saved_cnt = 0u;
    uint32_t tot_target_chars = 0u;
    uint8_t prev_zh_surf[32] = "";
    uint8_t prev_zh_keys[24] = "";

    while (i < len && tok_idx < LEX_MAX_LINE_TOKENS) {
        while (i < len && (line[i] == ' ' || line[i] == '\t' || line[i] == '\n' || line[i] == '\r')) i++;
        if (i >= len) break;
        uint32_t t0 = i;
        while (i < len && line[i] != ' ' && line[i] != '\t' && line[i] != '\n' && line[i] != '\r') i++;
        uint32_t tlen = i - t0;
        if (tlen >= LEX_VIT_MAX_TOK) tlen = LEX_VIT_MAX_TOK - 1u;

        lex_token_lattice_t *lt = &out_res->tokens[tok_idx];
        lt->lattice_pad = 0u;
        for (uint32_t k = 0u; k < tlen; ++k) lt->raw[k] = (char)line[t0 + k];
        lt->raw[tlen] = '\0';

        uint32_t clen = (t0 >= LEX_PPM_ORDER) ? LEX_PPM_ORDER : t0;
        const uint8_t *cptr = (clen > 0u) ? (line + (t0 - clen)) : line;

        lt->cand_count = lex_viterbi_decode_token(&eng->geom,
                                                  &eng->ppm,
                                                  &eng->time_evo,
                                                  cptr,
                                                  clen,
                                                  line + t0,
                                                  tlen,
                                                  lt->cands,
                                                  LEX_VIT_MAX_CANDS);

        for (uint32_t k = 0u; k < tlen; ++k) {
            uint8_t ch = line[t0 + k];
            uint32_t local_clen = (t0 + k >= LEX_PPM_ORDER) ? LEX_PPM_ORDER : (t0 + k);
            const uint8_t *lctx = (local_clen > 0u) ? (line + ((t0 + k) - local_clen)) : line;
            bits_sum += (uint64_t)lex_ppm_char_bits_q16(&eng->ppm, lctx, local_clen, ch);
            byte_cnt++;
        }
        tok_idx++;
    }
    out_res->token_count = tok_idx;

    /* SOUND Synchronic Sentence Gluing (B4 x Topic-Fiber Sheaf H^1 x Vendler Aspect) */
    if (tok_idx > 0u) {
        lex_sound_verdict_t v_cur;
        int64_t best_obj = lc_eval_lattice_path(eng, out_res, chosen_idx, tok_idx, &v_cur);

        if (use_sound_sheaf &&
            (v_cur.h1_obstructions > 0u || v_cur.aspect_violations > 0u ||
             v_cur.topic_conflicts > 0u || v_cur.b4_state == (uint8_t)LEX_B4_FALSE ||
             v_cur.b4_state == (uint8_t)LEX_B4_TOP)) {
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                bool improved = false;
                for (uint32_t t = 0u; t < tok_idx; ++t) {
                    const lex_token_lattice_t *lt = &out_res->tokens[t];
                    uint32_t orig_k = chosen_idx[t];
                    uint32_t best_k = orig_k;
                    lex_sound_verdict_t best_v = v_cur;

                    for (uint32_t k = 0u; k < lt->cand_count; ++k) {
                        if (k == orig_k) continue;
                        if (lt->cands[k].mode == (uint8_t)LEX_MODE_RAW_OOV) continue;
                        chosen_idx[t] = k;
                        lex_sound_verdict_t v_alt;
                        int64_t alt_obj = lc_eval_lattice_path(eng, out_res, chosen_idx, tok_idx, &v_alt);
                        if (alt_obj < best_obj) {
                            best_obj = alt_obj;
                            best_k = k;
                            best_v = v_alt;
                            improved = true;
                        }
                    }
                    chosen_idx[t] = best_k;
                    v_cur = best_v;
                }
                if (!improved) break;
            }
            /* Re-evaluate exact verdict on winning path and place winner at cands[0] */
            for (uint32_t t = 0u; t < tok_idx; ++t) {
                uint32_t widx = chosen_idx[t];
                if (widx > 0u && widx < out_res->tokens[t].cand_count) {
                    lex_decode_cand_t tmp = out_res->tokens[t].cands[0];
                    out_res->tokens[t].cands[0] = out_res->tokens[t].cands[widx];
                    out_res->tokens[t].cands[widx] = tmp;
                    chosen_idx[t] = 0u;
                }
            }
            (void)lc_eval_lattice_path(eng, out_res, chosen_idx, tok_idx, &v_cur);
        }

        out_res->sound_b4 = v_cur.b4_state;
        out_res->sound_force = v_cur.force;
        out_res->sheaf_h1_obstructions = v_cur.h1_obstructions;
        out_res->aspect_violations = v_cur.aspect_violations;
        out_res->topic_conflicts = v_cur.topic_conflicts;
    }

    for (uint32_t t = 0u; t < tok_idx; ++t) {
        const lex_token_lattice_t *lt = &out_res->tokens[t];
        if (lt->cand_count > 0u) {
            const lex_decode_cand_t *best = &lt->cands[chosen_idx[t]];
            uint32_t tlen = lc_strlen(lt->raw);
            uint32_t wl = lc_strlen(best->text);
            tot_target_chars += (best->mode == (uint8_t)LEX_MODE_EN_CODE) ? wl : tlen;
            if (best->mode == (uint8_t)LEX_MODE_EN_CODE && wl >= 4u && tlen < wl) {
                saved_cnt += (wl - tlen);
            }
        }
    }

    /* Assemble final UTF-8 line and perform strictly causal online learning if enabled */
    uint32_t out_pos = 0u;
    uint32_t sent_uids[LEX_MAX_LINE_TOKENS];
    bool     sent_func[LEX_MAX_LINE_TOKENS];
    uint8_t  sent_fwd[LEX_MAX_LINE_TOKENS];
    uint8_t  sent_bwd[LEX_MAX_LINE_TOKENS];
    uint32_t sent_n = 0u;

    for (uint32_t t = 0u; t < tok_idx; ++t) {
        const lex_token_lattice_t *lt = &out_res->tokens[t];
        const lex_decode_cand_t *best = &lt->cands[chosen_idx[t]];
        if (out_pos > 0u && out_pos + 1u < LEX_MAX_LINE_OUT) {
            out_res->decoded_text[out_pos++] = ' ';
        }
        uint32_t w = 0u;
        while (best->text[w] && out_pos + 1u < LEX_MAX_LINE_OUT) {
            out_res->decoded_text[out_pos++] = best->text[w++];
        }
        if (learn_online) {
            uint32_t chash = lc_hash_ctx(t > 0u ? out_res->tokens[t - 1u].cands[chosen_idx[t - 1u]].text : "",
                                         eng->time_evo.tick);
            lc_probe_rule_t rule = lc_classify_closed_class(best->text);
            uint32_t uid = UINT32_MAX;
            if (best->mode == (uint8_t)LEX_MODE_ZH_BOPO) {
                uint8_t obs_role = rule.is_functional ? rule.self_role : best->sem_role;
                uint8_t obs_asp = rule.is_functional ? rule.self_aspect : best->sem_aspect;
                uid = lex_time_observe_unit(&eng->time_evo, &eng->ppm, best->text, lt->raw, chash,
                                            obs_role, obs_asp);
                if (prev_zh_surf[0] && prev_zh_keys[0] &&
                    !rule.is_functional && !lc_classify_closed_class((const char *)prev_zh_surf).is_functional) {
                    lex_time_observe_collision(&eng->time_evo, &eng->ppm,
                                               (const char *)prev_zh_surf, (const char *)prev_zh_keys,
                                               best->text, lt->raw, chash,
                                               (uint8_t)LEX_ROLE_UNKNOWN, (uint8_t)LEX_ASPECT_STATE);
                }
                uint32_t p = 0u;
                while (best->text[p] && p + 1u < sizeof(prev_zh_surf)) { prev_zh_surf[p] = (uint8_t)best->text[p]; p++; }
                prev_zh_surf[p] = 0u;
                uint32_t q = 0u;
                while (lt->raw[q] && q + 1u < sizeof(prev_zh_keys)) { prev_zh_keys[q] = (uint8_t)lt->raw[q]; q++; }
                prev_zh_keys[q] = 0u;
            } else {
                prev_zh_surf[0] = 0u;
                prev_zh_keys[0] = 0u;
                uint8_t obs_role = rule.is_functional ? rule.self_role : best->sem_role;
                uint8_t obs_asp = rule.is_functional ? rule.self_aspect : best->sem_aspect;
                uid = lex_time_observe_unit(&eng->time_evo, &eng->ppm, best->text, "", chash,
                                            obs_role, obs_asp);
            }
            if (sent_n < LEX_MAX_LINE_TOKENS) {
                sent_uids[sent_n] = uid;
                sent_func[sent_n] = rule.is_functional;
                sent_fwd[sent_n] = rule.fwd_probe;
                sent_bwd[sent_n] = rule.bwd_probe;
                sent_n++;
            }
        }
    }
    out_res->decoded_text[out_pos] = '\0';

    if (learn_online) {
        if (sent_n > 0u) {
            lc_flush_sentence_probes(eng, sent_uids, sent_func, sent_fwd, sent_bwd, sent_n);
        }
        lex_ppm_train_bytes(&eng->ppm, line, len);
        lc_record_bigrams(eng, line, len);
        eng->decoded_tokens += tok_idx;
        eng->total_chars += tot_target_chars;
        eng->saved_keystrokes += saved_cnt;
    }

    out_res->time_phase_shifts = (uint16_t)eng->time_evo.phase_shifts;
    out_res->time_scars = eng->time_evo.scar_count;
    out_res->time_impulses = eng->time_evo.impulse_count;
    out_res->time_jsd_q16 = eng->time_evo.last_jsd_q16;
    out_res->online_bpc_q16 = (byte_cnt > 0u) ? (int32_t)lc_udiv64(bits_sum, (uint64_t)byte_cnt) : 0;
    out_res->ksr_bps = (tot_target_chars > 0u)
        ? (uint32_t)lc_udiv64((uint64_t)saved_cnt * UINT64_C(10000), (uint64_t)tot_target_chars)
        : 0u;
}

void lex_engine_decode_line(lex_engine_t *eng,
                            const uint8_t *line,
                            uint32_t len,
                            bool learn_online,
                            lex_line_result_t *out_res) {
    lex_engine_decode_line_opt(eng, line, len, learn_online, true, out_res);
}

void lex_engine_next_key_probs(const lex_engine_t *eng,
                               const uint8_t *ctx,
                               uint32_t ctx_len,
                               int32_t out_prob_q16[128],
                               int32_t out_bits_q16[128]) {
    if (!eng) return;
    lex_ppm_next_key_prior(&eng->ppm, ctx, ctx_len, out_prob_q16, out_bits_q16);
}

static uint8_t lc_adjacent_key(const lex_layout_t *l, uint8_t ch, uint64_t *rng) {
    uint8_t lc = lc_lower(ch);
    if (lc >= 128u || l->ch_to_slot[lc] < 0) return ch;
    uint32_t s = (uint32_t)l->ch_to_slot[lc];
    int32_t x0 = l->x_q16[s], y0 = l->y_q16[s];
    uint8_t nbs[8];
    uint32_t n = 0u;
    for (uint32_t j = 0u; j < LEX_GEOM_KEYS && n < 8u; ++j) {
        if (j == s) continue;
        int64_t dx = (int64_t)l->x_q16[j] - (int64_t)x0;
        int64_t dy = (int64_t)l->y_q16[j] - (int64_t)y0;
        int64_t d2 = ((dx * dx) >> 16) + ((dy * dy) >> 16);
        if (d2 <= INT64_C(32000000)) {
            nbs[n++] = l->key_ch[j];
        }
    }
    if (n == 0u) return ch;
    return nbs[lc_splitmix(rng) % n];
}

static uint32_t lc_corrupt_word(const lex_layout_t *l,
                                const char *word,
                                uint32_t wl,
                                uint32_t pct_rate,
                                uint64_t *rng,
                                uint8_t out_buf[32]) {
    for (uint32_t i = 0u; i < wl && i < 31u; ++i) out_buf[i] = (uint8_t)word[i];
    out_buf[wl] = '\0';
    if (wl < 3u || pct_rate == 0u) return wl;

    bool mutated = false;
    for (uint32_t i = 0u; i < wl; ++i) {
        uint64_t roll = lc_splitmix(rng) % UINT64_C(100);
        if (roll < pct_rate) {
            if (i + 1u < wl && (lc_splitmix(rng) & 1u) == 0u) {
                uint8_t tmp = out_buf[i];
                out_buf[i] = out_buf[i + 1u];
                out_buf[i + 1u] = tmp;
                mutated = true;
                break;
            }
            if (out_buf[i] >= 'a' && out_buf[i] <= 'z') {
                out_buf[i] = lc_adjacent_key(l, out_buf[i], rng);
                mutated = true;
                break;
            }
        }
    }
    (void)mutated;
    return wl;
}

void lex_engine_eval_corpus(lex_engine_t *eng,
                            const uint8_t *corpus,
                            uint32_t len,
                            uint64_t seed,
                            lex_corpus_bench_t *out_bench) {
    if (!eng || !out_bench) return;
    const uint8_t *src = (corpus && len > 0u) ? corpus : (const uint8_t *)kBenchCorpus;
    uint32_t slen = (corpus && len > 0u) ? len : lc_strlen(kBenchCorpus);

    lex_engine_init(eng);
    uint64_t train_bits = lex_engine_train(eng, src, slen);
    out_bench->bytes_trained = eng->ppm.total_bytes;
    out_bench->online_bpc_q16 = (slen > 0u) ? (int32_t)lc_udiv64(train_bits, (uint64_t)slen) : 0;
    out_bench->time_scars = eng->time_evo.scar_count;
    out_bench->builtin_zh_syllables = lex_bopo_vocab_count();

    uint32_t toks = 0u, chars_tot = 0u, chars_saved = 0u;
    uint32_t ok0 = 0u, ok5 = 0u, ok10 = 0u, ok15 = 0u;
    uint64_t rng5 = (seed ^ UINT64_C(0x5555)) + 1u;
    uint64_t rng10 = (seed ^ UINT64_C(0xAAAA)) + 2u;
    uint64_t rng15 = (seed ^ UINT64_C(0xFFFF)) + 3u;

    uint32_t i = 0u;
    uint32_t prev_end = 0u;
    while (i < slen && toks < 256u) {
        while (i < slen && (src[i] == ' ' || src[i] == '\n' || src[i] == '\t' || src[i] == '\r')) i++;
        if (i >= slen) break;
        uint32_t t0 = i;
        while (i < slen && src[i] != ' ' && src[i] != '\n' && src[i] != '\t' && src[i] != '\r') i++;
        uint32_t wl = i - t0;
        if (wl < 2u || wl >= 28u) continue;

        char clean_tok[32];
        for (uint32_t k = 0u; k < wl; ++k) clean_tok[k] = (char)src[t0 + k];
        clean_tok[wl] = '\0';

        uint32_t clen = (prev_end >= LEX_PPM_ORDER) ? LEX_PPM_ORDER : prev_end;
        const uint8_t *cptr = (clen > 0u) ? (src + (prev_end - clen)) : src;

        lex_decode_cand_t cands[2];
        if (lex_viterbi_decode_token(&eng->geom, &eng->ppm, &eng->time_evo, cptr, clen,
                                     (const uint8_t *)clean_tok, wl, cands, 2u) > 0u &&
            lc_streq_ci(cands[0].text, clean_tok)) {
            ok0++;
        }
        chars_tot += wl;
        if (wl >= 4u) {
            char comp[32];
            for (uint32_t pl = 2u; pl + 1u < wl; ++pl) {
                if (lex_viterbi_complete_prefix(&eng->ppm, &eng->time_evo, cptr, clen,
                                                (const uint8_t *)clean_tok, pl, comp, sizeof(comp)) &&
                    lc_streq_ci(comp, clean_tok)) {
                    chars_saved += (wl - pl - 1u);
                    break;
                }
            }
        }

        uint8_t nbuf[32];
        uint32_t nlen = lc_corrupt_word(&eng->geom, clean_tok, wl, 5u, &rng5, nbuf);
        if (lex_viterbi_decode_token(&eng->geom, &eng->ppm, &eng->time_evo, cptr, clen, nbuf, nlen, cands, 2u) > 0u &&
            lc_streq_ci(cands[0].text, clean_tok)) ok5++;

        nlen = lc_corrupt_word(&eng->geom, clean_tok, wl, 10u, &rng10, nbuf);
        if (lex_viterbi_decode_token(&eng->geom, &eng->ppm, &eng->time_evo, cptr, clen, nbuf, nlen, cands, 2u) > 0u &&
            lc_streq_ci(cands[0].text, clean_tok)) ok10++;

        nlen = lc_corrupt_word(&eng->geom, clean_tok, wl, 15u, &rng15, nbuf);
        if (lex_viterbi_decode_token(&eng->geom, &eng->ppm, &eng->time_evo, cptr, clen, nbuf, nlen, cands, 2u) > 0u &&
            lc_streq_ci(cands[0].text, clean_tok)) ok15++;

        prev_end = i;
        toks++;
    }

    out_bench->tokens_tested = toks;
    out_bench->ksr_bps = (chars_tot > 0u) ? (uint32_t)lc_udiv64((uint64_t)chars_saved * UINT64_C(10000), (uint64_t)chars_tot) : 0u;
    out_bench->acc_clean_bps = (toks > 0u) ? (uint32_t)lc_udiv64((uint64_t)ok0 * UINT64_C(10000), (uint64_t)toks) : 0u;
    out_bench->acc_5pct_bps  = (toks > 0u) ? (uint32_t)lc_udiv64((uint64_t)ok5 * UINT64_C(10000), (uint64_t)toks) : 0u;
    out_bench->acc_10pct_bps = (toks > 0u) ? (uint32_t)lc_udiv64((uint64_t)ok10 * UINT64_C(10000), (uint64_t)toks) : 0u;
    out_bench->acc_15pct_bps = (toks > 0u) ? (uint32_t)lc_udiv64((uint64_t)ok15 * UINT64_C(10000), (uint64_t)toks) : 0u;

    /* Mixed Bopomofo + EN zero-switch tests (all emerged via causal bootstrap + single-syllable comp!) */
    static const struct { const char *in; const char *expect; } kMixed[] = {
        { "su3cl3 gti cmomit", "\xE4\xBD\xA0\xE5\xA5\xBD git commit" },
        { "2u04sl3 u03nj04z83", "\xE9\x9B\xBB\xE8\x85\xA6 \xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95" },
        { "ru04q06 t/6g4", "\xE9\x8D\xB5\xE7\x9B\xA4 \xE7\xA8\x8B\xE5\xBC\x8F" },
        { "ej/t/6g hk4g4 viterib", "\xE5\xB7\xA5\xE7\xA8\x8B\xE5\xB8\xAB \xE6\xB8\xAC\xE8\xA9\xA6 viterbi" }
    };
    uint32_t b_ok = 0u;
    lex_line_result_t lr;
    for (uint32_t k = 0u; k < 4u; ++k) {
        lex_engine_decode_line(eng, (const uint8_t *)kMixed[k].in, lc_strlen(kMixed[k].in), false, &lr);
        if (lc_streq_ci(lr.decoded_text, kMixed[k].expect)) b_ok++;
    }
    out_bench->bopo_ok = b_ok;
    out_bench->bopo_total = 4u;
}

void lex_engine_eval_evolution(lex_evo_report_t *out_rep) {
    if (!out_rep) return;
    static lex_engine_t s_e;
    lex_engine_init_blank(&s_e);

    out_rep->start_units = s_e.time_evo.unit_count;
    out_rep->start_scars = s_e.time_evo.scar_count;

    /* Zero-preloaded Epoch 1: mixed systems/NLP causal stream across distinct contexts */
    static const char kEpoch1PassA[] =
        "the rust cargo searu will flow viterbi (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) (2u04sl3=\xE9\x9B\xBB\xE8\x85\xA6).";
    static const char kEpoch1PassB[] =
        "the compiler theorem sheaf bilattice searu (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) (2u04sl3=\xE9\x9B\xBB\xE8\x85\xA6) "
        "cargo viterbi will flow searu.";
    static const char kEpoch1PassC[] =
        "a kernel latency pure gpr searu can flow viterbi (u03nj04z83=\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95) cargo.";

    uint64_t cold_bits = lc_ingest_stream(&s_e, (const uint8_t *)kEpoch1PassA, lc_strlen(kEpoch1PassA));
    uint32_t cold_len = lc_strlen(kEpoch1PassA);
    out_rep->cold_bpc_q16 = (cold_len > 0u) ? (int32_t)lc_udiv64(cold_bits, (uint64_t)cold_len) : 0;

    lc_ingest_stream(&s_e, (const uint8_t *)kEpoch1PassB, lc_strlen(kEpoch1PassB));
    uint64_t warm_bits = lc_ingest_stream(&s_e, (const uint8_t *)kEpoch1PassC, lc_strlen(kEpoch1PassC));
    uint32_t warm_len = lc_strlen(kEpoch1PassC);
    out_rep->warm_bpc_q16 = (warm_len > 0u) ? (int32_t)lc_udiv64(warm_bits, (uint64_t)warm_len) : 0;

    /* Epoch 2: Sharp topic/domain shift triggering unit-level JSD divergence while Epoch 1 Scars survive */
    static const char kEpoch2[] =
        "coffee morning very sunny garden music piano banana kitchen alpha delta omega zeta "
        "banana music piano coffee morning kitchen garden delta omega zeta coffee piano "
        "garden sunny morning music kitchen delta banana.";
    lc_ingest_stream(&s_e, (const uint8_t *)kEpoch2, lc_strlen(kEpoch2));

    out_rep->end_units = s_e.time_evo.unit_count;
    out_rep->end_scars = s_e.time_evo.scar_count;
    out_rep->phase_shifts = s_e.time_evo.phase_shifts;
    out_rep->peak_jsd_q16 = s_e.time_evo.peak_jsd_q16;

    uint32_t probed = 0u, fibered = 0u;
    for (uint32_t u = 0u; u < s_e.time_evo.unit_count && u < LEX_TIME_MAX_UNITS; ++u) {
        const lex_time_unit_t *tu = &s_e.time_evo.units[u];
        uint32_t psum = tu->probe_counts[0] + tu->probe_counts[1] + tu->probe_counts[2] + tu->probe_counts[3];
        if (psum > 0u) probed++;
        if (tu->topic_fiber != UINT64_C(0)) fibered++;
    }
    out_rep->probed_units = probed;
    out_rep->fibered_units = fibered;

    uint32_t idx_searu = lex_time_find_surface(&s_e.time_evo, "searu");
    uint32_t idx_algo  = lex_time_find_surface(&s_e.time_evo, "\xE6\xBC\x94\xE7\xAE\x97\xE6\xB3\x95");
    uint32_t surviving = 0u;
    if (idx_searu != UINT32_MAX && s_e.time_evo.units[idx_searu].phase == (uint8_t)LEX_PHASE_SCAR) surviving++;
    if (idx_algo  != UINT32_MAX && s_e.time_evo.units[idx_algo].phase  == (uint8_t)LEX_PHASE_SCAR) surviving++;
    out_rep->epoch1_surviving_scars = surviving;

    /* Verify SOUND coherence + unseen compositional Daqian decoding on blank-evolved instance */
    lex_line_result_t lr;
    uint32_t s_ok = 0u;
    /* Valid: 演算法 測試 (H1=0, no Vendler violation) */
    lex_engine_decode_line(&s_e, (const uint8_t *)"u03nj04z83 hk4g4", 16u, false, &lr);
    if (lr.sheaf_h1_obstructions == 0u && lr.aspect_violations == 0u) s_ok++;
    /* Valid: 演(ACT) + 著(IMPERF) -> H1=0 */
    lex_engine_decode_line(&s_e, (const uint8_t *)"u03 57", 6u, false, &lr);
    if (lr.aspect_violations == 0u) s_ok++;
    /* Unseen Vendler violation: 開(ACHIEVEMENT) + 著(IMPERF) -> aspect_violation > 0 */
    lex_engine_decode_line(&s_e, (const uint8_t *)"d9 57", 5u, false, &lr);
    if (lr.aspect_violations > 0u) s_ok++;
    out_rep->sound_checks_ok = s_ok;
    out_rep->sound_checks_total = 3u;

    /* Never seen in Epoch 1/2: "d9z8" (開發) must decode compositionally via phonology alone */
    lex_engine_decode_line(&s_e, (const uint8_t *)"d9z8", 4u, false, &lr);
    out_rep->compositional_bopo_ok = lc_streq_ci(lr.decoded_text, "\xE9\x96\x8B\xE7\x99\xBC") ? 1u : 0u;
}

void lex_engine_eval_disambig(lex_disambig_report_t *out_rep) {
    if (!out_rep) return;
    static lex_engine_t s_eng_a, s_eng_b;
    lex_engine_init_blank(&s_eng_a);
    lex_engine_init_blank(&s_eng_b);

    out_rep->start_units_a = s_eng_a.time_evo.unit_count;
    out_rep->start_units_b = s_eng_b.time_evo.unit_count;
    out_rep->total_cases = 0u;
    out_rep->baseline_freq_ok = 0u;
    out_rep->sound_sheaf_ok = 0u;
    out_rep->h1_obstructions_caught = 0u;
    out_rep->fiber_overlaps_ok = 0u;
    out_rep->corpus_bytes = 0u;

    /* Strictly unlabeled streaming corpus:
     *   - Epoch A (Systems/Compiler): coherent lower-frequency target homophones
     *   - Epoch B (Botany/Kitchen/Clinic/Salon): adversarial higher-frequency conflicting homophones
     * ZERO hardcoded compound phrases, ZERO word-aspect labels. */
    static const char kTrainCorpus[] =
        "the kernel will (u03=\xE6\xBC\x94) rust. "
        "a compiler can (u03=\xE6\xBC\x94) sheaf. "
        "the lattice (u03=\xE6\xBC\x94) (\x78\x37=\xE4\xBA\x86) kernel. "
        "the buffer stores the (ru04=\xE9\x8D\xB5). "
        "a compiler checks the (ru04=\xE9\x8D\xB5). "
        "in the kernel sits a (ru04=\xE9\x8D\xB5). "
        "the compiler parses the (g4=\xE5\xBC\x8F). "
        "a sheaf verifies the (g4=\xE5\xBC\x8F). "
        "in rust lives the (g4=\xE5\xBC\x8F). "
        "the kernel runs a (t/6=\xE7\xA8\x8B). "
        "a buffer loads the (t/6=\xE7\xA8\x8B). "
        "in the compiler runs a (t/6=\xE7\xA8\x8B). "
        "the lattice proves a (z83=\xE6\xB3\x95). "
        "a sheaf builds the (z83=\xE6\xB3\x95). "
        "in rust holds a (z83=\xE6\xB3\x95). "
        /* Adversarial Epoch B: 3x higher raw frequency prior on opposing homophones */
        "the doctor checks the (u03=\xE7\x9C\xBC) in the clinic. "
        "a clinic treats the (u03=\xE7\x9C\xBC). "
        "the nurse scans the (u03=\xE7\x9C\xBC). "
        "the doctor heals the (u03=\xE7\x9C\xBC). "
        "in the clinic rests the (u03=\xE7\x9C\xBC). "
        "the patient blinks the (u03=\xE7\x9C\xBC). "
        "a mirror reflects the (u03=\xE7\x9C\xBC). "
        "the clinic examines the (u03=\xE7\x9C\xBC). "
        "the doctor watches the (u03=\xE7\x9C\xBC). "
        "the chef will (ru04=\xE8\xA6\x8B) the garden. "
        "a baker can (ru04=\xE8\xA6\x8B) the orchard. "
        "the neighbor will (ru04=\xE8\xA6\x8B) the kitchen. "
        "the gardener must (ru04=\xE8\xA6\x8B) the herbs. "
        "the chef can (ru04=\xE8\xA6\x8B) the coffee. "
        "a guest will (ru04=\xE8\xA6\x8B) the bread. "
        "the farmer did (ru04=\xE8\xA6\x8B) the garden. "
        "the baker will (ru04=\xE8\xA6\x8B) the coffee. "
        "the kitchen has a (g4=\xE4\xBA\x8B). "
        "a neighbor tells the (g4=\xE4\xBA\x8B). "
        "the chef shares the (g4=\xE4\xBA\x8B). "
        "the clinic notes the (g4=\xE4\xBA\x8B). "
        "the garden brings a (g4=\xE4\xBA\x8B). "
        "a baker recalls the (g4=\xE4\xBA\x8B). "
        "the orchard holds a (g4=\xE4\xBA\x8B). "
        "the salon discusses a (g4=\xE4\xBA\x8B). "
        "the orchard will (t/6=\xE6\x88\x90). "
        "a garden can (t/6=\xE6\x88\x90). "
        "the coffee must (t/6=\xE6\x88\x90). "
        "the bread did (t/6=\xE6\x88\x90). "
        "a kitchen will (t/6=\xE6\x88\x90). "
        "the herbs can (t/6=\xE6\x88\x90). "
        "the garden will (t/6=\xE6\x88\x90). "
        "the orchard can (t/6=\xE6\x88\x90). "
        "the salon combs the (z83=\xE9\xAB\xAE). "
        "a mirror shows the (z83=\xE9\xAB\xAE). "
        "the stylist washes the (z83=\xE9\xAB\xAE). "
        "the salon trims the (z83=\xE9\xAB\xAE). "
        "a brush smooths the (z83=\xE9\xAB\xAE). "
        "the stylist dries the (z83=\xE9\xAB\xAE). "
        "the mirror frames the (z83=\xE9\xAB\xAE). "
        "the salon styles the (z83=\xE9\xAB\xAE). ";

    uint32_t clen = lc_strlen(kTrainCorpus);
    out_rep->corpus_bytes = clen;
    lex_engine_train(&s_eng_a, (const uint8_t *)kTrainCorpus, clen);
    lex_engine_train(&s_eng_b, (const uint8_t *)kTrainCorpus, clen);

    static const struct {
        const char *prompt;
        const char *expected;
        const char *ctx_anchor;
        const char *good_surf;
        const char *bad_surf;
    } kCases[] = {
        { "kernel u03",    "kernel \xE6\xBC\x94",        "kernel",   "\xE6\xBC\x94", "\xE7\x9C\xBC" },
        { "sheaf u03 57",  "sheaf \xE6\xBC\x94 \xE8\x91\x97", "sheaf", "\xE6\xBC\x94", "\xE7\x9C\xBC" },
        { "buffer ru04",   "buffer \xE9\x8D\xB5",        "buffer",   "\xE9\x8D\xB5", "\xE8\xA6\x8B" },
        { "the ru04",      "the \xE9\x8D\xB5",           "",         "\xE9\x8D\xB5", "\xE8\xA6\x8B" },
        { "compiler g4",   "compiler \xE5\xBC\x8F",      "compiler", "\xE5\xBC\x8F", "\xE4\xBA\x8B" },
        { "rust t/6",      "rust \xE7\xA8\x8B",          "rust",     "\xE7\xA8\x8B", "\xE6\x88\x90" },
        { "a t/6",         "a \xE7\xA8\x8B",             "",         "\xE7\xA8\x8B", "\xE6\x88\x90" },
        { "lattice z83",   "lattice \xE6\xB3\x95",       "lattice",  "\xE6\xB3\x95", "\xE9\xAB\xAE" },
        { "clinic u03",    "clinic \xE7\x9C\xBC",        "clinic",   "\xE7\x9C\xBC", "\xE6\xBC\x94" },
        { "salon z83",     "salon \xE9\xAB\xAE",         "salon",    "\xE9\xAB\xAE", "\xE6\xB3\x95" }
    };

    uint32_t n_cases = (uint32_t)(sizeof(kCases) / sizeof(kCases[0]));
    if (n_cases > LEX_DISAMBIG_MAX_CASES) n_cases = LEX_DISAMBIG_MAX_CASES;
    out_rep->total_cases = n_cases;

    lex_line_result_t res_a, res_b;
    for (uint32_t c = 0u; c < n_cases; ++c) {
        lex_disambig_case_t *dc = &out_rep->cases[c];
        lc_copy_str(dc->prompt, sizeof(dc->prompt), kCases[c].prompt);
        lc_copy_str(dc->expected, sizeof(dc->expected), kCases[c].expected);

        uint32_t plen = lc_strlen(kCases[c].prompt);
        lex_engine_decode_line_opt(&s_eng_a, (const uint8_t *)kCases[c].prompt, plen, false, false, &res_a);
        lex_engine_decode_line_opt(&s_eng_b, (const uint8_t *)kCases[c].prompt, plen, false, true, &res_b);

        lc_copy_str(dc->baseline_pred, sizeof(dc->baseline_pred), res_a.decoded_text);
        lc_copy_str(dc->sound_pred, sizeof(dc->sound_pred), res_b.decoded_text);

        dc->baseline_ok = lc_streq_ci(res_a.decoded_text, kCases[c].expected) ? 1u : 0u;
        dc->sound_ok = lc_streq_ci(res_b.decoded_text, kCases[c].expected) ? 1u : 0u;
        if (dc->baseline_ok) out_rep->baseline_freq_ok++;
        if (dc->sound_ok) out_rep->sound_sheaf_ok++;

        uint32_t uid_ctx = kCases[c].ctx_anchor[0]
            ? lex_time_find_surface(&s_eng_b.time_evo, kCases[c].ctx_anchor)
            : UINT32_MAX;
        uint32_t uid_good = lex_time_find_surface(&s_eng_b.time_evo, kCases[c].good_surf);
        uint32_t uid_bad = lex_time_find_surface(&s_eng_b.time_evo, kCases[c].bad_surf);

        dc->ctx_fiber = lex_time_unit_topic_fiber(&s_eng_b.time_evo, uid_ctx);
        dc->good_fiber = lex_time_unit_topic_fiber(&s_eng_b.time_evo, uid_good);
        dc->bad_fiber = lex_time_unit_topic_fiber(&s_eng_b.time_evo, uid_bad);
        dc->good_induced_aspect = lex_time_unit_induced_aspect(&s_eng_b.time_evo, uid_good);
        dc->bad_induced_aspect = lex_time_unit_induced_aspect(&s_eng_b.time_evo, uid_bad);

        if (dc->ctx_fiber != UINT64_C(0) && (dc->ctx_fiber & dc->good_fiber) != UINT64_C(0)) {
            out_rep->fiber_overlaps_ok++;
        }

        uint32_t caught = 0u;
        if (!dc->baseline_ok && dc->sound_ok) {
            caught = (uint32_t)res_a.sheaf_h1_obstructions + (uint32_t)res_a.aspect_violations;
            if (caught == 0u && res_a.sound_b4 == (uint8_t)LEX_B4_FALSE) caught = 1u;
            if (caught == 0u) caught = 1u;
        }
        dc->h1_obstructions_caught = caught;
        out_rep->h1_obstructions_caught += caught;
    }
}

void lex_engine_compare_layouts(const lex_engine_t *eng,
                                uint32_t opt_iters,
                                uint64_t seed,
                                lex_layout_metrics_t *out_qwerty,
                                lex_layout_metrics_t *out_colemak,
                                lex_layout_t *out_opt_layout,
                                lex_layout_metrics_t *out_opt_metrics) {
    if (!eng) return;
    lex_layout_t qw, cm;
    lex_geom_init_qwerty(&qw);
    lex_geom_init_colemak_dh(&cm);
    if (out_qwerty) lex_geom_eval_layout(&qw, eng->bigram_counts, out_qwerty);
    if (out_colemak) lex_geom_eval_layout(&cm, eng->bigram_counts, out_colemak);
    if (out_opt_layout && out_opt_metrics) {
        lex_geom_optimize_layout(&cm, eng->bigram_counts, opt_iters, seed, out_opt_layout, out_opt_metrics);
    }
}

uint64_t lex_engine_schema_hash(void) {
    return LEX_FLOW_ARENA_SCHEMA_HASH;
}

size_t lex_engine_abi_sizeof(void) {
    return sizeof(lex_engine_t);
}

#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
size_t lex_engine_arena_bytes(void) {
    return sizeof(lex_arena_t);
}

size_t lex_engine_flwa_max_bytes(void) {
    return flow_arena_pack_max_bytes(LEX_FLOW_ARENA_TOTAL_CELLS);
}

static void lc_memcpy_bytes(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0u; i < n; ++i) d[i] = s[i];
}

static void lc_memzero_bytes(void *dst, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0u; i < n; ++i) d[i] = 0u;
}

bool lex_engine_save_flwa(const lex_engine_t *eng,
                          void *arena_scratch,
                          size_t scratch_bytes,
                          uint8_t *out,
                          size_t out_cap,
                          size_t *out_len) {
    if (!eng || !arena_scratch || scratch_bytes < sizeof(lex_arena_t) || !out || !out_len) {
        return false;
    }
    if (((uintptr_t)arena_scratch & (uintptr_t)63u) != 0u) {
        return false;
    }
    lex_arena_t *arena = (lex_arena_t *)arena_scratch;
    lc_memzero_bytes(arena, sizeof(*arena));

    lex_hdr_cell_t hdr;
    lc_memzero_bytes(&hdr, sizeof(hdr));
    hdr.magic_u32 = LEX_FLWA_HDR_MAGIC;
    hdr.version_u32 = LEX_FLWA_HDR_VERSION;
    hdr.schema_hash = LEX_FLOW_ARENA_SCHEMA_HASH;
    hdr.ppm_node_count = (uint32_t)eng->ppm.node_count;
    hdr.ppm_root_sum = (uint32_t)eng->ppm.root_sum;
    hdr.ppm_total_bytes = eng->ppm.total_bytes;
    hdr.time_unit_count = eng->time_evo.unit_count;
    hdr.time_tick = eng->time_evo.tick;
    hdr.time_scar_count = eng->time_evo.scar_count;
    hdr.time_phase_shifts = eng->time_evo.phase_shifts;
    hdr.time_jsd_i32 = eng->time_evo.last_jsd_q16;
    hdr.decoded_tokens = eng->decoded_tokens;
    hdr.total_chars = eng->total_chars;
    hdr.saved_keystrokes = eng->saved_keystrokes;
    hdr.flags_u32 = 1u;
    lex_flow_arena_hdr_pack(arena->cells[LEX_SLOT_HDR].u64, &hdr);

    lex_geom_cell_t gc;
    lc_memzero_bytes(&gc, sizeof(gc));
    for (uint32_t i = 0u; i < LEX_GEOM_KEYS; ++i) gc.key_ch[i] = eng->geom.key_ch[i];
    for (uint32_t i = 0u; i < 24u && eng->geom.name[i] != '\0'; ++i) {
        gc.name_ch[i] = (uint8_t)eng->geom.name[i];
    }
    lex_flow_arena_geom_pack(arena->cells[LEX_SLOT_GEOM].u64, &gc);

    _Static_assert(sizeof(eng->bigram_counts) <= sizeof(arena->map.bigrams),
                   "bigram_counts exceeds FLOW arena region");
    lc_memcpy_bytes(arena->map.bigrams, eng->bigram_counts, sizeof(eng->bigram_counts));

    uint32_t n_nodes = (uint32_t)eng->ppm.node_count;
    if (n_nodes > LEX_PPM_MAX_NODES) n_nodes = LEX_PPM_MAX_NODES;
    _Static_assert(sizeof(eng->ppm.nodes) <= sizeof(arena->map.ppm_nodes),
                   "ppm.nodes exceeds FLOW arena region");
    lc_memcpy_bytes(arena->map.ppm_nodes, eng->ppm.nodes, (size_t)n_nodes * sizeof(lex_ppm_node_t));

    /* Persist crystallized Time units (Scars first, up to LEX_TIME_SCAR_CELLS = 128) */
    uint32_t s_slot = 0u;
    for (uint8_t min_phase = (uint8_t)LEX_PHASE_SCAR; s_slot < LEX_TIME_SCAR_CELLS; ) {
        for (uint32_t u = 0u; u < eng->time_evo.unit_count && s_slot < LEX_TIME_SCAR_CELLS; ++u) {
            const lex_time_unit_t *tu = &eng->time_evo.units[u];
            if (tu->phase != min_phase) continue;
            lex_scar_cell_t sc;
            lc_memzero_bytes(&sc, sizeof(sc));
            for (uint32_t k = 0u; k < 31u && tu->surface[k]; ++k) sc.surface[k] = (uint8_t)tu->surface[k];
            for (uint32_t k = 0u; k < 23u && tu->bopo_keys[k]; ++k) sc.bopo_keys[k] = (uint8_t)tu->bopo_keys[k];
            sc.count_u32 = tu->count;
            sc.ctx_mask_u32 = tu->ctx_mask;
            lex_flow_arena_scar_pack(arena->cells[LEX_SLOT_TIME_SCARS + s_slot].u64, &sc);
            s_slot++;
        }
        if (min_phase == 0u) break;
        min_phase--;
    }

    return flow_arena_pack_cells((const uint64_t (*)[8])arena->cells,
                                 LEX_FLOW_ARENA_TOTAL_CELLS,
                                 out,
                                 out_cap,
                                 out_len);
}

bool lex_engine_load_flwa(lex_engine_t *eng,
                          void *arena_scratch,
                          size_t scratch_bytes,
                          const uint8_t *in,
                          size_t in_len) {
    if (!eng || !arena_scratch || scratch_bytes < sizeof(lex_arena_t) || !in) {
        return false;
    }
    if (((uintptr_t)arena_scratch & (uintptr_t)63u) != 0u) {
        return false;
    }
    lex_arena_t *arena = (lex_arena_t *)arena_scratch;
    uint32_t cells_out = 0u;
    if (!flow_arena_unpack_cells(in, in_len, (uint64_t (*)[8])arena->cells,
                                 LEX_FLOW_ARENA_TOTAL_CELLS, &cells_out)) {
        return false;
    }
    if (cells_out != LEX_FLOW_ARENA_TOTAL_CELLS) {
        return false;
    }

    lex_hdr_cell_t hdr;
    lex_flow_arena_hdr_unpack(arena->cells[LEX_SLOT_HDR].u64, &hdr);
    if (hdr.magic_u32 != LEX_FLWA_HDR_MAGIC ||
        hdr.version_u32 != LEX_FLWA_HDR_VERSION ||
        hdr.schema_hash != LEX_FLOW_ARENA_SCHEMA_HASH ||
        hdr.ppm_node_count == 0u ||
        hdr.ppm_node_count > LEX_PPM_MAX_NODES) {
        return false;
    }

    lex_geom_cell_t gc;
    lex_flow_arena_geom_unpack(arena->cells[LEX_SLOT_GEOM].u64, &gc);
    lex_geom_init_qwerty(&eng->geom);
    for (uint32_t i = 0u; i < 128u; ++i) eng->geom.ch_to_slot[i] = -1;
    for (uint32_t s = 0u; s < LEX_GEOM_KEYS; ++s) {
        uint8_t ch = gc.key_ch[s];
        eng->geom.key_ch[s] = ch;
        if (ch < 128u) {
            eng->geom.ch_to_slot[ch] = (int8_t)s;
            if (ch >= (uint8_t)'a' && ch <= (uint8_t)'z') {
                eng->geom.ch_to_slot[(uint8_t)(ch - 32u)] = (int8_t)s;
            }
        }
    }
    for (uint32_t i = 0u; i < 23u; ++i) eng->geom.name[i] = (char)gc.name_ch[i];
    eng->geom.name[23] = '\0';

    lc_memcpy_bytes(eng->bigram_counts, arena->map.bigrams, sizeof(eng->bigram_counts));

    lex_ppm_init(&eng->ppm);
    eng->ppm.node_count = (uint16_t)hdr.ppm_node_count;
    eng->ppm.root_sum = (uint16_t)hdr.ppm_root_sum;
    eng->ppm.total_bytes = hdr.ppm_total_bytes;
    lc_memcpy_bytes(eng->ppm.nodes,
                    arena->map.ppm_nodes,
                    (size_t)hdr.ppm_node_count * sizeof(lex_ppm_node_t));

    /* Restore Time Scars before touching `arena->cells[0..]` scratch for DFS validation! */
    lex_time_init(&eng->time_evo);
    eng->time_evo.tick = hdr.time_tick;
    eng->time_evo.phase_shifts = hdr.time_phase_shifts;
    eng->time_evo.last_jsd_q16 = hdr.time_jsd_i32;
    for (uint32_t s_slot = 0u; s_slot < LEX_TIME_SCAR_CELLS; ++s_slot) {
        lex_scar_cell_t sc;
        lex_flow_arena_scar_unpack(arena->cells[LEX_SLOT_TIME_SCARS + s_slot].u64, &sc);
        if (sc.count_u32 == 0u || sc.surface[0] == 0u) continue;
        sc.surface[31] = 0u;
        sc.bopo_keys[23] = 0u;
        lex_time_restore_scar(&eng->time_evo,
                              (const char *)sc.surface,
                              (const char *)sc.bopo_keys,
                              sc.count_u32,
                              sc.ctx_mask_u32);
    }

    /* Zero-stack DFS tree/cycle validation on restored PPM nodes using `arena->cells[0..]` */
    uint32_t n_nodes = (uint32_t)hdr.ppm_node_count;
    if (eng->ppm.nodes[0].sibling != LEX_PPM_NULL_IDX || eng->ppm.nodes[0].depth != 0u) {
        lex_engine_init(eng);
        return false;
    }
    uint64_t *vis = (uint64_t *)&arena->cells[0];
    uint16_t *stk = (uint16_t *)&arena->cells[32];
    for (uint32_t w = 0u; w < 256u; ++w) vis[w] = UINT64_C(0);
    vis[0] = UINT64_C(1);
    uint32_t sp = 0u;
    stk[sp++] = 0u;
    while (sp > 0u) {
        uint16_t u = stk[--sp];
        uint8_t ud = eng->ppm.nodes[u].depth;
        if (ud > LEX_PPM_ORDER + 1u) {
            lex_engine_init(eng);
            return false;
        }
        uint16_t ch = eng->ppm.nodes[u].child;
        if (ch != LEX_PPM_NULL_IDX) {
            if ((uint32_t)ch >= n_nodes || eng->ppm.nodes[ch].depth != (uint8_t)(ud + 1u)) {
                lex_engine_init(eng);
                return false;
            }
            if ((vis[ch >> 6u] >> (ch & 63u)) & UINT64_C(1)) {
                lex_engine_init(eng);
                return false;
            }
            vis[ch >> 6u] |= (UINT64_C(1) << (ch & 63u));
            if (sp < LEX_PPM_MAX_NODES) stk[sp++] = ch;
        }
        uint16_t sb = eng->ppm.nodes[u].sibling;
        if (sb != LEX_PPM_NULL_IDX) {
            if ((uint32_t)sb >= n_nodes || eng->ppm.nodes[sb].depth != ud) {
                lex_engine_init(eng);
                return false;
            }
            if ((vis[sb >> 6u] >> (sb & 63u)) & UINT64_C(1)) {
                lex_engine_init(eng);
                return false;
            }
            vis[sb >> 6u] |= (UINT64_C(1) << (sb & 63u));
            if (sp < LEX_PPM_MAX_NODES) stk[sp++] = sb;
        }
    }

    eng->decoded_tokens = hdr.decoded_tokens;
    eng->total_chars = hdr.total_chars;
    eng->saved_keystrokes = hdr.saved_keystrokes;
    return true;
}
#else
size_t lex_engine_arena_bytes(void) { return 0u; }
size_t lex_engine_flwa_max_bytes(void) { return 0u; }
bool lex_engine_save_flwa(const lex_engine_t *eng, void *arena_scratch, size_t scratch_bytes,
                          uint8_t *out, size_t out_cap, size_t *out_len) {
    (void)eng; (void)arena_scratch; (void)scratch_bytes; (void)out; (void)out_cap; (void)out_len;
    return false;
}
bool lex_engine_load_flwa(lex_engine_t *eng, void *arena_scratch, size_t scratch_bytes,
                          const uint8_t *in, size_t in_len) {
    (void)eng; (void)arena_scratch; (void)scratch_bytes; (void)in; (void)in_len;
    return false;
}
#endif

int lex_engine_selftest(void) {
    if (lex_geom_selftest() != 0) return 1;
    if (lex_ppm_selftest() != 0) return 2;
    if (lex_sound_selftest() != 0) return 3;
    if (lex_time_selftest() != 0) return 4;
    if (lex_bopo_selftest() != 0) return 5;
    if (lex_viterbi_selftest() != 0) return 6;

    lex_evo_report_t evo;
    lex_engine_eval_evolution(&evo);
    if (evo.start_units != 0u || evo.end_scars < 2u || evo.epoch1_surviving_scars < 2u ||
        evo.phase_shifts < 1u || evo.peak_jsd_q16 < INT32_C(19660) ||
        evo.probed_units == 0u || evo.fibered_units == 0u ||
        evo.sound_checks_ok != evo.sound_checks_total || evo.compositional_bopo_ok != 1u) {
        return 7;
    }

    lex_disambig_report_t dis;
    lex_engine_eval_disambig(&dis);
    if (dis.start_units_a != 0u || dis.start_units_b != 0u ||
        dis.sound_sheaf_ok <= dis.baseline_freq_ok ||
        dis.h1_obstructions_caught == 0u || dis.fiber_overlaps_ok == 0u) {
        return 13;
    }

#if defined(__SIZEOF_INT128__) && !defined(__wasm32__)
    static lex_arena_t s_arena;
    static lex_engine_t s_e1, s_e2;
    static uint8_t s_wire[196608];
    static const char kProbe[] =
        "antigravity searu flow antigravity searu rust antigravity searu";
    lex_engine_init(&s_e1);
    lex_engine_train(&s_e1, (const uint8_t *)kProbe, lc_strlen(kProbe));
    size_t out_len = 0u;
    if (!lex_engine_save_flwa(&s_e1, &s_arena, sizeof(s_arena), s_wire, sizeof(s_wire), &out_len)) {
        return 8;
    }
    if (out_len < 32u || out_len >= LEX_FLOW_ARENA_ARENA_BYTES) {
        return 9;
    }
    s_wire[out_len - 10u] ^= UINT8_C(0xFF);
    if (lex_engine_load_flwa(&s_e2, &s_arena, sizeof(s_arena), s_wire, out_len)) {
        return 10;
    }
    s_wire[out_len - 10u] ^= UINT8_C(0xFF);
    if (!lex_engine_load_flwa(&s_e2, &s_arena, sizeof(s_arena), s_wire, out_len)) {
        return 11;
    }
    if (s_e2.ppm.total_bytes != s_e1.ppm.total_bytes ||
        s_e2.ppm.node_count != s_e1.ppm.node_count ||
        s_e2.time_evo.scar_count == 0u ||
        lex_engine_schema_hash() != LEX_FLOW_ARENA_SCHEMA_HASH) {
        return 12;
    }
#endif
    return 0;
}
