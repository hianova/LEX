; ============================================================================
; LEX — Formal Mathematical Invariants (QF_LIA, Z3)
; Constants calibrated strictly against actual C17 & FLOW FIR implementation:
;   - FLOW FIR scale = 364, slip(19.05mm, 0) = 132096 (~2.016 bits), cap = 655360 (10.0 bits)
;   - OOV fallback penalty = 753664 (11.5 bits in lex_viterbi.c)
;   - Daqian Bopomofo prune threshold = 200000 (3.05 bits in lex_bopomofo.c), base <= 360448 (5.5 bits)
; Expectation: 1 sat (anti-vacuity witness) followed by 6 unsat (no counterexample).
; ============================================================================
(set-logic QF_LIA)

; ----------------------------------------------------------------------------
; Check 1 [expect: sat] — Anti-Vacuity Witness (Exact C Constants):
; Adjacent 19.05mm key-slip (132096 Q16) + typical LM prior (180224 Q16 = 2.75b)
; strictly beats RAW OOV penalty (753664 Q16 = 11.50b).
; ----------------------------------------------------------------------------
(push)
(declare-const lm_bits Int)
(declare-const slip_bits Int)
(declare-const oov_bits Int)
(declare-const total_bits Int)
(assert (= lm_bits 180224))      ; 2.75 bits in Q16
(assert (= slip_bits 132096))    ; exact lex_flow_slip_eval(1248461, 0)
(assert (= total_bits (+ lm_bits slip_bits)))
(assert (= oov_bits 753664))     ; 11.50 bits in lex_viterbi.c
(assert (< total_bits oov_bits))
(assert (>= total_bits 0))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 2 [expect: unsat] — Gaussian Key-Slip Monotonicity & Saturation Bounds:
; Exact FLOW FIR formula: raw = div(d2_q16 * 364, 65536), clamped to [65536, 655360]
; for distinct keys over full keyboard range d2_q16 in [0, 100000000].
; Proves d1 <= d2 => slip1 <= slip2 AND 65536 <= slip <= 655360.
; ----------------------------------------------------------------------------
(push)
(declare-const d1 Int)
(declare-const d2 Int)
(declare-const raw1 Int)
(declare-const raw2 Int)
(declare-const slip1 Int)
(declare-const slip2 Int)
(assert (>= d1 0))
(assert (>= d2 d1))
(assert (<= d2 100000000))
(assert (= raw1 (div (* d1 364) 65536)))
(assert (= raw2 (div (* d2 364) 65536)))
(assert (= slip1 (ite (< raw1 65536) 65536 (ite (> raw1 655360) 655360 raw1))))
(assert (= slip2 (ite (< raw2 65536) 65536 (ite (> raw2 655360) 655360 raw2))))
(assert (or (> slip1 slip2)
            (< slip1 65536) (> slip1 655360)
            (< slip2 65536) (> slip2 655360)))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 3 [expect: unsat] — Non-Negative Information Content & Capped BPC Bound:
; Any 8-byte window whose per-symbol Shannon bits (from quantized PPM ratio
; clamped cleanly to [0, 655360]) satisfy 0 <= b_i <= 655360 keeps online
; BPC = div(sum_bits, 8) strictly inside [0, 655360].
; ----------------------------------------------------------------------------
(push)
(declare-const b0 Int) (declare-const b1 Int) (declare-const b2 Int) (declare-const b3 Int)
(declare-const b4 Int) (declare-const b5 Int) (declare-const b6 Int) (declare-const b7 Int)
(declare-const bpc_q16 Int)
(assert (and (>= b0 0) (<= b0 655360)))
(assert (and (>= b1 0) (<= b1 655360)))
(assert (and (>= b2 0) (<= b2 655360)))
(assert (and (>= b3 0) (<= b3 655360)))
(assert (and (>= b4 0) (<= b4 655360)))
(assert (and (>= b5 0) (<= b5 655360)))
(assert (and (>= b6 0) (<= b6 655360)))
(assert (and (>= b7 0) (<= b7 655360)))
(assert (= bpc_q16 (div (+ b0 b1 b2 b3 b4 b5 b6 b7) 8)))
(assert (or (< bpc_q16 0) (> bpc_q16 655360)))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 4 [expect: unsat] — Zero-Switch Bopomofo Dominance over Raw OOV:
; Valid Bopomofo entry (lm_bits <= 360448 [5.5 bits], edit_bits <= 200000 [lex_bopomofo.c prune])
; always has strictly lower MAP cost than raw OOV fallback (753664 [11.5 bits in lex_viterbi.c]).
; ----------------------------------------------------------------------------
(push)
(declare-const bopo_lm Int)
(declare-const bopo_edit Int)
(declare-const bopo_total Int)
(declare-const oov_penalty Int)
(assert (>= bopo_lm 65536))
(assert (<= bopo_lm 360448))
(assert (>= bopo_edit 0))
(assert (<= bopo_edit 200000))
(assert (= bopo_total (+ bopo_lm bopo_edit)))
(assert (= oov_penalty 753664))
(assert (>= bopo_total oov_penalty))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 5 [expect: unsat] — Adaptive Hitbox Prior Clamping & Boundary Dominance:
; Matching `lex_geom_adaptive_tap` (`csrc/lex_geom_ring0.c`): negative LM priors clamp
; to 0 and slip costs stay in [0, 655360]. Whenever candidate A's clamped prior advantage
; strictly exceeds its geometric slip disadvantage against B, score(A) < score(B).
; ----------------------------------------------------------------------------
(push)
(declare-const raw_prior_A Int) (declare-const raw_prior_B Int)
(declare-const prior_A Int) (declare-const prior_B Int)
(declare-const slip_A Int) (declare-const slip_B Int)
(declare-const score_A Int) (declare-const score_B Int)
(assert (= prior_A (ite (< raw_prior_A 0) 0 raw_prior_A)))
(assert (= prior_B (ite (< raw_prior_B 0) 0 raw_prior_B)))
(assert (and (>= slip_A 0) (<= slip_A 655360)))
(assert (and (>= slip_B 0) (<= slip_B 655360)))
(assert (> (- prior_B prior_A) (- slip_A slip_B)))
(assert (= score_A (+ slip_A prior_A)))
(assert (= score_B (+ slip_B prior_B)))
(assert (or (< score_A 0) (< score_B 0) (>= score_A score_B)))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 6 [expect: unsat] — Keystroke Savings Ratio (KSR) Boundedness:
; Over a 256-keystroke window and arbitrary linear totals: 0 <= saved <= total
; guarantees both exact rational bounds 0 <= saved * 10000 <= total * 10000
; and floored basis points div(saved_256 * 10000, 256) in [0, 10000].
; ----------------------------------------------------------------------------
(push)
(declare-const saved Int) (declare-const total Int)
(declare-const saved_256 Int) (declare-const ksr_bps Int)
(assert (>= total 1))
(assert (and (>= saved 0) (<= saved total)))
(assert (and (>= saved_256 0) (<= saved_256 256)))
(assert (= ksr_bps (div (* saved_256 10000) 256)))
(assert (or (< (* saved 10000) 0)
            (> (* saved 10000) (* total 10000))
            (< ksr_bps 0)
            (> ksr_bps 10000)))
(check-sat)
(pop)

; ----------------------------------------------------------------------------
; Check 7 [expect: unsat] — Topic-Fiber Cech Sheaf H^1 Dominance Bound:
; Under lex_sound_eval_sheaf_cover (196608 Q16 penalty per H^1 obstruction),
; a globally glued section (h1_good = 0) strictly beats any obstructed section
; (h1_bad >= 1) whenever the obstructed candidate's frequency/PPM prior
; advantage satisfies 0 <= prior_adv < 196608.
; ----------------------------------------------------------------------------
(push)
(declare-const h1_good Int) (declare-const h1_bad Int)
(declare-const prior_good Int) (declare-const prior_bad Int)
(declare-const prior_adv Int)
(declare-const cost_good Int) (declare-const cost_bad Int)
(assert (= h1_good 0))
(assert (>= h1_bad 1))
(assert (>= prior_good 0))
(assert (>= prior_bad 0))
(assert (and (>= prior_adv 0) (< prior_adv 196608)))
(assert (<= (- prior_good prior_bad) prior_adv))
(assert (= cost_good (+ prior_good (* h1_good 196608))))
(assert (= cost_bad (+ prior_bad (* h1_bad 196608))))
(assert (or (< cost_good 0) (< cost_bad 0) (>= cost_good cost_bad)))
(check-sat)
(pop)
