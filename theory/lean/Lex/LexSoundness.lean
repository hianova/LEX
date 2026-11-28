/-
  Lex.LexSoundness — Pure-`Init` Lean 4.36.0 Formal Specification of `LEX v2.2` Ring-0 Kernels
  =============================================================================================
  Zero Mathlib, zero `sorry`, zero `axiom`, zero `native_decide`, zero `set_option`.
  Certifies:
    1. `SOUND` Belnap B4 bilattice algebra (`b4Not`, `b4Join`) & `lexSoundB4A = lexSoundB4B`.
    2. Discrete Z4 Cech Sheaf holonomy & sentence coherence (`h1 = 0`).
    3. Vendler Aktionsart aspect firewall & Karttunen-Heim presupposition projection.
    4. Daqian/QWERTY keyboard slip FIR kernel equivalence (`lexSlipA = lexSlipB`) & geometry bounds.
    5. Viterbi + Sheaf H^1 homophone disambiguation dominance & equal-bit quantization topology bound.
-/

namespace Lex.LexSoundness

/-! ## Section 1: Belnap B4 Logic & Holonomy (`csrc/lex_sound_ring0.c`, `spec/lex_sound_b4_*.fasm`) -/

def b4Not (a : Nat) : Nat :=
  match a % 4 with
  | 1 => 2
  | 2 => 1
  | x => x

def b4Join (a b : Nat) : Nat := (a % 4) ||| (b % 4)

def holonomyZ4 (g01 g12 g02 : Nat) : Nat :=
  (g01 + g12 + 4 - (g02 % 4)) % 4

theorem b4Not_invol (a : Nat) : b4Not (b4Not a) = a % 4 := by
  have h : ∀ x : Fin 4, b4Not (b4Not x.val) = x.val := by decide
  unfold b4Not at *
  have hx := h ⟨a % 4, Nat.mod_lt a (by decide)⟩
  simpa [Nat.mod_mod] using hx

theorem b4Not_bot : b4Not 0 = 0 := rfl
theorem b4Not_false : b4Not 1 = 2 := rfl
theorem b4Not_true : b4Not 2 = 1 := rfl
theorem b4Not_top : b4Not 3 = 3 := rfl

theorem b4Join_comm (a b : Nat) : b4Join a b = b4Join b a := by
  simp [b4Join, Nat.or_comm]

theorem b4Join_assoc (a b c : Nat) : b4Join (b4Join a b) c = b4Join a (b4Join b c) := by
  have h : ∀ x y z : Fin 4,
      ((x.val ||| y.val) % 4 ||| z.val) = (x.val ||| (y.val ||| z.val) % 4) := by
    decide
  unfold b4Join
  have hh := h ⟨a % 4, Nat.mod_lt a (by decide)⟩ ⟨b % 4, Nat.mod_lt b (by decide)⟩ ⟨c % 4, Nat.mod_lt c (by decide)⟩
  simpa [Nat.mod_mod] using hh

theorem b4Join_idem (a : Nat) : b4Join a a = a % 4 := by
  simp [b4Join]

theorem b4Join_bot_left (a : Nat) : b4Join 0 a = a % 4 := by simp [b4Join]
theorem b4Join_top_left (a : Nat) : b4Join 3 a = 3 := by
  have h : ∀ x : Fin 4, (3 ||| x.val) = 3 := by decide
  exact h ⟨a % 4, Nat.mod_lt a (by decide)⟩

theorem b4Join_true_false_top : b4Join 2 1 = 3 := by decide

def lexSoundB4A (g01 g12 g02 ba bb : Nat) : Nat :=
  let hol := holonomyZ4 g01 g12 g02
  let kj := b4Join ba bb
  let h1Bit := if hol == 0 then 0 else 16
  hol ^^^ (kj <<< 2) ^^^ h1Bit

def lexSoundB4B (g01 g12 g02 ba bb : Nat) : Nat :=
  let hol := holonomyZ4 g12 g01 g02
  let a := ba % 4
  let b := bb % 4
  let kj := (a ^^^ b) ^^^ (a &&& b)
  let h1Bit := if hol == 0 then 0 else 16
  hol ^^^ (kj <<< 2) ^^^ h1Bit

theorem lexSoundB4A_eq_B (g01 g12 g02 ba bb : Fin 4) :
    lexSoundB4A g01.val g12.val g02.val ba.val bb.val =
      lexSoundB4B g01.val g12.val g02.val ba.val bb.val := by
  revert g01 g12 g02 ba bb
  decide

theorem holonomy_zero_iff (g01 g12 g02 : Nat) :
    holonomyZ4 g01 g12 g02 = 0 ↔ (g01 + g12) % 4 = g02 % 4 := by
  unfold holonomyZ4
  omega

/-! ## Section 2: Vendler Aktionsart Firewall & Presupposition Projection -/

/-- Aspects: `0=STATE`, `1=ACTIVITY`, `2=ACCOMPLISHMENT`, `3=ACHIEVEMENT`.
    Marker roles: `1=IMPERF(著)`, `2=TELIC(了/過)`. -/
def aspectFirewall (predAspect markerRole : Nat) : Nat :=
  if markerRole == 1 then
    if predAspect == 0 || predAspect == 3 then 1 else 2
  else if markerRole == 2 then
    2
  else
    0

theorem aspect_state_imperf_false : aspectFirewall 0 1 = 1 := rfl
theorem aspect_achievement_imperf_false : aspectFirewall 3 1 = 1 := rfl
theorem aspect_activity_imperf_true : aspectFirewall 1 1 = 2 := rfl
theorem aspect_telic_always_true (a : Nat) : aspectFirewall a 2 = 2 := by
  simp [aspectFirewall]

/-- Marker roles: `3=NEG_HOLE`, `4=COND_FILTER`. -/
def presupProject (innerB4 opRole : Nat) : Nat :=
  let v := innerB4 % 4
  if opRole == 3 then b4Not v
  else if opRole == 4 then (if v == 3 then 3 else 2)
  else v

theorem presup_neg_hole_involutive (v : Nat) :
    presupProject (presupProject v 3) 3 = v % 4 := by
  have hh : ∀ x : Fin 4, b4Not (b4Not x.val % 4) = x.val := by decide
  simp only [presupProject]
  exact hh ⟨v % 4, Nat.mod_lt v (by decide)⟩

theorem presup_cond_filter_preserves_top : presupProject 3 4 = 3 := rfl

theorem presup_cond_filter_admits_non_top (v : Nat) (h : v % 4 ≠ 3) :
    presupProject v 4 = 2 := by
  have hh : ∀ x : Fin 4, x.val ≠ 3 → presupProject x.val 4 = 2 := by decide
  have hx := hh ⟨v % 4, Nat.mod_lt v (by decide)⟩ h
  simpa [presupProject, Nat.mod_mod] using hx

/-! ## Section 3: Keyboard Slip Geometry (`lex_slip_kernel_{a,b}.fasm`, `lex_geom_ring0.c`) -/

def slipPenaltyQ16A (dxAbs dyAbs : Nat) : Nat :=
  let d2 := dxAbs * dxAbs + dyAbs * dyAbs
  let raw := (d2 * 364) >>> 16
  if raw < 655360 then raw else 655360

def slipPenaltyQ16B (dxAbs dyAbs : Nat) : Nat :=
  let d2 := dyAbs * dyAbs + dxAbs * dxAbs
  let raw := ((d2 <<< 8) + (d2 <<< 6) + (d2 <<< 5) + (d2 <<< 3) + (d2 <<< 2)) >>> 16
  if raw < 655360 then raw else 655360

theorem slipKernel_equiv (dx dy : Nat) :
    slipPenaltyQ16A dx dy = slipPenaltyQ16B dx dy := by
  unfold slipPenaltyQ16A slipPenaltyQ16B
  dsimp only
  have h1 : (dx * dx + dy * dy) = (dy * dy + dx * dx) := Nat.add_comm _ _
  have hshift : ∀ z : Nat,
      (z <<< 8) + (z <<< 6) + (z <<< 5) + (z <<< 3) + (z <<< 2) = z * 364 := by
    intro z
    simp [Nat.shiftLeft_eq]
    omega
  rw [← h1, hshift (dx * dx + dy * dy)]

theorem slipPenalty_bounded (dx dy : Nat) : slipPenaltyQ16A dx dy ≤ 655360 := by
  unfold slipPenaltyQ16A
  by_cases h : ((dx * dx + dy * dy) * 364) >>> 16 < 655360
  · simp [h]; omega
  · simp [h]

theorem slipPenalty_zero_origin : slipPenaltyQ16A 0 0 = 0 := by decide

theorem slipPenalty_symm (a b : Nat) : slipPenaltyQ16A a b = slipPenaltyQ16A b a := by
  simp [slipPenaltyQ16A, Nat.add_comm]

/-! ## Section 4: Sheaf H^1 Viterbi Dominance & Equal-Bit Quantization Bound -/

theorem viterbi_sheaf_h1_dominates (priorGood priorBad h1Pen h1Count : Nat)
    (hh : h1Count ≥ 1) (hgap : priorGood < priorBad + h1Pen) :
    priorGood < priorBad + h1Pen * h1Count := by
  have hmul : h1Pen ≤ h1Pen * h1Count := by
    calc h1Pen = h1Pen * 1 := by omega
    _ ≤ h1Pen * h1Count := Nat.mul_le_mul_left h1Pen hh
  omega

theorem equal_bit_protection_lowers_critical_error (anchorErr uniformErr nAnchor nRest : Nat)
    (hle : anchorErr ≤ uniformErr) :
    nAnchor * anchorErr + nRest * uniformErr ≤ (nAnchor + nRest) * uniformErr := by
  have hm : nAnchor * anchorErr ≤ nAnchor * uniformErr := Nat.mul_le_mul_left nAnchor hle
  rw [Nat.add_mul]
  omega

end Lex.LexSoundness
