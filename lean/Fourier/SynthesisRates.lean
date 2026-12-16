import Fourier.RotationLibrary
import Fourier.FiniteExterior

/-!
# Synthesis bills at the slot and exterior scales

There are two accounting conventions. A standalone computed rotation
can be asked to fit in one dyadic slot. The exterior walk instead
reserves a slot for each controlled public increment, independently
of the arithmetic error. Here both conventions are applied to the
literal words of the same single-wire generator.
-/

namespace Fourier.CliffordT.Synthesis
open Rotation Boolean Layout Hybrid FiniteExterior

/-- Public angle precision for a complete slot of radius 2⁻ᵗ. -/
def angleBits (t : ℕ) := t+2

/-- Divide the synthesis share between all active increments. -/
def incrementBits (t b : ℕ) := t + ceilLog (2*(b+1))

theorem increment_total (t b : ℕ) :
    ((b:ℝ)+1)*tol (incrementBits t b) ≤ tol t / 2 := by
  have h : 2 * ((b:ℝ)+1) ≤ 2 ^ ceilLog (2*(b+1)) := by
    exact_mod_cast ceilLog_cover (2*(b+1))
  rw [incrementBits,tol,tol,mul_one_div,div_div,pow_add,
    div_le_div_iff₀ (by positivity) (by positivity)]
  linarith only [mul_le_mul_of_nonneg_left h (by positivity : (0:ℝ) ≤ 2^t)]

theorem angle_total (t : ℕ) : 3*tol (angleBits t) / 2 ≤ tol t / 2 := by
  rw [angleBits,tol,tol,pow_add]
  have hp : (0:ℝ) < 2^t := by positivity
  field_simp
  norm_num

theorem increment_bits_le (t : ℕ) :
    incrementBits t (angleBits t) + 1 ≤ 7*(t+1) := by
  have h : ceilLog (2*(angleBits t+1)) ≤ 2*(angleBits t+1) :=
    ceilLog_le_iff.mpr (Nat.lt_two_pow_self).le
  unfold incrementBits angleBits at *
  omega

namespace Routine
variable (K : Routine) {n k b m : ℕ}

theorem increment_price (s : ℕ) : 2*K.price s+2 ≤ K.factor*(2*(s+1)^4+2) := by
  rw [price]
  have := K.factor_ge
  linarith

def slotCoefficient := 3*K.factor*(2*7^4+2)

/-- After k instructions of arithmetic, public synthesis adds a quintic
term in the slot bit count and no quantum scratch wires. -/
theorem standalone_length (t : ℕ) (p : Program n k)
    (o : Fin (angleBits t + 1) → Fin (n+k)) :
    (K.compiled p o (incrementBits t (angleBits t))).length ≤
      30*k + K.slotCoefficient * (t+1)^5 := by
  apply (K.length_le p o _).trans
  apply Nat.add_le_add_left
  have ha : angleBits t + 1 ≤ 3*(t+1) := by unfold angleBits; omega
  have hi := increment_bits_le t
  have hp : 0 < (t+1)^4 := by positivity
  apply (Nat.mul_le_mul ha (K.increment_price _)).trans
  calc
    _ ≤ 3*(t+1) * (K.factor*(2*(7*(t+1))^4+2*(t+1)^4)) := by
      gcongr
      exact Nat.le_mul_of_pos_right _ hp
    _ = _ := by unfold slotCoefficient; ring

theorem standalone_error (t : ℕ) (p : Program n k)
    (o : Fin (angleBits t + 1) → Fin (n+k)) (θ : Bits n → ℝ)
    (ha : ∀ x, |(Compare.value (p.answer o x) : ℝ) *
      (Real.pi / 2^(angleBits t+1)) - θ x| ≤ 3*tol (angleBits t)/2) :
    ‖op (eval (K.compiled p o (incrementBits t (angleBits t)))) -
      op (ideal p o (weights (angleBits t)) θ)‖ ≤ tol t := by
  apply (K.full_error p o _ θ (by unfold tol; positivity) ha).trans
  exact (add_le_add (increment_total _ _) (angle_total t)).trans_eq (by ring)

/-- A concrete implementation witness at the assigned hybrid slot
tolerance. The slot's specification acts correctly on every clean slice. -/
theorem standalone (t : ℕ) (p : Program n k)
    (o : Fin (angleBits t + 1) → Fin (n+k)) (θ : Bits n → ℝ)
    (ha : ∀ x, |(Compare.value (p.answer o x) : ℝ) *
      (Real.pi / 2^(angleBits t+1)) - θ x| ≤ 3*tol (angleBits t)/2) :
    let gs := K.compiled p o (incrementBits t (angleBits t))
    let U := ideal p o (weights (angleBits t)) θ
    let P := 30*k + K.slotCoefficient*(t+1)^5
    Implements (fun _ => P) (slot gs U) gs ∧ (slot gs U).tolerance ≤ tol t ∧
    Implements (fun _ => P) (slot (reverse gs) U.symm) (reverse gs) ∧
    (slot (reverse gs) U.symm).tolerance ≤ tol t := by
  have len := K.standalone_length t p o
  have err := K.standalone_error t p o θ ha
  refine ⟨slot_implements _ _ len,err,slot_implements _ _ (by rw [reverse_length]; exact len),?_⟩
  change ‖op (eval (reverse (K.compiled p o _))) - op (ideal p o _ θ).symm‖ ≤ _
  rw [eval_reverse]
  exact Rotation.inverse_error _ _ err

end Routine

/-- One physical controlled increment placed on an arbitrary control
wire of a register with m controls and the last wire as target. -/
structure Increment (m b : ℕ) where
  wire : Fin m
  digit : Fin (b+1)
  enabled : Bool
  negative : Bool

namespace Increment
variable {m b : ℕ} (K : Routine) (s : ℕ) (u : Increment m b)

def word : Circuit (m+1) :=
  controlled u.wire (K.signed s b u.digit u.enabled u.negative)

noncomputable def halfAngle :=
  if u.enabled then if u.negative then -weights b u.digit else weights b u.digit else 0

noncomputable def goal : Unitary (m+1) :=
  direct fun w => rot (if w u.wire then u.halfAngle else 0)

noncomputable def step : Step (State (m+1)) := slot (u.word K s) u.goal

theorem cost : (u.word K s).length ≤ K.factor * (2*(s+1)^4+2) := by
  rw [word,controlled_length]
  have hh := (K.signed_ok s u.digit u.enabled u.negative).cost
  exact (Nat.add_le_add_right (Nat.mul_le_mul_left 2 hh) 2).trans (K.increment_price s)

theorem error : (u.step K s).tolerance ≤ tol s := by
  change ‖op (eval (u.word K s)) - op u.goal‖ ≤ _
  apply block_error _ _ (tol_nonneg _)
  intro w ψ
  rw [word,pair_controlled,goal,pair_direct]
  cases he : w u.wire
  · simp only [Bool.false_eq_true,if_false,branch_off,rot_zero,dist_self]
    exact mul_nonneg (tol_nonneg _) (norm_nonneg _)
  · have h := (K.signed_ok s u.digit u.enabled u.negative).error (pair w ψ)
    rw [mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0)] at h
    exact h

theorem realizes (us : List (Increment m b)) :
    Realizes (fun _ => K.factor*(2*(s+1)^4+2)) (us.map (step K s)) (us.map (word K s)) := by
  induction us with
  | nil => exact .nil
  | cons u us ih => exact .cons (slot_implements _ _ (u.cost K s)) ih

theorem exterior {a : Plan} (us : List (Increment m a.b)) (cap : us.length ≤ a.S) :
    let ss := us.map (step K a.s)
    let ws := us.map (word K a.s)
    ss.length ≤ a.S ∧ (∀ u ∈ ss, u.tolerance ≤ a.δ) ∧
    ws.flatten.length ≤ K.factor*a.synthGates ∧
    ws.flatten.length ≤ K.factor*(10^9*a.K*a.D^7) ∧ budget ss ≤ tol a.r / 2 ∧
    ∀ ψ, eval ws.flatten ψ = run ss ψ := by
  let ss := us.map (step K a.s)
  have len : ss.length ≤ a.S := by simpa [ss] using cap
  have he : ∀ z ∈ ss, z.tolerance ≤ a.δ := by
    intro z hz
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hz
    exact v.error K a.s
  have hs := realizes K a.s us
  have gates : (us.map (word K a.s)).flatten.length ≤ K.factor*a.synthGates := by
    refine hs.price_le.trans ?_
    change Fourier.cost (fun _ => _) ss ≤ _
    rw [Fourier.cost,List.map_const',List.sum_replicate,nsmul_eq_mul]
    apply (Nat.mul_le_mul_right _ len).trans
    unfold Plan.synthGates
    exact le_of_eq (by ring)
  exact ⟨len,he,gates,gates.trans (Nat.mul_le_mul_left _ a.synth_bound),
    (budget_le_of_tolerances he).trans ((mul_le_mul_of_nonneg_right (by exact_mod_cast len)
      (tol_nonneg _)).trans a.synthesis),hs.eval_eq⟩

end Increment
end Fourier.CliffordT.Synthesis
