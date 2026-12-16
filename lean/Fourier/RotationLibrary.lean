import Fourier.DyadicTargets
import Fourier.RotationSlot

/-!
# Uniform public words for a computed rotation

The executable part takes just the finite-input synthesis function and
its calibration. It constructs every angle matrix by integer arithmetic,
with a two-gate shortcut on the high bit. The correctness argument
plugs a `Routine` into this generator once for all widths and precisions.
-/

namespace Fourier.CliffordT.Synthesis
open Rotation Boolean

/-- The parameter s is the number of accuracy bits for the controlled
increment. The projective half word receives one extra bit. -/
def generate (emit : ℕ → ℚ × ℚ → Circuit 1) (c : Calibration)
    (s b : ℕ) (i : Fin (b+1)) : Circuit 1 :=
  if i.val = b then [.phase 0 .z,.h 0] else
    emit (c.requested s) (Target.input (b-i.val) (c.inputBits (c.requested s)))

namespace Routine

variable (K : Routine)

/-- The coefficient also pays for constant-size exact shortcuts, even
at s = 0 and b = 0. -/
def factor := max 2 K.cal.coefficient

def price (s : ℕ) := K.factor * (s+1)^4

def library := generate K.emit K.cal

/-- A disabled increment has an empty word. A negative angle uses
the adjoint of the same positive word, with no new synthesis call. -/
def signed (s b : ℕ) (i : Fin (b+1)) (enabled negative : Bool) : Circuit 1 :=
  if enabled then
    if negative then reverse (K.library s b i) else K.library s b i
  else []

theorem factor_ge : 2 ≤ K.factor := le_max_left _ _

theorem price_ge (s : ℕ) : 2 ≤ K.price s :=
  K.factor_ge.trans (Nat.le_mul_of_pos_right _ (by positivity))

variable {n k b : ℕ}

theorem library_ok (s : ℕ) (i : Fin (b+1)) :
    Certified (K.library s b i) (weights b i) (tol s / 2) (K.price s) := by
  rw [library,generate]
  split
  · next hi =>
      have he : i = Fin.last b := Fin.ext hi
      rw [he]
      obtain ⟨z,hz,h⟩ := (top_certified b).approx
      have hp : 0 ≤ tol s / 2 := by unfold tol; positivity
      exact ⟨K.price_ge s,hp,z,hz,h.trans hp⟩
  · have c := K.certified s _ _ (Target.near_bit i _)
    exact ⟨c.cost.trans (Nat.mul_le_mul_right _ (le_max_right _ _)),c.nonneg,c.approx⟩

theorem signed_ok (s : ℕ) (i : Fin (b+1)) (enabled negative : Bool) :
    Certified (K.signed s b i enabled negative)
      (if enabled then if negative then -weights b i else weights b i else 0)
      (tol s / 2) (K.price s) := by
  cases enabled
  · obtain ⟨z,hz,h⟩ := exact_zero.approx
    have hp : 0 ≤ tol s / 2 := by unfold tol; positivity
    exact ⟨Nat.zero_le _,hp,z,hz,h.trans hp⟩
  · cases negative
    · exact K.library_ok s i
    · exact (K.library_ok s i).inverse

/-- The public input matrix uses a number of fractional bits linear
in the adjusted accuracy and the width of the angle. -/
theorem denominator (s : ℕ) (i : Fin (b+1)) :
    2 * Target.scale (b-i.val) (K.cal.inputBits (K.cal.requested s)) ≤
      2^(b + 2*(K.cal.inputFactor*(K.cal.cutoff+2)*(s+1)) + 1) := by
  rw [Target.scale_eq]
  apply Nat.pow_le_pow_right (by decide)
  have := K.cal.input_bound s
  omega

variable (p : Program n k) (o : Fin (b+1) → Fin (n+k))

def compiled (s : ℕ) : Circuit (n+k+1) := circuit p o (K.library s b)

/-- The gate count includes arithmetic, all CNOTs, inverse public words,
and the entire reversal of the arithmetic tape. -/
theorem length_le (s : ℕ) :
    (K.compiled p o s).length ≤ 30*k + (b+1)*(2*K.price s+2) := by
  simpa [compiled] using circuit_cost p o (K.library s b) (K.library_ok s)

theorem restores (s : ℕ) (ψ : State (n+k+1)) (h : Clean n k ψ) :
    Clean n k (eval (K.compiled p o s) ψ) ∧
    Clean n k (eval (reverse (K.compiled p o s)) ψ) :=
  ⟨cleanup _ _ _ _ h,reverse_cleanup _ _ _ _ h⟩

/-- The arithmetic need not be an approximation to anything to obtain
the full-space synthesis bound against its own encoded rotation. -/
theorem error (s : ℕ) :
    ‖op (eval (K.compiled p o s)) - op (encoded p o (weights b))‖ ≤
      ((b:ℝ)+1)*tol s := by
  refine (synthesis_error p o (K.library s b) (K.library_ok s)).trans_eq ?_
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    Nat.cast_add,Nat.cast_one]
  ring

/-- Combining the integer arithmetic error with the physical word
error costs one synthesis tolerance per bit. -/
theorem full_error (s : ℕ) (θ : Bits n → ℝ) {δ : ℝ} (hp : 0 ≤ δ)
    (ha : ∀ x, |(Compare.value (p.answer o x) : ℝ) * (Real.pi / 2^(b+1)) - θ x| ≤ δ) :
    ‖op (eval (K.compiled p o s)) - op (ideal p o (weights b) θ)‖ ≤
      ((b:ℝ)+1)*tol s + δ := by
  refine (norm_sub_le_norm_sub_add_norm_sub _ (op (encoded p o (weights b))) _).trans
    (add_le_add (K.error p o s) (arithmetic_error _ _ _ _ hp ?_))
  intro x
  rw [decode_dyadic]
  exact ha x

end Routine
end Fourier.CliffordT.Synthesis
