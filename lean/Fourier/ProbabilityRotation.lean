import Fourier.ProbabilityTape
import Fourier.SynthesisRates

/-!
# A compiled coherent integer-probability rotation

The word generator uses a calibrated one-qubit synthesis routine. Boolean
arithmetic, public constants, sign decisions, roundoff, clean workspace
and the operator error of both directions are all discharged here.
-/

namespace Fourier.CliffordT.Probability
open Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Rotation Synthesis Hybrid

variable {n k j b m : ℕ} (K : Routine) (p : Program n k) (enable : Fin (n+k))
    (A B : Word (2*j) (n+k))

/-- Use precision b for the angle and s for each controlled increment. -/
def compile (b s : ℕ) : Circuit (n+tapeSize k j b+1) :=
  let q := tape p enable A B b
  K.compiled q.program q.digits s

noncomputable def goal (b : ℕ) : Unitary (n+tapeSize k j b+1) :=
  let q := tape p enable A B b
  ideal q.program q.digits (weights b) (physical p enable A B)

theorem target_coefficients {a d : ℕ} (h : a < d) :
    Real.cos (target a d) = Real.sqrt ((a:ℝ)/d) ∧
    Real.sin (target a d) = Real.sqrt (((d-a:ℕ):ℝ)/d) := by
  have hp : 0 < (d:ℝ) := by exact_mod_cast (show 0 < d by omega)
  constructor
  · rw [Real.sqrt_div (by positivity),eq_div_iff (Real.sqrt_ne_zero'.mpr hp),mul_comm]
    exact target_cos h
  · rw [Real.sqrt_div (by positivity),eq_div_iff (Real.sqrt_ne_zero'.mpr hp),mul_comm]
    exact target_sin h

theorem gates (b s : ℕ) :
    (compile K p enable A B b s).length ≤
      30*(k + 2100*(j+b+1)^2) + (b+1)*(2*K.price s+2) := by
  let q := tape p enable A B b
  exact (K.length_le q.program q.digits s).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left _ (tape_bound _ _ _)) _)

/-- The actual physical word is exactly inactive on a disabled or invalid
ratio, independently of the quality of the public one-qubit words. -/
private theorem zero_bits {b : ℕ} {v : Bits b} (h : Compare.value v = 0) :
    v = fun _ => false := by
  induction b with
  | zero => funext i; exact Fin.elim0 i
  | succ b ih =>
    rw [value_last] at h
    have h0 := ih (v := v ∘ Fin.castSucc) (by omega)
    funext i
    cases i using Fin.lastCases with
    | cast j => exact congrFun h0 j
    | last =>
      cases e : v (Fin.last b)
      · rfl
      · rw [e,Bool.toNat_true,mul_one] at h
        have : 0 < (2:ℕ)^b := by positivity
        omega

/-- A single statement about the emitted word. The tolerance is a
full operator bound on a unitary extension. The requirement on a
clean input is only used to identify its desired slice and cleanup. -/
structure Guarantee {n m : ℕ} (gs : Circuit (n+m+1)) (U : Unitary (n+m+1))
    (θ : Bits n → ℝ) (skip : Bits n → Prop) (δ : ℝ) (P : ℕ) : Prop where
  applyTarget : ∀ x ψ, pair (fresh m x) (U ψ) = rot (θ x) (pair (fresh m x) ψ)
  inactive : ∀ x, skip x → ∀ ψ, pair (fresh m x) (eval gs ψ) = pair (fresh m x) ψ
  clean : ∀ ψ, Clean n m ψ → Clean n m (eval gs ψ) ∧ Clean n m (eval (reverse gs) ψ)
  price : gs.length ≤ P
  err : ‖op (eval gs) - op U‖ ≤ δ
  inv : ‖op (eval (reverse gs)) - op U.symm‖ ≤ δ

theorem Guarantee.slots {n m : ℕ} {gs : Circuit (n+m+1)} {U : Unitary (n+m+1)}
    {θ : Bits n → ℝ} {skip : Bits n → Prop} {δ : ℝ} {P : ℕ}
    (h : Guarantee (m := m) gs U θ skip δ P) :
    Implements (fun _ => P) (slot gs U) gs ∧ (slot gs U).tolerance ≤ δ ∧
    Implements (fun _ => P) (slot (reverse gs) U.symm) (reverse gs) ∧
    (slot (reverse gs) U.symm).tolerance ≤ δ :=
  ⟨slot_implements _ _ h.price,h.err,
    slot_implements _ _ (by rw [reverse_length]; exact h.price),h.inv⟩

private theorem assemble (q : Bundle n m (b+1)) (θ : Bits n → ℝ) (skip : Bits n → Prop)
    (s : ℕ) {P : ℕ} {δ : ℝ}
    (zero : ∀ x, skip x → q.number x = 0)
    (accuracy : ∀ x, |(q.number x:ℝ)*(Real.pi/2^(b+1)) - θ x| ≤ 3/(2*2^b))
    (price : (K.compiled q.program q.digits s).length ≤ P)
    (budget : ((b:ℝ)+1)*tol s + 3*tol b/2 ≤ δ) :
    Guarantee (m := m) (K.compiled q.program q.digits s)
      (ideal q.program q.digits (weights b) θ) θ skip δ P := by
  have ha : ∀ x, |(Compare.value (q.program.answer q.digits x):ℝ)*(Real.pi/2^(b+1)) -
      θ x| ≤ 3*tol b/2 := by
    intro x
    rw [show 3*tol b/2 = 3/(2*2^b) by unfold tol; ring]
    exact accuracy x
  have err := (K.full_error q.program q.digits s θ (by unfold tol; positivity) ha).trans budget
  refine ⟨ideal_clean _ _ _ _,?_,K.restores _ _ _,price,err,?_⟩
  · intro x hx ψ
    have z : q.program.answer q.digits x = fun _ => false := zero_bits (zero x hx)
    exact disabled q.program q.digits (K.library s b) x z ψ
  · rw [eval_reverse]
    exact Rotation.inverse_error _ _ err

def skip (x : Bits n) : Prop := p.values x enable = false ∨ read p B x ≤ read p A x

theorem inactive_index (b : ℕ) (x : Bits n) (h : skip p enable A B x) :
    (tape p enable A B b).number x = 0 := by
  rw [tape_correct]
  rcases h with h|h
  · simp [Cordic.spec,resolved,h]
  · simp [Cordic.spec,resolved,h.not_gt]

theorem complete (b s : ℕ) :
    Guarantee (m := tapeSize k j b) (compile K p enable A B b s) (goal p enable A B b)
      (physical p enable A B) (skip p enable A B) (((b:ℝ)+1)*tol s + 3*tol b/2)
      (30*(k + 2100*(j+b+1)^2) + (b+1)*(2*K.price s+2)) :=
  assemble K (tape p enable A B b) (physical p enable A B) (skip p enable A B) s
    (inactive_index p enable A B b) (tape_accuracy p enable A B b)
    (gates K p enable A B b s) le_rfl

/-- Use this specialization to fit a complete rotation into one dyadic
hybrid slot. The size of the earlier tape is charged in full. -/
theorem slot_bound (t : ℕ) :
    let b := angleBits t
    Guarantee (m := tapeSize k j b) (compile K p enable A B b (incrementBits t b))
      (goal p enable A B b) (physical p enable A B) (skip p enable A B) (tol t)
      (30*(k + 2100*(j+b+1)^2) + K.slotCoefficient*(t+1)^5) := by
  let b := angleBits t
  let q := tape p enable A B b
  have h := (K.standalone_length t q.program q.digits).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left 30 (tape_bound k j b)) _)
  have budget : ((b:ℝ)+1)*tol (incrementBits t b) + 3*tol b/2 ≤ tol t :=
    (add_le_add (increment_total _ _) (angle_total t)).trans_eq (by ring)
  exact assemble K q (physical p enable A B) (skip p enable A B) (incrementBits t b)
    (inactive_index p enable A B b) (tape_accuracy p enable A B b) h budget

end Fourier.CliffordT.Probability
