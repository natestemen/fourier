import Fourier.ProbabilityRotation
import Fourier.OrthogonalForm
import Fourier.CircuitImage

/-!
# Controlled Young reflection on the order of two boxes

Use the positive content gap d of the unordered pair. The last wire
records whether the higher-content box comes first. A controlled phase
followed by the probability rotation with numerator 1 and denominator
d² gives the signed reflection. Its inverse is the literal adjoint.
The entire probability tape is restored. When d = 1 the order bit
cannot change and the required phase is exact.
-/

namespace Fourier.Staircase.Switch
open CliffordT CliffordT.Rotation CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Synthesis

variable {n m k j : ℕ}

/-- Enable the sign on the reversed order, without a phase ancilla. -/
def sign (i : Fin m) : Circuit (m+1) :=
  [.h (Fin.last m), .cx i.castSucc (Fin.last m) (Fin.castSucc_lt_last i).ne, .h (Fin.last m)]

theorem sign_pair (i : Fin m) (w : Bits m) (ψ : State (m+1)) (b : Bits 1) :
    pair w (eval (sign i) ψ) b =
      if w i && b 0 then -pair w ψ b else pair w ψ b := by
  simp only [sign,pair_apply,eval_cons,eval_nil,Gate.h_apply,Gate.cx_apply,
    controlledFlip,join_last,join_old,join_flip]
  cases hi : w i <;> cases hb : b 0 <;>
    simp only [hb,Bool.false_and,Bool.true_and,Bool.false_eq_true,if_true,if_false,
      join_last,join_flip,flip_self,Bool.not_true,Bool.not_false,CliffordT.flip_flip] <;>
    first | linear_combination (2 * ψ (join w b)) * halfRoot_sq
          | linear_combination (-2 * ψ (join w b)) * halfRoot_sq

theorem sign_clean {ψ : State (n+m+1)} (i : Fin (n+m)) (h : Clean n m ψ) :
    Clean n m (eval (sign i) ψ) := by
  intro w hw
  ext b
  rw [sign_pair,h w hw]
  simp

variable (K : Routine) (i : Fin n) (p : Program n k)
    (A B : Word (2*j) (n+k)) (t : ℕ)

def gates (K : Routine) (k j t : ℕ) :=
  3 + (30*(k + 2100*(j + angleBits t + 1)^2) + K.slotCoefficient*(t+1)^5)

def word : Circuit (n+tapeSize k j (angleBits t)+1) :=
  sign (i.castAdd _) ++
    Probability.compile K p (i.castAdd k) A B (angleBits t) (incrementBits t (angleBits t))

noncomputable def ideal : Unitary (n+tapeSize k j (angleBits t)+1) :=
  (eval (sign (i.castAdd _))).trans (Probability.goal p (i.castAdd k) A B (angleBits t))

theorem length : (word K i p A B t).length ≤ gates K k j t := by
  rw [word,List.length_append]
  exact Nat.add_le_add_left (Probability.slot_bound K p (i.castAdd k) A B t).price 3

private theorem precede_clean {ψ : State (n+m+1)} (h : Clean n m ψ)
    (g : Circuit (n+m+1)) (c : ∀ η, Clean n m η → Clean n m (eval g η) ∧
      Clean n m (eval (CliffordT.reverse g) η)) :
    Clean n m (eval (sign (i.castAdd m) ++ g) ψ) := by
  rw [eval_append]
  exact (c _ (sign_clean _ h)).1

private theorem clean_of_guarantee {g : Circuit (n+m+1)} {U θ inactive δ L}
    (e : Probability.Guarantee (m := m) g U θ inactive δ L)
    {ψ : State (n+m+1)} (h : Clean n m ψ) :
    Clean n m (eval (sign (i.castAdd m) ++ g) ψ) :=
  precede_clean i h g e.clean

theorem clean {ψ : State (n+tapeSize k j (angleBits t)+1)} (h : Clean n (tapeSize k j (angleBits t)) ψ) :
    Clean n (tapeSize k j (angleBits t)) (eval (word K i p A B t) ψ) := by
  have f := clean_of_guarantee i (Probability.slot_bound K p (i.castAdd k) A B t) h
  exact f

private theorem precede_error {d : ℕ} (g f : Circuit d) (U : Unitary d) (δ : ℝ)
    (h : ‖op (eval g) - op U‖ ≤ δ) (ψ : State d) :
    dist (eval (f ++ g) ψ) (((eval f).trans U) ψ) ≤ δ * ‖ψ‖ := by
  have e := ContinuousLinearMap.le_of_opNorm_le _ h (eval f ψ)
  rw [LinearIsometryEquiv.norm_map] at e
  rw [dist_eq_norm_sub,eval_append]
  exact e

private theorem error_of_guarantee {g : Circuit (n+m+1)} {U θ inactive δ L}
    (e : Probability.Guarantee (m := m) g U θ inactive δ L)
    (ψ : State (n+m+1)) :
    dist (eval (sign (i.castAdd m) ++ g) ψ) (((eval (sign (i.castAdd m))).trans U) ψ)
      ≤ δ * ‖ψ‖ := precede_error g _ U δ e.err ψ

def Close {d : ℕ} (g : Circuit d) (U : Unitary d) (δ : ℝ) : Prop :=
  ∀ ψ, dist (eval g ψ) (U ψ) ≤ δ * ‖ψ‖

private theorem close_of_guarantee {g : Circuit (n+m+1)} {U θ inactive δ L}
    (e : Probability.Guarantee (m := m) g U θ inactive δ L) :
    Close (sign (i.castAdd m) ++ g) ((eval (sign (i.castAdd m))).trans U) δ :=
  error_of_guarantee i e

theorem close : Close (word K i p A B t) (ideal i p A B t) (tol t) := by
  exact close_of_guarantee i (Probability.slot_bound K p (i.castAdd k) A B t)

theorem error (ψ : State (n+tapeSize k j (angleBits t)+1)) :
    dist (eval (word K i p A B t) ψ) (ideal i p A B t ψ) ≤ tol t * ‖ψ‖ := by
  exact close K i p A B t ψ

noncomputable def slot {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (L : E →ₗᵢ[ℂ] State (n+tapeSize k j (angleBits t)+1)) :
    Slot L ((ideal i p A B t).toLinearIsometry.comp L) where
  word := word K i p A B t
  error := tol t
  nonneg := tol_nonneg _
  clean x := by simpa only [L.norm_map] using error K i p A B t (L x)

private theorem input_bit (x : Bits n) : p.values x (i.castAdd k) = x i := by
  induction p with
  | nil => rfl
  | @snoc k p op ih =>
    change (p.snoc op).values x (i.castAdd k).castSucc = _
    rw [Program.values_old,ih]

private theorem cosine {d : ℕ} (hd : 0 < d) :
    Real.cos (desired true 1 (d^2)) = (d : ℝ)⁻¹ ∧
    Real.sin (desired true 1 (d^2)) = Fourier.Word.mix d := by
  by_cases eq : d = 1
  · subst d
    norm_num [desired, Fourier.Word.mix]
  have lt : 1 < d^2 := by nlinarith [show 2 ≤ d by omega]
  obtain ⟨c,s⟩ := Probability.target_coefficients lt
  simp only [desired,if_true,if_pos lt,c,s,Nat.cast_sub lt.le,Nat.cast_one,Nat.cast_pow]
  constructor
  · rw [Real.sqrt_div (by norm_num),Real.sqrt_one,Real.sqrt_sq (by positivity),one_div]
  · unfold Fourier.Word.mix
    congr 1
    rw [sub_div,div_self (by positivity),one_div,inv_pow]

set_option maxHeartbeats 800000 in
/-- The signed generator row on the clean order qubit. This holds for
an arbitrary physical vector, including coherent sums across gaps. -/
theorem row (K : Routine) (x : Bits n) {d : ℕ} (hd : 0 < d)
    (ha : read p A x = 1) (hb : read p B x = d^2)
    (ψ : State (n+tapeSize k j (angleBits t)+1)) (b : Bits 1) :
    let w := fresh (tapeSize k j (angleBits t)) x
    pair w (ideal i p A B t ψ) b = if x i then
      ((if b 0 then -((d : ℝ)⁻¹) else (d : ℝ)⁻¹ : ℝ) : ℂ) * pair w ψ b +
      (Fourier.Word.mix d : ℂ) * pair w ψ (CliffordT.flip 0 b) else pair w ψ b := by
  let w := fresh (tapeSize k j (angleBits t)) x
  have h : fresh (tapeSize k j (angleBits t)) x (i.castAdd (tapeSize k j (angleBits t))) = x i := by simp [fresh]
  change pair w (Probability.goal p (i.castAdd k) A B (angleBits t)
      (eval (sign (i.castAdd (tapeSize k j (angleBits t)))) ψ)) b = _
  rw [(Probability.slot_bound K p (i.castAdd k) A B t).applyTarget x,rot_row,
    sign_pair,sign_pair,h,flip_self,physical,input_bit,ha,hb]
  cases hi : x i
  · simp [desired]
  · rw [(cosine hd).1,(cosine hd).2]
    cases b 0 <;> simp

/-- A blocked exchange or a disabled switch is exactly diagonal in the
physical circuit, even if the public rotation library is approximate. -/
theorem forced (x : Bits n) (skip : x i = false ∨ read p B x ≤ read p A x)
    (ψ : State (n+tapeSize k j (angleBits t)+1)) (b : Bits 1) :
    let w := fresh (tapeSize k j (angleBits t)) x
    pair w (eval (word K i p A B t) ψ) b =
      if x i && b 0 then -pair w ψ b else pair w ψ b := by
  have off : Probability.skip p (i.castAdd k) A B x := by
    rwa [Probability.skip,input_bit]
  dsimp only
  rw [word,eval_append,(Probability.slot_bound K p (i.castAdd k) A B t).inactive x off,sign_pair]
  simp [fresh]

end Fourier.Staircase.Switch
