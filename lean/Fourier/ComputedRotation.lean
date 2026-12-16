import Fourier.BitRotations
import Fourier.BooleanOracle

/-!
# Clean Clifford+T circuits for computed rotations

Compute the angle bits once on a Boolean tape. Use their wire indices
directly as controls of public increments, then reverse the whole
arithmetic word. No copy of the angle or table of data-dependent
rotations is needed. The only synthesis input is a certificate for
each *one-qubit* half word. Every step of the controlled decomposition
and its effect on the target is derived here.
-/

namespace Fourier.CliffordT.Rotation

open Boolean Reversible

variable {n k r m : ℕ}

/-- Appending k zero scratch bits. The target qubit is a separate wire. -/
def fresh (k : ℕ) (x : Bits n) : Bits (n+k) := fun j =>
  if h : j.val < n then x ⟨j.val,h⟩ else false

def data (w : Bits (n+k)) : Bits n := fun i => w (i.castAdd k)

@[simp] theorem data_fresh (x : Bits n) : data (fresh k x) = x := by
  funext i
  simp [data,fresh]

variable (p : Program n k) (o : Fin r → Fin (n+k)) (V : Fin r → Circuit 1)

/-- A prefix permutation on the controls and arithmetic tape. -/
def opened (w : Bits (n+k)) : Bits (n+k) := execute (p.compute le_rfl) w

theorem opened_fresh (x : Bits n) : opened p (fresh k x) = p.values x := by
  have h := p.compute_correct (N := n+k) le_rfl x (fresh k x)
    (by intro i; simp [fresh]) (by intro i hi _; simp [fresh,hi.not_gt])
  exact funext h.1

def prepare : Circuit (n+k+1) :=
  place Fin.castSuccEmb (lower (p.compute le_rfl))

/-- Chronological circuit on n data wires, k tape wires and one target. -/
def circuit : Circuit (n+k+1) :=
  prepare p ++ controls o V ++ reverse (prepare p)

theorem prepare_length : (prepare p).length = p.cost := by
  rw [prepare,place_length,← bill_eq_length,Program.compute_bill]

theorem circuit_length :
    (circuit p o V).length = 2*p.cost + ∑ i, (2*(V i).length+2) := by
  rw [circuit,List.length_append,List.length_append,reverse_length,
    prepare_length,controls_length]
  omega

theorem circuit_cost {a η : Fin r → ℝ} {price : Fin r → ℕ}
    (ok : ∀ i, Certified (V i) (a i) (η i) (price i)) :
    (circuit p o V).length ≤ 30*k + ∑ i, (2*price i+2) := by
  rw [circuit,List.length_append,List.length_append,reverse_length,prepare_length]
  have := controls_cost o ok
  have := p.cost_le
  omega

noncomputable section

private theorem fill_prefix (v w : Bits m) (b : Bits 1) :
    fill Fin.castSuccEmb (join v b) w = join w b := by
  funext j
  cases j using Fin.lastCases with
  | last =>
    rw [fill_outside,join_last,join_last]
    rintro ⟨i,e⟩
    exact (Fin.castSucc_lt_last i).ne e
  | cast i =>
    rw [join_old]
    exact fill_apply _ _ _ i

theorem pair_prepare (w : Bits (n+k)) (ψ : State (n+k+1)) :
    pair (opened p w) (eval (prepare p) ψ) = pair w ψ := by
  ext b
  rw [pair_apply,prepare,eval_place]
  have rest : join (opened p w) b ∘ Fin.castSuccEmb = opened p w :=
    funext (join_old _ _)
  rw [rest,opened,eval_lower]
  change ψ (fill Fin.castSuccEmb (join _ b) w) = _
  rw [fill_prefix]
  rfl

theorem pair_unprepare (w : Bits (n+k)) (ψ : State (n+k+1)) :
    pair w (eval (reverse (prepare p)) ψ) = pair (opened p w) ψ := by
  rw [← pair_prepare p w,eval_reverse,LinearIsometryEquiv.apply_symm_apply]

/-- Exact physical action on all control sectors, even a dirty tape.
The operation never changes the data or final assignment of tape bits. -/
theorem pair_circuit (w : Bits (n+k)) (ψ : State (n+k+1)) :
    pair w (eval (circuit p o V) ψ) =
      action V (opened p w ∘ o) (pair w ψ) := by
  rw [circuit,eval_append,eval_append,pair_unprepare,pair_controls,pair_prepare]

theorem pair_clean (x : Bits n) (ψ : State (n+k+1)) :
    pair (fresh k x) (eval (circuit p o V) ψ) =
      action V (p.answer o x) (pair (fresh k x) ψ) := by
  rw [pair_circuit,opened_fresh]
  rfl

theorem disabled (x : Bits n) (zero : p.answer o x = fun _ => false)
    (ψ : State (n+k+1)) :
    pair (fresh k x) (eval (circuit p o V) ψ) = pair (fresh k x) ψ := by
  rw [pair_clean,zero,action_zero]

/-- Arbitrary coherent states supported on the clean subspace. -/
def Clean (n k : ℕ) (ψ : State (n+k+1)) : Prop :=
  ∀ w : Bits (n+k), fresh k (data w) ≠ w → pair w ψ = 0

theorem cleanup (ψ : State (n+k+1)) (h : Clean n k ψ) :
    Clean n k (eval (circuit p o V) ψ) := by
  intro w hw
  rw [pair_circuit,h w hw,map_zero]

/-- The exact rotation specified by the output bits of the Boolean
program, for every initial tape assignment. -/
def encoded (a : Fin r → ℝ) : Unitary (n+k+1) :=
  direct fun w => rot (decode a (opened p w ∘ o))

/-- A unitary extension of the desired data-dependent rotation.
Off the clean subspace it follows the encoded angle for the dirty tape. -/
def ideal (a : Fin r → ℝ) (θ : Bits n → ℝ) : Unitary (n+k+1) :=
  direct fun w => rot (if fresh k (data w) = w then θ (data w)
    else decode a (opened p w ∘ o))

theorem ideal_clean (a : Fin r → ℝ) (θ : Bits n → ℝ)
    (x : Bits n) (ψ : State (n+k+1)) :
    pair (fresh k x) (ideal p o a θ ψ) = rot (θ x) (pair (fresh k x) ψ) := by
  rw [ideal,pair_direct,data_fresh,if_pos rfl]

variable {a η : Fin r → ℝ} {price : Fin r → ℕ}
    (ok : ∀ i, Certified (V i) (a i) (η i) (price i))

include ok in
theorem synthesis_error :
    ‖op (eval (circuit p o V)) - op (encoded p o a)‖ ≤ 2 * ∑ i, η i := by
  apply block_error _ _ (mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => (ok i).nonneg))
  intro w ψ
  rw [pair_circuit,encoded,pair_direct]
  exact action_error ok _ _

/-- The scalar half-angle error need only be proved on the original
inputs. Dirty tape sectors contribute zero to this comparison. -/
theorem arithmetic_error (a : Fin r → ℝ) (θ : Bits n → ℝ) {δ : ℝ} (hδ : 0 ≤ δ)
    (arith : ∀ x, |decode a (p.answer o x) - θ x| ≤ δ) :
    ‖op (encoded p o a) - op (ideal p o a θ)‖ ≤ δ := by
  apply block_error _ _ hδ
  intro w ψ
  rw [encoded,ideal,pair_direct,pair_direct]
  split
  · next hw =>
      refine (rot_dist _ _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
      have eq : opened p w = p.values (data w) :=
        (congrArg (opened p) hw.symm).trans (opened_fresh p (data w))
      rw [eq]
      exact arith (data w)
  · rw [dist_self]
    exact mul_nonneg hδ (norm_nonneg _)

include ok in
theorem guarantee (θ : Bits n → ℝ) {δ : ℝ} (hδ : 0 ≤ δ)
    (arith : ∀ x, |decode a (p.answer o x) - θ x| ≤ δ) :
    (circuit p o V).length ≤ 30*k + ∑ i, (2*price i+2) ∧
    (∀ ψ, Clean n k ψ → Clean n k (eval (circuit p o V) ψ)) ∧
    ‖op (eval (circuit p o V)) - op (ideal p o a θ)‖ ≤ 2 * (∑ i, η i) + δ := by
  refine ⟨circuit_cost p o V ok,cleanup p o V,?_⟩
  exact (norm_sub_le_norm_sub_add_norm_sub _ (op (encoded p o a)) _).trans
    (add_le_add (synthesis_error p o V ok) (arithmetic_error p o a θ hδ arith))

end
end Fourier.CliffordT.Rotation
