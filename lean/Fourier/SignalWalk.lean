import Fourier.SignalReflection

/-!
# A literal Clifford+T amplified walk

Each stage first undoes the launch, runs one of the signed Boolean
reflections, and reapplies the launch. No inverse or zero test is
charged as a single gate. One scratch bank serves the entire circuit.
-/

namespace Fourier.CliffordT.Source
open Amplification
variable {n s t : ℕ}

def onSignal (gs : Circuit n) : Circuit (n+scratch n) :=
  place (wires (Nat.le_add_right n (scratch n))) gs

def mirror (u : Fin n) (s : ℕ) (negative : Bool) (L : Circuit n) : Circuit (n+scratch n) :=
  onSignal (reverse L) ++ reflect u s negative ++ onSignal L

def iterate (u : Fin n) (s t : ℕ) (R L : Circuit n) : ℕ → Circuit (n+scratch n)
  | 0 => onSignal R
  | r+1 => iterate u s t R L r ++ mirror u t true L ++ mirror u s false R

def particle (u : Fin n) (s t : ℕ) (R L : Circuit n) (r : ℕ) : Circuit (n+scratch n) :=
  iterate u s t R L r ++ onSignal (reverse L)

@[simp] theorem onSignal_length (gs : Circuit n) : (onSignal gs).length = gs.length :=
  place_length _ _

theorem mirror_price (u : Fin n) (s : ℕ) (negative : Bool) (L : Circuit n) :
    (mirror u s negative L).length ≤ 2*L.length+(60*n+91) := by
  simp only [mirror,List.length_append,onSignal_length,reverse_length]
  have := reflect_price u s negative
  omega

theorem iterate_price (u : Fin n) (s t : ℕ) (R L : Circuit n) (r : ℕ) :
    (iterate u s t R L r).length ≤ R.length + 2*r*(L.length+R.length+(60*n+91)) := by
  induction r with
  | zero => simp [iterate]
  | succ r ih =>
    rw [iterate,List.length_append,List.length_append]
    apply (Nat.add_le_add (Nat.add_le_add ih (mirror_price _ _ _ _)) (mirror_price _ _ _ _)).trans
    exact le_of_eq (by ring)

theorem price (u : Fin n) (s t : ℕ) (R L : Circuit n) (r : ℕ) :
    (particle u s t R L r).length ≤ (2*r+1)*(R.length+L.length)+2*r*(60*n+91) := by
  rw [particle,List.length_append,onSignal_length,reverse_length]
  apply (Nat.add_le_add_right (iterate_price _ _ _ _ _ _) _).trans
  exact le_of_eq (by ring)

theorem price_cap {u : Fin n} {R L : Circuit n} {P : ℕ} (hr : R.length ≤ P) (hl : L.length ≤ P)
    (s t r : ℕ) : (particle u s t R L r).length ≤ (4*r+2)*P+2*r*(60*n+91) := by
  apply (price _ _ _ _ _ _).trans
  apply (Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add hr hl)) _).trans
  exact le_of_eq (by ring)

noncomputable section
variable (u : Fin n) (hs : s ≤ n) (ht : t ≤ n) (R L : Circuit n)

theorem onSignal_run (gs : Circuit n) (x : State n) :
    eval (onSignal gs) (extend n x) = extend n (eval gs x) := run _ gs x

theorem mirror_run (negative : Bool) (x : State n) :
    eval (mirror u s negative L) (extend n x) =
      if negative then -extend n (Amplification.refl (launch (eval L) (embed hs)) x)
      else extend n (Amplification.refl (launch (eval L) (embed hs)) x) := by
  rw [mirror,eval_append,eval_append,onSignal_run,reflect_correct u hs,eval_reverse,refl_launch]
  split <;> simp only [map_neg,onSignal_run]

theorem iterate_run (x : State s) (r : ℕ) :
    eval (iterate u s t R L r) (extend n (embed hs x)) =
      extend n (walk (launch (eval R) (embed hs)) (launch (eval L) (embed ht)) x r) := by
  induction r with
  | zero => exact onSignal_run _ _
  | succ r ih =>
    rw [iterate,eval_append,eval_append,ih,mirror_run u ht,if_pos rfl,map_neg,mirror_run u hs,walk]
    simp

theorem particle_run (x : State s) (r : ℕ) :
    eval (particle u s t R L r) (extend n (embed hs x)) =
      extend n ((eval L).symm
        (walk (launch (eval R) (embed hs)) (launch (eval L) (embed ht)) x r)) := by
  rw [particle,eval_append,iterate_run u hs ht,onSignal_run,eval_reverse]

/-- Clean-column errors on the *whole* raw input and output registers
suffice. No closeness of the launch extensions on dirty inputs is used. -/
theorem particle_error {A : State s →ₗᵢ[ℂ] State n} {J : State t →ₗᵢ[ℂ] State n}
    {η δ : ℝ} (hη : 0 ≤ η) (hδ : 0 ≤ δ)
    (ha : ∀ x, dist (eval R (embed hs x)) (A x) ≤ η * ‖x‖)
    (hj : ∀ y, dist (eval L (embed ht y)) (J y) ≤ δ * ‖y‖)
    (x : State s) (y : State t) (r : ℕ) (ideal : walk A J x r = J y) :
    dist (eval (particle u s t R L r) (extend n (embed hs x))) (extend n (embed ht y))
      ≤ (4*(r:ℝ)+1)*(η+δ)*‖x‖ := by
  let B := launch (eval R) (embed hs)
  let K := launch (eval L) (embed ht)
  have h1 : ‖B.toContinuousLinearMap - A.toContinuousLinearMap‖ ≤ η := by
    refine ContinuousLinearMap.opNorm_le_bound _ hη fun z => ?_
    exact (dist_eq_norm_sub _ _).symm.trans_le (ha z)
  have h2 : ‖K.toContinuousLinearMap - J.toContinuousLinearMap‖ ≤ δ := by
    refine ContinuousLinearMap.opNorm_le_bound _ hδ fun z => ?_
    exact (dist_eq_norm_sub _ _).symm.trans_le (hj z)
  have eq : ‖y‖ = ‖x‖ := by rw [← J.norm_map y,← ideal,walk_norm]
  rw [particle_run u hs ht,(extend n).isometry.dist_eq,←(eval L).isometry.dist_eq _ (embed ht y),
    LinearIsometryEquiv.apply_symm_apply]
  apply (dist_triangle _ (walk A J x r) _).trans
  apply (add_le_add (walk_error h1 h2 x r)
    (show dist (walk A J x r) (eval L (embed ht y)) ≤ δ*‖y‖ by
      rw [ideal,dist_comm]; exact hj y)).trans
  rw [eq]
  exact le_of_eq (by ring)

end
end Fourier.CliffordT.Source
