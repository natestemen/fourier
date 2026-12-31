import Fourier.StaircaseSweepMobileSections

/-!
# The physical register for a family of segment labels

Reindex a cut once and encode the segment as a disjoint bit field.
Correctness of the two external changes of format reduces to their
Boolean action on the two logical alphabets.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT Cauchy Exterior.Batch

variable {q r : ℕ} {I : Type} [Fintype I] (tag : I ↪ Bits r)

def pack (v : PiLp 2 (fun _ : I => State q)) : State (q+r) :=
  ∑ i, Control.embed (tag i) q (v.ofLp i)

theorem isometry : Isometry (pack (q := q) tag) := by
  apply Isometry.of_dist_eq
  intro v w
  apply (sq_eq_sq₀ dist_nonneg dist_nonneg).mp
  rw [dist_eq_norm_sub,pack,pack,← Finset.sum_sub_distrib]
  simp only [← map_sub]
  rw [Control.norm_sum,PiLp.dist_sq_eq_of_L2]
  simp only [dist_eq_norm_sub]

theorem expansion {A : Type} [Fintype A] (c : A ↪ Bits q) (x : A → ℂ) :
    Code.encode c (WithLp.toLp 2 x) = ∑ a, x a • ket (c a) := by
  let w : EuclideanSpace ℂ A := WithLp.toLp 2 x
  change Code.encode c w = _
  conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr w]
  rw [map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_smul,Code.basis]
  rfl

theorem package {A : Type} [Fintype A] {X : I → Type} [∀ i, Fintype (X i)]
    (c : A ↪ Bits (q+r)) (j : ∀ i, X i ↪ Bits q) (e : (Σ i, X i) ≃ A)
    (U : Update (q+r)) (ok : ∀ i a, U.Maps (c (e ⟨i,a⟩)) (Fin.append (j i a) (tag i)))
    (x : A → ℂ) :
    eval U.program (Code.encode c (WithLp.toLp 2 x)) =
      pack tag (WithLp.toLp 2 fun i =>
        Code.encode (j i) (WithLp.toLp 2 fun a => x (e ⟨i,a⟩))) := by
  rw [expansion,← Equiv.sum_comp e (fun a => x a • ket (c a)),Fintype.sum_sigma,map_sum,pack]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [expansion,map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_smul,map_smul,U.run (ok i a),Control.basis]

theorem control (G : Circuit (q+r)) (U : I → Circuit q)
    (runs : ∀ i, Control.Runs (tag i) G (U i))
    (x : PiLp 2 (fun _ : I => State q)) :
    eval G (pack tag x) = pack tag (Site.act (fun i => eval (U i)) x) := by
  rw [pack,pack,map_sum]
  exact Finset.sum_congr rfl fun i _ => runs i (x.ofLp i)

end Fourier.Staircase.Sweep.Mobile
