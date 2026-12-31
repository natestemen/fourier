import Fourier.StaircaseFourierIndex
import Fourier.PermutationPreparation

/-!
# A local reversible change of tableau labels

The decoder need only permute classical basis strings. The second
exposure of the changed state then equals the permuted first one,
so running the second extraction backwards also erases its entire
group register.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}

theorem encoded {A : Type} [Fintype A] (c : A ↪ Bits q) (v : EuclideanSpace ℂ A) :
    Code.encode c v = ∑ i, v i • Routing.ket (c i) := by
  conv_lhs => rw [← (EuclideanSpace.basisFun A ℂ).sum_repr v]
  simp only [map_sum,map_smul,Code.basis]
  rfl

theorem permute {A : Type} [Fintype A] (f : Equiv.Perm A) {a d : A ↪ Bits q}
    {U : Circuit q} (h : ∀ i, eval U (Routing.ket (a (f i))) = Routing.ket (d i))
    {v y : EuclideanSpace ℂ A} (hy : ∀ i, y i = v (f i)) :
    eval U (Code.encode a v) = Code.encode d y := by
  rw [encoded,encoded,← Equiv.sum_comp f (fun i => v i • Routing.ket (a i)),map_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [map_smul,h,hy]

namespace Family
variable (F : Family ι u)

def rename : Equiv.Perm F.Labels :=
  Equiv.sigmaCongrRight (fun i => addressPerm (F.swap i) (F.X i))

namespace Wave
variable {F} (V : F.Wave m)

theorem changed_at (x : Logical m) (i : ι) :
    expose (F.action i) (uniform (F.size i) (V.changed.coeff x i)) =
      relabel (F.swap i) (expose (F.action i) (uniform (F.size i) (V.coeff x i))) := by
  rw [changed,← decoupled _ _ (F.law i),change,LinearEquiv.apply_symm_apply]

theorem permuted (x : Logical m) (i : F.Labels) :
    V.changed.exposed x i = V.exposed x (F.rename i) := by
  obtain ⟨i,a,z,l⟩ := i
  exact congrFun (congrFun (congrFun (V.changed_at x i) a) z) l

def middle (p : ℕ) (a d : F.Labels ↪ Bits q) (U : Circuit q)
    (h : ∀ i, eval U (Routing.ket (a (F.rename i))) = Routing.ket (d i)) :
    Block p ((Code.encode a).comp V.exposed) ((Code.encode d).comp V.changed.exposed)
      [] U.length 0 :=
  Block.exactWord p U (fun x => permute F.rename h (V.permuted x))

end Wave
end Family
end Fourier.Staircase.Transform.Index
