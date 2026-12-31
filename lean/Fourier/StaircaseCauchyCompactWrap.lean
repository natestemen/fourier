import Fourier.StaircaseCauchyCompactPlacement

/-!
# Removing the retained raw record

The preparer is conjugated around the entire star circuit. Its
inverse is used on the ideal target when estimating the error.
No claim about cleanliness of the approximate state is needed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean
namespace Place
variable {q r c n m : ℕ}

def free (q r c : ℕ) (x : Bits n) : State q →ₗᵢ[ℂ] State (q+r+c+n) :=
  (Control.embed x (q+r+c)).comp (Source.embed (room q r c))

def carry (m c : ℕ) (x : Bits n) : State m →ₗᵢ[ℂ] State (m+c+n) :=
  (Control.embed x (m+c)).comp (Control.embed (fun _ : Fin c => false) m)

theorem free_basis (r c : ℕ) (x : Bits n) (z : Bits q) :
    free q r c x (ket z) = ket (Fin.append (Source.pad (room q r c) z) x) := by
  rw [free,LinearIsometry.coe_comp,Function.comp_apply,ket,Source.embed_basis]
  exact Control.basis _ _

theorem carry_basis (c : ℕ) (x : Bits n) (z : Bits q) (v : Bits r) :
    carry (q+r) c x (Control.embed v q (ket z)) = ket (stack z v c x) := by
  rw [carry,LinearIsometry.coe_comp,Function.comp_apply,Control.basis,Control.basis,Control.basis]
  rfl

def pass (c n : ℕ) (G : Circuit m) : Circuit (m+c+n) :=
  place (Control.front (m+c) n) (place (Control.front m c) G)

theorem pass_run (c : ℕ) (x : Bits n) (G : Circuit m) (u : State m) :
    eval (pass c n G) (carry m c x u) = carry m c x (eval G u) := by
  rw [pass,carry,LinearIsometry.coe_comp,Function.comp_apply,Function.comp_apply,Control.place_run,
    Control.place_run]

variable (q) (J : Job n r)

theorem enter (x : Bits n) (u : State q) :
    eval (prepare q J) (free q r J.size x u) =
      carry (q+r) J.size x (Control.embed (J.program.answer J.output x) q u) := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr u]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [← ket,free_basis,carry_basis,insert]

def wrap (G : Circuit (q+r)) : Circuit (q+r+J.size+n) :=
  prepare q J ++ pass J.size n G ++ reverse (prepare q J)

theorem length (G : Circuit (q+r)) :
    (wrap q J G).length ≤ G.length + 2*(30*J.size+r) := by
  rw [wrap,List.length_append,List.length_append,reverse_length,pass,place_length,place_length]
  have := cost q J
  omega

theorem distance (x : Bits n) (G : Circuit (q+r)) (u v : State q) :
    dist (eval (wrap q J G) (free q r J.size x u)) (free q r J.size x v) =
    dist (eval G (Control.embed (J.program.answer J.output x) q u))
      (Control.embed (J.program.answer J.output x) q v) := by
  rw [wrap,eval_append,eval_append,eval_reverse,← (eval (prepare q J)).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,enter,enter,pass_run,(carry _ _ _).isometry.dist_eq]

end Place
end Compact
end Fourier.Staircase.Cauchy
