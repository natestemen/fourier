import Fourier.InputTableau
import Fourier.YoungProduct

/-!
# Reindexing the signed source over physical tableaux

The sum over all legal column orders becomes an unrestricted sum over
tableaux and a separate sum over star placements. Every nonextending
tableau has zero amplitude in the canonical vector.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip

open Contents Strip Young Young.StripSeed Equiv Triangular
open OutputStrip (base)

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}

namespace Placement

instance : Fintype (Placement k h) :=
  Fintype.ofInjective (fun p => p.perm 1) (by
    intro p q e
    have he : (p,(1 : Perm (Fin k))) = (q,1) := injective e
    exact congrArg Prod.fst he)

def starred (k : ℕ) : Fin (k+1) ≃ Placement k (k+1) where
  toFun t := star t
  invFun p := by cases p with | star t => exact t
  left_inv _ := rfl
  right_inv p := by cases p; rfl

theorem weight_norm (d : Orientation) (size : h = k ∨ h = k+1) :
    ∑ p : Placement k h, p.weight d ^ 2 = 1 := by
  rcases size with rfl|rfl
  · rw [Fintype.sum_eq_single (plain (k := h))]
    · simp [weight]
    · intro p hp
      cases p
      contradiction
  · rw [← Equiv.sum_comp (starred k)]
    have term (i : Fin (k+1)) : ((starred k) i).weight d ^ 2 = 1 / ((k : ℝ)+1) := by
      change (star i).weight d ^ 2 = _
      rw [weight,div_pow,Real.sq_sqrt (by positivity),← pow_mul,Nat.mul_comm,pow_mul]
      cases d <;> simp [Orientation.phase]
    simp only [term,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
      Nat.cast_add,Nat.cast_one]
    field_simp

end Placement

variable (c : Compatible (orient s R) (orient s S)) (P : (nodes c).table.normalized.In h)
  (len : R.card = (lower c P).card + k) (T : Tableau (base (lower c P)))

abbrev sourceVector : Tableau (base R) → ℝ :=
  vector (κ := base (lower c P)) (ν := base R) (valid c P) len T

theorem orders_coeff (π : {π : Perm (Fin h) // OldLegal ((nodes c).table.normalized.cols P) π}) :
    let a := orders c P len T π
    weight s ((nodes c).table.normalized.cols P) π.val =
      a.1.weight (dualSign s) * sourceVector c P len T a.2.val := by
  obtain ⟨⟨p,σ,l⟩,rfl⟩ := (pack c P len).surjective π
  change weight s _ (p.perm σ) = (orders c P len T ⟨p.perm σ,_⟩).1.weight _ *
    sourceVector c P len T (orders c P len T ⟨p.perm σ,_⟩).2.val
  rw [orders_apply c P len T p σ l]
  exact coefficient c P len T p σ l

theorem reindex (F : Perm (Fin h) → ℂ) (G : Placement k h → Tableau (base R) → ℂ)
    (agree : ∀ (p : Placement k h) (σ : Perm (Fin k)) (l : Legal ((valid c P).labels len ∘ σ)),
      F (p.perm σ) = G p (extension c P len T σ l)) :
    (∑ π : Perm (Fin h), if OldLegal ((nodes c).table.normalized.cols P) π then
      F π * (weight s ((nodes c).table.normalized.cols P) π : ℂ) else 0) =
    ∑ p : Placement k h, ∑ U : Tableau (base R),
      G p U * ((p.weight (dualSign s) * sourceVector c P len T U : ℝ) : ℂ) := by
  let cols := (nodes c).table.normalized.cols P
  let f := fun π => F π * (weight s cols π : ℂ)
  let g := fun (p : Placement k h) (U : Tableau (base R)) =>
    G p U * ((p.weight (dualSign s) * sourceVector c P len T U : ℝ) : ℂ)
  let B := {U : Tableau (base R) // Extends T U}
  have restrict (p : Placement k h) : (∑ U, g p U) = ∑ U : B, g p U.val := by
    have shrink : (∑ U, g p U) = ∑ U with Extends T U, g p U := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun U _ => ?_
      split
      · rfl
      · rename_i hn
        have zero : sourceVector c P len T U = 0 := by
          by_contra nz
          exact hn (vector_prefix (κ := base (lower c P)) (ν := base R) (valid c P) len T U nz)
        simp [g,zero]
    rw [shrink,Finset.sum_subtype _ (p := fun U => Extends T U) (by intro U; simp)]
  change (∑ π, if OldLegal cols π then f π else 0) = ∑ p, ∑ U, g p U
  rw [← Finset.sum_filter,Finset.sum_subtype _ (p := fun π => OldLegal cols π) (by intro π; simp)]
  simp_rw [restrict]
  rw [← Fintype.sum_prod_type' (fun p (U : B) => g p U.val)]
  refine Eq.trans ?_ (Equiv.sum_comp (orders c P len T) (fun a => g a.1 a.2.val))
  refine Finset.sum_congr rfl ?_
  intro π _
  obtain ⟨⟨p,σ,l⟩,rfl⟩ := (pack c P len).surjective π
  change F (p.perm σ) * (weight s cols (p.perm σ) : ℂ) =
    g (orders c P len T ⟨p.perm σ,_⟩).1 (orders c P len T ⟨p.perm σ,_⟩).2.val
  rw [orders_apply c P len T p σ l,agree p σ l]
  exact congrArg (fun z : ℝ => G p (extension c P len T σ l) * (z : ℂ))
    (coefficient c P len T p σ l)

end Fourier.DiagramWindow.InputStrip
