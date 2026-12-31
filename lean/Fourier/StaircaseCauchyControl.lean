import Fourier.StaircaseCauchyWrite

/-!
# Replacing record-dependent X gates by the public copy layer

The record register is appended to the workspace and is read only.
On each section this identifies the entire physical evolution, even
the states with nonzero scratch. It is therefore valid through adjoints.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Reversible

namespace Control
variable {q r : ℕ} (v : Bits r)
def attach (q : ℕ) : Bits q ↪ Bits (q+r) where
  toFun x := Fin.append x v
  inj' := by
    intro x y e
    funext j
    simpa only [Fin.append_left] using congrFun e (j.castAdd r)

def embed (q : ℕ) := Code.encode (attach v q)

def front (q r : ℕ) : Fin q ↪ Fin (q+r) := ⟨Fin.castAdd r,Fin.castAdd_injective _ _⟩

def Runs (big : Circuit (q+r)) (small : Circuit q) :=
  ∀ z, eval big (embed v q z) = embed v q (eval small z)

theorem basis (x : Bits q) : embed v q (ket x) = ket (Fin.append x v) :=
  Code.basis _ _

theorem of_basis (big : Circuit (q+r)) (small : Circuit q)
    (h : ∀ x, eval big (ket (Fin.append x v)) = embed v q (eval small (ket x))) :
    Runs v big small := by
  intro z
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← ket,basis,h]

theorem place_run (G : Circuit q) : Runs v (place (front q r) G) G := by
  apply of_basis
  intro x
  ext y
  by_cases e : y ∈ Set.range (attach v q)
  · obtain ⟨b,rfl⟩ := e
    have out : SameOutside (front q r) (Fin.append x v) (attach v q b) := by
      intro j off
      cases j using Fin.addCases with
      | left i => exact (off ⟨i,rfl⟩).elim
      | right i => simp [attach]
    have get (w : Bits q) : Fin.append w v ∘ front q r = w :=
      funext fun i => Fin.append_left _ _ _
    rw [eval_place,ket,slice_basis _ out,get,show attach v q b ∘ front q r = b from get b,
      embed,Code.present]
  · obtain ⟨i,ne⟩ : ∃ i, v i ≠ y (i.natAdd q) := by
      by_contra! h
      apply e
      refine ⟨y ∘ front q r,?_⟩
      funext j
      cases j using Fin.addCases with
      | left i => simp [attach,front]
      | right i => simp [attach,h]
    have off : ¬∃ t, front q r t = i.natAdd q := by simp [front,Fin.ext_iff]; omega
    rw [ket,column_outside _ _ _ _ _ off (fun t => ne ((Fin.append_right _ _ _).symm.trans t)),
      embed,Code.outside _ _ _ e]

variable {v} {G H : Circuit (q+r)} {U V : Circuit q}

theorem Runs.append (l : Runs v G U) (r : Runs v H V) : Runs v (G ++ H) (U ++ V) := by
  intro z
  rw [eval_append,eval_append,l,r]

theorem Runs.reverse (l : Runs v G U) : Runs v (CliffordT.reverse G) (CliffordT.reverse U) := by
  intro z
  apply (eval G).injective
  rw [eval_reverse,eval_reverse,LinearIsometryEquiv.apply_symm_apply,l,
    LinearIsometryEquiv.apply_symm_apply]

variable (v) (f : Fin r ↪ Fin q)

def target := f.trans (front q r)

theorem apart (i j : Fin r) : Fin.natAdd q i ≠ target f j := by
  simp [target,front,Fin.ext_iff]
  omega

def copy := lower (toggles (target f) (Fin.natAdd q) (apart f) (List.finRange r))

theorem copy_length : (copy f).length = r := by rw [copy,toggles_cost,List.length_finRange]

theorem copy_run : Runs v (copy f) (Writer.literal f v) := by
  apply of_basis
  intro x
  rw [Writer.literal_eval,basis,copy,ket,eval_lower_basis]
  apply congrArg (EuclideanSpace.basisFun _ ℂ)
  funext j
  cases j using Fin.addCases with
  | right i =>
    rw [untouched _ _ _ _ _ _ (fun t _ => apart f i t),Fin.append_right,Fin.append_right]
  | left i =>
    rw [Fin.append_left]
    by_cases h : ∃ l, f l = i
    · obtain ⟨l,rfl⟩ := h
      rw [mask,fill_apply]
      have e := touched (target f) (Fin.natAdd q) (apart f) (List.finRange r)
        (List.nodup_finRange _) (Fin.append x v) l (by simp)
      change _ = (x (f l) ^^ v l)
      simpa only [target,front,Function.Embedding.coe_trans,Function.Embedding.coeFn_mk,
        Function.comp_apply,Fin.append_right,Fin.append_left] using e
    · have e : ∀ t ∈ List.finRange r, i.castAdd r ≠ target f t := fun t _ he =>
        h ⟨t,Fin.castAdd_injective _ _ he.symm⟩
      rw [mask,fill_outside _ _ _ _ h,untouched _ _ _ _ _ _ e,Fin.append_left]

end Control
end Fourier.Staircase.Cauchy
