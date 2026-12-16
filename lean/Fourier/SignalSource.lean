import Fourier.FmmWalk
import Fourier.CliffordPlacement

/-!
# The actual zero-source subspace on a register

The first s bits are unrestricted and all other bits must be zero.
The space is indexed by *every* s-bit word. Both the physical
projection and extension of arbitrary elementary words by unused
ancillas are evaluated on full coherent states.
-/

namespace Fourier.CliffordT.Source
open Fmm Amplification ContinuousLinearMap
open scoped Matrix InnerProduct
variable {s n : ℕ} (h : s ≤ n)

def pad (_h : s ≤ n) (x : Bits s) : Bits n := fun i => if hi : i.val < s then x ⟨i.val,hi⟩ else false

def wires : Fin s ↪ Fin n := ⟨fun i => i.castLE h, fun _ _ e => Fin.ext (congrArg (Fin.val (n := n)) e)⟩

@[simp] theorem pad_wire (x : Bits s) (i : Fin s) : pad h x (wires h i) = x i :=
  dif_pos i.isLt

@[simp] theorem restrict_pad (x : Bits s) : pad h x ∘ wires h = x := funext (pad_wire h x)

theorem pad_inj : Function.Injective (pad h) := by
  intro x y e
  simpa using congrArg (fun w => w ∘ wires h) e

def clean (x : Bits n) := ∀ i : Fin n, s ≤ i.val → x i = false
instance (x : Bits n) : Decidable (clean (s := s) x) := by unfold clean; infer_instance

theorem pad_outside (x : Bits s) (i : Fin n) (hi : s ≤ i.val) : pad h x i = false :=
  dif_neg (not_lt.mpr hi)

theorem pad_clean (x : Bits s) : clean (s := s) (pad h x) := pad_outside h x

theorem fixed (x : Bits n) : pad h (x ∘ wires h) = x ↔ clean (s := s) x := by
  constructor
  · intro e
    exact e ▸ pad_clean h (x ∘ wires h)
  · intro hx
    funext i
    by_cases hi : i.val < s
    · rw [pad,dif_pos hi]
      rfl
    · rw [pad_outside h _ _ (le_of_not_gt hi),hx i (le_of_not_gt hi)]

noncomputable section
def inclusion : Matrix (Bits n) (Bits s) ℂ := Matrix.of fun x y => if x = pad h y then 1 else 0

theorem columns : (inclusion h)ᴴ * inclusion h = 1 := by
  ext i j
  simp [inclusion,Matrix.mul_apply,Matrix.conjTranspose_apply,apply_ite star,eq_comm,
    Matrix.one_apply,(pad_inj h).eq_iff]

def embed : State s →ₗᵢ[ℂ] State n := iso _ (columns h)

theorem embed_pad (ψ : State s) (x : Bits s) : embed h ψ (pad h x) = ψ x := by
  change (inclusion h *ᵥ ψ.ofLp) _ = _
  simp [Matrix.mulVec,dotProduct,inclusion,(pad_inj h).eq_iff,ite_mul]

theorem embed_bad (ψ : State s) (x : Bits n) (bad : ¬ clean (s := s) x) : embed h ψ x = 0 := by
  change (inclusion h *ᵥ ψ.ofLp) _ = _
  rw [Matrix.mulVec,dotProduct]
  apply Finset.sum_eq_zero
  intro y _
  have e : x ≠ pad h y := fun eq => bad (eq.symm ▸ pad_clean h y)
  simp [inclusion,e]

theorem embed_basis (x : Bits s) :
    embed h (EuclideanSpace.basisFun _ ℂ x) = EuclideanSpace.basisFun _ ℂ (pad h x) := by
  ext w
  by_cases e : clean (s := s) w
  · have f := (fixed h w).mpr e
    generalize w ∘ wires h = v at f
    rw [← f,embed_pad]
    simp [EuclideanSpace.basisFun_apply,PiLp.single_apply,(pad_inj h).eq_iff]
  · rw [embed_bad _ _ _ e]
    have f : w ≠ pad h x := fun eq => e (eq.symm ▸ pad_clean h x)
    simp [EuclideanSpace.basisFun_apply,f]

theorem project_basis (x : Bits n) : proj (embed h) (EuclideanSpace.basisFun _ ℂ x) =
    if clean (s := s) x then EuclideanSpace.basisFun _ ℂ x else 0 := by
  split
  · next hx =>
    have e := (fixed h x).mpr hx
    generalize x ∘ wires h = v at e
    rw [← e,←embed_basis,proj_apply_self]
  · next hx =>
    have e : (((embed h).toContinuousLinearMap)†) (EuclideanSpace.basisFun _ ℂ x) = 0 := by
      change (((inclusion h).toEuclideanLin.toContinuousLinearMap)†) _ = _
      rw [←LinearMap.adjoint_toContinuousLinearMap,←Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
      ext y
      change ((inclusion h)ᴴ *ᵥ (EuclideanSpace.basisFun _ ℂ x).ofLp) y = 0
      have ne : x ≠ pad h y := fun eq => hx (eq.symm ▸ pad_clean h y)
      simp [Matrix.mulVec,dotProduct,EuclideanSpace.basisFun_apply,PiLp.single_apply,
        mul_ite,Matrix.conjTranspose_apply,inclusion,ne]
    exact (congrArg (embed h) e).trans (map_zero _)

theorem reflect_basis (x : Bits n) :
    refl (embed h) (EuclideanSpace.basisFun _ ℂ x) =
      if clean (s := s) x then EuclideanSpace.basisFun _ ℂ x else -EuclideanSpace.basisFun _ ℂ x := by
  simp only [Amplification.refl,add_apply,sub_apply,one_apply,project_basis]
  split <;> abel

theorem fill_pad (x : Bits s) (y : Bits s) : fill (wires h) (pad h x) y = pad h y := by
  funext i
  by_cases e : i.val < s
  · let j : Fin s := ⟨i.val,e⟩
    change fill (wires h) (pad h x) y (wires h j) = pad h y (wires h j)
    rw [fill_apply,pad_wire]
  · rw [fill_outside, pad_outside h x i (le_of_not_gt e),pad_outside h y i (le_of_not_gt e)]
    rintro ⟨j,eq⟩
    exact e ((congrArg Fin.val eq) ▸ j.isLt)

theorem run (gs : Circuit s) (ψ : State s) :
    eval (place (wires h) gs) (embed h ψ) = embed h (eval gs ψ) := by
  ext x
  rw [eval_place]
  by_cases e : clean (s := s) x
  · have ex := (fixed h x).mpr e
    generalize x ∘ wires h = v at ex ⊢
    rw [← ex,embed_pad]
    have eq : slice (wires h) (pad h v) (embed h ψ) = ψ := by
      ext y
      change embed h ψ (fill (wires h) (pad h v) y) = _
      rw [fill_pad,embed_pad]
    rw [eq]
  · have eq : slice (wires h) x (embed h ψ) = 0 := by
      ext y
      change embed h ψ (fill (wires h) x y) = 0
      apply embed_bad
      intro hy
      apply e
      intro i hi
      have hi' := hy i hi
      rw [fill_outside] at hi'
      · exact hi'
      · rintro ⟨j,eq⟩
        exact hi.not_gt ((congrArg Fin.val eq) ▸ j.isLt)
    rw [eq,map_zero,embed_bad _ _ _ e]
    rfl

end
end Fourier.CliffordT.Source
