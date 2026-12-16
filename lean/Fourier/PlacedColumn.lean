import Fourier.CliffordPlacement
import Fourier.BooleanOracle

/-!
# Placing a clean classical column in a larger quantum circuit

The input and output of the embedded operation may be described by
their restrictions to its wires, together with equality on all other
wires. The result is an equality of full complex state vectors.
-/

namespace Fourier.CliffordT
variable {n m : ℕ} (f : Fin n ↪ Fin m)

def SameOutside (a b : Bits m) := ∀ j, (¬∃ i, f i = j) → a j = b j

theorem SameOutside.eq_iff {a b : Bits m} (h : SameOutside f a b) :
    a = b ↔ a ∘ f = b ∘ f := by
  constructor
  · intro e; rw [e]
  · intro e
    funext j
    by_cases hj : ∃ i, f i = j
    · obtain ⟨i,rfl⟩ := hj
      exact congrFun e i
    · exact h j hj

theorem slice_basis {a b : Bits m} (h : SameOutside f a b) :
    slice f b (EuclideanSpace.basisFun _ ℂ a) =
      EuclideanSpace.basisFun _ ℂ (a ∘ f) := by
  ext x
  change EuclideanSpace.basisFun _ ℂ a (fill f b x) = _
  have e : fill f b x = a ↔ x = a ∘ f := by
    have ho : SameOutside f (fill f b x) a := fun i hi =>
      (fill_outside f b x i hi).trans (h i hi).symm
    rw [ho.eq_iff f,show fill f b x ∘ f = x by funext; simp]
  rw [EuclideanSpace.basisFun_apply,PiLp.single_apply,
    EuclideanSpace.basisFun_apply,PiLp.single_apply,if_congr e rfl rfl]

theorem place_basis (gs : Circuit n) (a b : Bits m)
    (out : SameOutside f a b)
    (col : eval gs (EuclideanSpace.basisFun _ ℂ (a ∘ f)) =
      EuclideanSpace.basisFun _ ℂ (b ∘ f)) :
    eval (place f gs) (EuclideanSpace.basisFun _ ℂ a) =
      EuclideanSpace.basisFun _ ℂ b := by
  ext x
  by_cases h : SameOutside f a x
  · have e : SameOutside f x b := fun i hi => (h i hi).symm.trans (out i hi)
    rw [eval_place,slice_basis f h,col,EuclideanSpace.basisFun_apply,PiLp.single_apply,
      EuclideanSpace.basisFun_apply,PiLp.single_apply,if_congr (e.eq_iff f) rfl rfl]
  · unfold SameOutside at h
    push Not at h
    obtain ⟨j,hj,ne⟩ := h
    have e : ¬∃ i, f i = j := by simpa using hj
    have diff : x ≠ b := fun eq => ne ((out j e).trans (congrFun eq j).symm)
    rw [column_outside _ _ _ _ _ e ne,EuclideanSpace.basisFun_apply,PiLp.single_apply,if_neg diff]

end Fourier.CliffordT
