import Fourier.OpenRankWord

/-!
# Running two signed words on disjoint registers

The scalar phases multiply on basis columns. A certificate for either
word can therefore be used without restating its proof on a larger
space.
-/

noncomputable section
namespace Fourier.CliffordT.Boolean.Together
variable {n m : ℕ}

theorem scalar (f : Fin n ↪ Fin m) (gs : Circuit n) (a b : Bits m) (u : ℂ)
    (out : SameOutside f a b)
    (col : eval gs (EuclideanSpace.basisFun _ ℂ (a ∘ f)) =
      u • EuclideanSpace.basisFun _ ℂ (b ∘ f)) :
    eval (place f gs) (EuclideanSpace.basisFun _ ℂ a) =
      u • EuclideanSpace.basisFun _ ℂ b := by
  ext x
  by_cases h : SameOutside f a x
  · have e : SameOutside f x b := fun i hi => (h i hi).symm.trans (out i hi)
    rw [eval_place,slice_basis f h,col,PiLp.smul_apply,PiLp.smul_apply,
      EuclideanSpace.basisFun_apply,PiLp.single_apply,EuclideanSpace.basisFun_apply,
      PiLp.single_apply,if_congr (e.eq_iff f) rfl rfl]
  · unfold SameOutside at h
    push Not at h
    obtain ⟨j,hj,ne⟩ := h
    have e : ¬∃ i, f i = j := by simpa using hj
    have diff : x ≠ b := fun eq => ne ((out j e).trans (congrFun eq j).symm)
    rw [column_outside _ _ _ _ _ e ne,PiLp.smul_apply,EuclideanSpace.basisFun_apply,
      PiLp.single_apply,if_neg diff,smul_zero]

def first (n m : ℕ) : Fin n ↪ Fin (n+m) :=
  ⟨Fin.castAdd m,fun _ _ e => Fin.ext (congrArg (@Fin.val (n+m)) e)⟩

def last (n m : ℕ) : Fin m ↪ Fin (n+m) :=
  ⟨Fin.natAdd n,fun _ _ e => Fin.ext (Nat.add_left_cancel (congrArg Fin.val e))⟩

def pair (x : Bits n) (y : Bits m) : Bits (n+m) := Fin.append x y

theorem pair_first (x : Bits n) (y : Bits m) : pair x y ∘ first n m = x :=
  funext fun i => Fin.append_left _ _ i

theorem pair_last (x : Bits n) (y : Bits m) : pair x y ∘ last n m = y :=
  funext fun i => Fin.append_right _ _ i

theorem pair_inj {x a : Bits n} {y b : Bits m} (h : pair x y = pair a b) :
    x = a ∧ y = b := by
  exact ⟨(pair_first x y).symm.trans ((congrArg (· ∘ first n m) h).trans (pair_first a b)),
    (pair_last x y).symm.trans ((congrArg (· ∘ last n m) h).trans (pair_last a b))⟩

def word (a : Circuit n) (b : Circuit m) : Circuit (n+m) :=
  place (first n m) a ++ place (last n m) b

theorem gates (a : Circuit n) (b : Circuit m) : (word a b).length = a.length + b.length := by
  rw [word,List.length_append,place_length,place_length]

theorem evaluate {a : Circuit n} {b : Circuit m} {x x' : Bits n} {y y' : Bits m} {u v : ℂ}
    (ca : eval a (EuclideanSpace.basisFun _ ℂ x) = u • EuclideanSpace.basisFun _ ℂ x')
    (cb : eval b (EuclideanSpace.basisFun _ ℂ y) = v • EuclideanSpace.basisFun _ ℂ y') :
    eval (word a b) (EuclideanSpace.basisFun _ ℂ (pair x y)) =
      (u * v) • EuclideanSpace.basisFun _ ℂ (pair x' y') := by
  have ha : SameOutside (first n m) (pair x y) (pair x' y) := by
    intro i hi
    cases i using Fin.addCases with
    | left i => exact (hi ⟨i,rfl⟩).elim
    | right j => exact (congrFun (pair_last x y) j).trans (congrFun (pair_last x' y) j).symm
  have hb : SameOutside (last n m) (pair x' y) (pair x' y') := by
    intro i hi
    cases i using Fin.addCases with
    | left j => exact (congrFun (pair_first x' y) j).trans (congrFun (pair_first x' y') j).symm
    | right i => exact (hi ⟨i,rfl⟩).elim
  rw [word,eval_append,scalar _ a _ _ u ha (by rw [pair_first,pair_first];exact ca),map_smul,
    scalar _ b _ _ v hb (by rw [pair_last,pair_last];exact cb),smul_smul]

end Fourier.CliffordT.Boolean.Together
