import Fourier.PanelSandwich

/-!
# Removing a signed strip from a complex Young state

The transpose of a normalized strip insertion simultaneously tests
its lower shape and removes the strip. The sum over valid lower
shapes is the identity on the signed character subspace, including
zero length strips.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel
open Contents DiagramWindow Equiv Strip StripSeed SignedInduction RectangleSchedule.Geometry

variable {s : Orientation} {n m h : ℕ} {A : Shape m} {B : Shape n}

def pull (len : n = m+h) (v : Valid s A.val B.val) (z : Tableau B → ℂ)
    (T : Tableau A) : ℂ := ∑ U, (vector v len T U : ℂ) * z U

def Invariant (a b : ℕ) (z : Tableau B → ℂ) : Prop :=
  ∀ i j : Fin n, a ≤ i.val → j.val < b → i.val + 1 = j.val → acts B (swap i j) z = z

def Character (s : Orientation) (a b : ℕ) (z : Tableau B → ℂ) : Prop :=
  ∀ i j : Fin n, a ≤ i.val → j.val < b → i.val + 1 = j.val →
    acts B (swap i j) z = (s.phase : ℂ) • z

private theorem parts (z : Tableau B → ℂ) (hz : Character s m n z) :
    SignedSuffix s m (fun U => (z U).re) ∧
    SignedSuffix s m (fun U => (z U).im) := by
  constructor <;> intro i j adj lo <;> funext U
  · have e := congrArg Complex.re (congrFun (hz i j lo j.isLt adj) U)
    simpa [acts,representation_swap B _ _ adj,Complex.re_sum,Matrix.mulVec,dotProduct,
      Pi.smul_apply,smul_eq_mul] using e
  · have e := congrArg Complex.im (congrFun (hz i j lo j.isLt adj) U)
    simpa [acts,representation_swap B _ _ adj,Complex.im_sum,Matrix.mulVec,dotProduct,
      Pi.smul_apply,smul_eq_mul] using e

theorem valid_last (len : n = m+h) (z : Tableau B → ℂ) (hz : Character s m n z)
    (T : Tableau A) (U : Tableau B) (pre : Extends T U) (nz : z U ≠ 0) :
    Valid s A.val B.val := by
  obtain ⟨a,b⟩ := parts z hz
  by_cases re : (z U).re = 0
  · exact SignedSuffix.support T _ b len U pre fun im => nz (Complex.ext re im)
  · exact SignedSuffix.support T _ a len U pre re

private theorem real_projection (len : n = m+h) (v : Valid s A.val B.val)
    (z : Tableau B → ℝ) (hz : SignedSuffix s m z)
    (T : Tableau A) (U : Tableau B) (pre : Extends T U) :
    vector v len T U * (∑ W, vector v len T W * z W) = z U := by
  have e := congrFun (vector_projection v len T _ (fixed_restrictPrefix T z)
    (signed_restrictPrefix T z hz)) U
  have aux : vector v len T ⬝ᵥ restrictPrefix T z = ∑ W, vector v len T W * z W := by
    apply Finset.sum_congr rfl
    intro W _
    by_cases h : vector v len T W = 0
    · rw [h,zero_mul,zero_mul]
    rw [restrictPrefix,if_pos (show Extends T W from vector_prefix v len T _ h)]
  rw [Pi.smul_apply,smul_eq_mul,aux,mul_comm,restrictPrefix,if_pos pre] at e
  exact e.symm

theorem pull_at (len : n = m+h) (v : Valid s A.val B.val)
    (z : Tableau B → ℂ) (hz : Character s m n z) (T : Tableau A) (U : Tableau B)
    (pre : Extends T U) : (vector v len T U : ℂ) * pull len v z T = z U := by
  obtain ⟨a,b⟩ := parts z hz
  apply Complex.ext
  · simpa [pull,Complex.re_sum] using real_projection len v _ a T U pre
  · simpa [pull,Complex.im_sum] using real_projection len v _ b T U pre

theorem pull_sum (len : n = m+h) (z : Tableau B → ℂ) (hz : Character s m n z) :
    z = ∑ A : {A : Shape m // Valid s A.val B.val},
      ColumnInput.extend len A.property (pull len A.property z) := by
  funext U
  have le : m ≤ n := by omega
  let P := take U le
  have pre : Extends P.2 U := take_extends U le
  have key {D : Shape m} (v : Valid s D.val B.val) (T : Tableau D)
      (nz : vector v len T U ≠ 0) : P = ⟨D,T⟩ :=
    take_eq U le T (vector_prefix v len T U nz)
  rw [Finset.sum_apply]
  by_cases v : Valid s P.1.val B.val
  · let I : {A : Shape m // Valid s A.val B.val} := ⟨P.1,v⟩
    rw [Fintype.sum_eq_single I]
    · change z U = ColumnInput.extend len v (pull len v z) U
      rw [ColumnInput.extend,Fintype.sum_eq_single P.2]
      · exact (pull_at len v z hz _ _ pre).symm
      · intro T ne
        by_cases a : vector v len T U = 0
        · simp [a]
        have same : (⟨P.1,T⟩ : SignedInduction.Path m) = ⟨P.1,P.2⟩ := (key v T a).symm
        exact (ne (eq_of_heq (Sigma.mk.inj same).2)).elim
    · intro J ne
      apply Finset.sum_eq_zero
      intro T _
      by_cases a : vector J.property len T U = 0
      · simp [a]
      exact (ne (Subtype.ext (congrArg Sigma.fst (key _ T a)).symm)).elim
  · have zero : z U = 0 := by_contra fun nz => v (valid_last len z hz _ _ pre nz)
    rw [zero]
    symm
    apply Finset.sum_eq_zero
    intro J _
    apply Finset.sum_eq_zero
    intro T _
    by_cases a : vector J.property len T U = 0
    · simp [a]
    exact (v (by rw [congrArg Sigma.fst (key _ T a)];exact J.property)).elim

end Fourier.Young.Cut.Panel
