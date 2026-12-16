import Fourier.PanelPull

/-!
# Earlier signed strips survive removing the final one

The transpose of strip insertion intertwines the earlier Young action.
The initial diagram or tableau is retained pointwise.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel
open Contents DiagramWindow Equiv Strip StripSeed SignedInduction RectangleSchedule.Geometry

variable {s t : Orientation} {n m d h a b : ℕ} {A : Shape m} {B : Shape n} {D : Shape d}

private theorem swap_transpose (i j : Fin n) (z w : Tableau B → ℂ) :
    (∑ U, w U * acts B (swap i j) z U) = ∑ U, acts B (swap i j) w U * z U := by
  have eq : ((representation n).rep B (swap i j))ᵀ = (representation n).rep B (swap i j) := by
    rw [← (representation _).inv,swap_inv]
  simp only [acts,Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun U _ => Finset.sum_congr rfl fun T _ => ?_
  rw [show (representation _).rep B (swap i j) T U =
      (representation _).rep B (swap i j) U T from congrFun (congrFun eq U) T]
  ring

private theorem pull_transpose (len : n = m+h) (v : Valid s A.val B.val)
    (z : Tableau B → ℂ) (w : Tableau A → ℂ) :
    (∑ T, w T * pull len v z T) = ∑ U, ColumnInput.extend len v w U * z U := by
  simp only [pull,ColumnInput.extend,Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

private theorem embed_swap (i j : Fin m) (h : ℕ) :
    Prefix.embed (swap i j) h = swap (i.castAdd h) (j.castAdd h) := by
  induction h with
  | zero => rfl
  | succ h ih => rw [Prefix.embed,ih,fixLast_swap]; rfl

theorem pull_earlier (len : n = m+h) (v : Valid s A.val B.val)
    (z : Tableau B → ℂ) (hz : Character t a b z) : Character t a b (pull len v z) := by
  subst n
  intro i j lo hi adj
  have eq (w : Tableau A → ℂ) :
      (∑ T, w T * acts A (swap i j) (pull rfl v z) T) =
      ∑ T, w T * ((t.phase : ℂ) • pull rfl v z) T := by
    rw [swap_transpose,pull_transpose,← extend_prefix,embed_swap,← swap_transpose,
      hz _ _ lo hi adj]
    rw [show (t.phase : ℂ) • pull rfl v z = pull rfl v ((t.phase : ℂ) • z) by
      funext U; simp [pull,Finset.mul_sum,mul_left_comm],pull_transpose]
  funext T
  simpa [Pi.single_apply] using eq (Pi.single T 1)

def Based (T : Tableau D) (z : Tableau B → ℂ) : Prop :=
  ∀ U, z U ≠ 0 → Extends T U

theorem pull_based (len : n = m+h) (v : Valid s A.val B.val)
    (z : Tableau B → ℂ) (T : Tableau D) (hz : Based T z) : Based T (pull len v z) := by
  intro U nz i j same
  obtain ⟨Y,_,hy⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have h : Extends U Y := vector_prefix v len U Y (Complex.ofReal_ne_zero.mp (left_ne_zero_of_mul hy))
  let k : Fin n := ⟨i.val,by omega⟩
  exact (h k i rfl).symm.trans (hz Y (right_ne_zero_of_mul hy) k j same)

end Fourier.Young.Cut.Panel
