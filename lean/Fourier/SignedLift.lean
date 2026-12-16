import Fourier.SignedWeights
import Fourier.StripOrders

/-!
# The signed column lift respects old adjacent actions

Apply the normalized strip embedding to an arbitrary vector in a
Young block, then apply a permutation on the larger block. An adjacent
character on the old positions is preserved at the corresponding image
positions. The proof allows invalid strips, which give the zero map.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.SignedInduction
open Contents Strip StripSeed PieriDetour PieriProjection Equiv

variable {m n : ℕ} {A : Shape m} (s : Orientation) (B : Shape n)
  (X : Tableau A → ℝ) (p : GroupN n)

def lift : Tableau B → ℝ :=
  fun U => ∑ W, entry s W U p * X W

theorem lift_action (q : GroupN n) :
    (representation n).rep B q *ᵥ lift s B X p = lift s B X (q*p) := by
  have single (W : Tableau A) :
      (representation n).rep B q *ᵥ (fun U => entry s W U p) = fun U => entry s W U (q*p) := by
    by_cases v : Valid s A.val B.val
    · simp only [entry,dif_pos v,column,(representation n).mul,← Matrix.mulVec_mulVec,
        Matrix.mulVec_smul]
    · simp only [entry,dif_neg v]
      exact Matrix.mulVec_zero _
  have form (p : GroupN n) :
      lift s B X p = ∑ W, X W • (fun U => entry s W U p) := by
    funext U
    simp only [lift,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,mul_comm]
  rw [form,form,Matrix.mulVec_sum]
  exact Finset.sum_congr rfl fun W _ => by rw [Matrix.mulVec_smul,single]

private theorem empty_vector (v : Valid s A.val A.val) (W U : Tableau A) :
    vector (κ := A) (ν := A) v (show m = m+0 from rfl) W U = if W = U then 1 else 0 := by
  split
  · subst U
    obtain ⟨σ,l,h⟩ := ordered_surjective (κ := A) (ν := A) v
      (show m = m+0 from rfl) W W (fun i j e => congrArg W.box (Fin.ext e))
    conv_lhs => arg 4; rw [← h]
    rw [ordered_coeff]
    have eq : σ = 1 := Subsingleton.elim _ _
    cases s <;> simp [Orientation.coeff,H,Triangular.V,Triangular.root,eq]
  · rename_i he
    by_contra nz
    apply he
    exact Tableau.ext fun i => (vector_prefix (κ := A) (ν := A) v
      (show m = m+0 from rfl) W U nz i i rfl).symm

private theorem lift_base (C : Shape m) (v : Valid s C.val C.val) (Y : Tableau C → ℝ) :
    lift s C Y 1 = normalization C.val C.val • Y := by
  funext U
  simp only [lift,entry_valid (κ := C) (ν := C) v (show m = m+0 from rfl),
    column,(representation m).one,Matrix.one_mulVec,Pi.smul_apply,smul_eq_mul,
    empty_vector s v,mul_ite,mul_one,mul_zero,ite_mul,zero_mul]
  simp

private theorem lift_branch {C : Shape (n+1)} {b : Cell} (le : m ≤ n)
    (f : Adds B.val C.val b) :
    branch (ν := B) (μ := C) f.le (lift s C X 1) =
      weight s A.val A.val B.val C.val • lift s B X 1 := by
  funext U
  have eq (W : Tableau A) :
      entry s W (addLast (ν := C) f.le U) 1 =
        weight s A.val A.val B.val C.val * entry s W U 1 := by
    simpa only [fixLast_one] using entry_star s le f W U 1
  simp only [branch,lift,eq,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_assoc]


theorem lift_signed (le : m ≤ n) (i j : Fin m) (adj : i.val + 1 = j.val)
    (d : ℝ) (signed : generator A i j *ᵥ X = d • X) :
    generator B (i.castLE le) (j.castLE le) *ᵥ lift s B X 1 =
      d • lift s B X 1 := by
  induction n, le using Nat.le_induction with
  | base =>
    by_cases v : Valid s A.val B.val
    · have eq : A = B := Subtype.ext (YoungDiagram.ext
        (Finset.eq_of_subset_of_card_le (YoungDiagram.cells_subset_iff.mpr v.le)
          (show B.val.card ≤ A.val.card by rw [A.property,B.property])))
      subst B
      change generator A i j *ᵥ lift s A X 1 = _
      rw [lift_base s A v,Matrix.mulVec_smul,signed,smul_comm]
    · have zero : lift s B X 1 = 0 := by
        funext U
        simp [lift,entry,v]
      rw [zero,Matrix.mulVec_zero,smul_zero]
  | succ n le ih =>
    funext U
    let C := (take U (Nat.le_succ n)).1
    let V := (take U (Nat.le_succ n)).2
    have f : Adds C.val B.val (U.box (Fin.last n)) := by
      have hf := take_adds U (le_refl (n+1))
      rw [take_full] at hf
      exact hf
    have eq : U = addLast (ν := B) f.le V := by
      apply Tableau.ext_prefix
      intro a
      rw [addLast_box]
      exact take_extends U (Nat.le_succ n) a.castSucc a rfl
    have act := branch_action (ν := C) (μ := B) f.le
      (swap (i.castLE le) (j.castLE le)) (lift s B X 1)
    rw [fixLast_swap,representation_swap B (i.castLE le).castSucc (j.castLE le).castSucc adj,
      representation_swap C (i.castLE le) (j.castLE le) adj,
      lift_branch s C X le f,Matrix.mulVec_smul,ih C,smul_comm] at act
    rw [eq]
    have lb := lift_branch s C X le f
    rw [← lb] at act
    exact congrFun act V

theorem lift_image (le : m ≤ n) (i j : Fin m) (adj : i.val + 1 = j.val)
    (d : ℝ) (signed : generator A i j *ᵥ X = d • X) :
    (representation n).rep B (swap (p (i.castLE le)) (p (j.castLE le))) *ᵥ lift s B X p =
      d • lift s B X p := by
  have e :
      (representation n).rep B (swap (i.castLE le) (j.castLE le)) *ᵥ lift s B X 1 =
        d • lift s B X 1 := by
    rw [representation_swap B (i.castLE le) (j.castLE le) adj]
    exact lift_signed s B X le i j adj d signed
  have act := congrArg (fun Y => (representation n).rep B p *ᵥ Y) e
  dsimp only at act
  rw [Matrix.mulVec_smul,Matrix.mulVec_mulVec,← (representation n).mul,
    mul_swap_eq_swap_mul,(representation n).mul,← Matrix.mulVec_mulVec,
    lift_action,mul_one] at act
  exact act

end Fourier.Young.SignedInduction
