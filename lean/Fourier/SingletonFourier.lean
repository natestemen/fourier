import Fourier.SingletonRouting
import Fourier.FrontierRun

/-!
# The full Young QFT on the square singleton grid

Use the ordinary zero-based permutation matrix for the input. The two
output chains are the shapes of the two tableau prefixes. These explicit
relabelings identify the full closed rectangle with the Young QFT and
also identify its ordered-event realization on every input coordinate.
-/

noncomputable section
open scoped Classical

namespace Fourier.RectangleSchedule.UnitGrid
open Contents Strip Young Geometry Edge Young.StripSeed Triangular

variable {s : Orientation} {n : ℕ}

def rowNumber (T : Inputs s n) (b : Fin n) : ℕ :=
  ∑ a : Fin n, if marked T a b then a.val else 0

theorem rowNumber_eq (T : Inputs s n) (b : Fin n) : rowNumber T b = (selected T b).val := by
  simp [rowNumber,marked_iff]

/-- Extract the row containing the unique one of each column. -/
def readTable (T : Inputs s n) : GroupN n := by
  let f : Fin n → Fin n := fun b => ⟨rowNumber T b, by rw [rowNumber_eq]; exact Fin.isLt _⟩
  have e : f = selected T := funext fun b => Fin.ext (rowNumber_eq T b)
  exact Equiv.ofBijective f (e.symm ▸ (selected T).bijective)

theorem readTable_eq (T : Inputs s n) : readTable T = selected T :=
  Equiv.ext (fun b => Fin.ext (rowNumber_eq T b))

def permutationMatrix (s : Orientation) (p : GroupN n) : Inputs s n :=
  ⟨(tableIndex n n).symm (fun u => decide (p u.2 = u.1)),by
    rw [← input_bits s p,Equiv.symm_apply_apply]
    exact (inputs s n p).property⟩

theorem matrix_eq (s : Orientation) (p : GroupN n) : permutationMatrix s p = inputs s n p := by
  apply Subtype.ext
  change (tableIndex n n).symm _ = _
  rw [← input_bits s p,Equiv.symm_apply_apply]

def inputLabels (s : Orientation) (n : ℕ) : GroupN n ≃ Inputs s n where
  toFun := permutationMatrix s
  invFun := readTable
  left_inv p := by rw [readTable_eq,matrix_eq]; exact (inputs s n).symm_apply_apply p
  right_inv T := by rw [matrix_eq,readTable_eq]; exact (inputs s n).apply_symm_apply T

/-- The actual geometric rectangle on the full permutation and Young
registers, including the empty grid. -/
def transform (s : Orientation) (n : ℕ) : (GroupN n → ℂ) ≃ₗ[ℂ] (Label n → ℂ) :=
  (LinearEquiv.funCongrLeft ℂ ℂ (inputLabels s n).symm).trans
    ((matrix s n).trans (LinearEquiv.funCongrLeft ℂ ℂ (outputs s n)))

theorem transform_apply (s : Orientation) (v : GroupN n → ℂ) (l : Label n) :
    transform s n v l = matrix s n (v ∘ readTable) (chainsOf s l) := rfl

theorem transform_eq (s : Orientation) (n : ℕ) : transform s n = Young.fourier n := by
  ext v l : 2
  rw [transform_apply,show (readTable (s := s) (n := n)) = (inputs s n).symm from
    funext readTable_eq]
  exact fourier_eq s v l

theorem matrix_element (s : Orientation) (p : GroupN n) (B : Shape n) (Y Z : Tableau B) :
    matrix s n (Pi.single (permutationMatrix s p) 1) (chainsOf s ⟨B,Y,Z⟩) =
      ((Real.sqrt ((Fintype.card (Tableau B) : ℝ) / n.factorial) *
        (representation n).rep B p Y Z : ℝ) : ℂ) := by
  have eq : Pi.single (permutationMatrix s p) 1 =
      (Pi.single p 1 : GroupN n → ℂ) ∘ readTable := by
    funext T
    have h : T = permutationMatrix s p ↔ readTable T = p :=
      (inputLabels s n).symm_apply_eq.symm
    simp only [Function.comp_apply,Pi.single_apply]
    exact if_congr h rfl rfl
  rw [eq,← transform_apply,transform_eq,Young.fourier_apply]
  simp [Pi.single_apply]

theorem orders_unique (u v : (grid s).Orders n) : u = v := by
  funext i j
  apply Fin.ext
  have h : j.val < 1 := j.isLt
  omega

private theorem small_coeff {k : ℕ} (bound : k ≤ 1) (d : Orientation)
    (w : Fin k → ℝ) (p : Equiv.Perm (Fin k)) : d.coeff w p = 1 := by
  obtain rfl | rfl : k = 0 ∨ k = 1 := by omega
  · rw [show p = 1 from Subsingleton.elim _ _]
    cases d <;> simp [Orientation.coeff,H,Triangular.V,root,factor]
  · rw [show p = 1 from Subsingleton.elim _ _]
    cases d <;> simp [Orientation.coeff,H,Triangular.V,root,factor]

private theorem small_rest (d : Orientation) (u : Draw 1) (k : ℕ) : Draw.rest d u k = 1 := by
  by_cases h : k < 1
  · obtain rfl : k = 0 := by omega
    rw [Draw.rest_step d u h]
    simp [Draw.rest,Draw.weight]
  · simp [Draw.rest,Finset.Ico_eq_empty_of_le (le_of_not_gt h)]

theorem chart_one {a : Frontier} {cs : List RectangleSchedule.Cell}
    (X : (grid s).Cut a cs) (ω : (grid s).Orders n) : Geometry.coeff X ω = 1 := by
  refine Finset.prod_eq_one fun i _ => ?_
  unfold edgeWeight
  split
  · rename_i t he
    have v := (X.link i (row t) he).1
    have eq : (X.shape i).card + hits X.bits (row t) = (X.shape (i+1)).card + 1 :=
      (X.link i (row t) he).2
    have len := (Nat.add_sub_of_le (size_le v.le)).symm
    erw [Draw.amplitude_eq _ v len,small_rest,small_coeff (by omega),one_mul]
  · rfl

theorem chart_flat {a : Frontier} {cs : List RectangleSchedule.Cell}
    (v : (grid s).Cut a cs → ℂ) : chart n v = fun z => v z.1 := by
  funext z
  change (Geometry.coeff z.1 z.2 : ℂ) * v z.1 = v z.1
  rw [chart_one,Complex.ofReal_one,one_mul]


def oldLabels (s : Orientation) (n : ℕ) :
    (grid s).Ordered n (initial n n) (cells n n) ≃ GroupN n where
  toFun z := readTable (tableEquiv rfl rfl n n z.1)
  invFun p := ⟨(tableEquiv rfl rfl n n).symm (permutationMatrix s p),fun _ _ => 0⟩
  left_inv z := Prod.ext (by
    dsimp only
    rw [show permutationMatrix s (readTable (tableEquiv (g := grid s) rfl rfl n n z.1)) =
        tableEquiv (g := grid s) rfl rfl n n z.1 from (inputLabels _ _).apply_symm_apply _,
      Equiv.symm_apply_apply]) (orders_unique _ _)
  right_inv p := by dsimp only; rw [Equiv.apply_symm_apply]; exact (inputLabels s n).symm_apply_apply p

def newLabels (s : Orientation) (n : ℕ) :
    (grid s).Ordered n (finalPath n n) [] ≃ Label n where
  toFun z := (outputs s n).symm (chainsEquiv _ _ _ z.1)
  invFun l := ⟨(chainsEquiv _ _ _).symm (outputs s n l),fun _ _ => 0⟩
  left_inv z := Prod.ext (by simp) (orders_unique _ _)
  right_inv l := by simp

/-- The ordered local calculation itself has no omitted or auxiliary
subspace when all row and column capacities equal one. -/
theorem ordered_fourier (s : Orientation) (v : GroupN n → ℂ) :
    (schedule n n).product (orderLayer (signs s n)) (v ∘ oldLabels s n) =
      Young.fourier n v ∘ newLabels s n := by
  have h := closed_ordered (signs s n) rfl rfl (v ∘ readTable)
  rw [chart_flat,chart_flat] at h
  refine h.trans ?_
  funext z
  let l := newLabels s n z
  have eq : chainsOf s l = chainsEquiv (grid s) n n z.1 :=
    (outputs s n).apply_symm_apply _
  change matrix s n (v ∘ readTable) (chainsEquiv (grid s) n n z.1) = Young.fourier n v l
  rw [← eq,← transform_apply,transform_eq]

end Fourier.RectangleSchedule.UnitGrid
