import Fourier.OpenTransfer

/-!
# Two consecutive normalized signed strips

Fix the outer shapes and a tableau of the lower shape. The midpoint
selects a vector in the upper irreducible block. These vectors have
disjoint supports and unit norm for all choices of the two signs.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.Ribbon
open Contents Strip Young Young.StripSeed Young.SignedInduction

variable {m r N h k : ℕ} {d e : Orientation} {K : Shape m} {B : Shape N}

abbrev Mid (d e : Orientation) (K : Shape m) (B : Shape N) (r : ℕ) :=
  {R : Shape r // Valid d K.val R.val ∧ Valid e R.val B.val}

variable (a : r = m+h) (b : N = r+k) (V : Tableau K) (R : Mid d e K B r)

def state (Y : Tableau B) : ℝ :=
  ∑ W : Tableau R.val, vector R.property.2 b W Y * vector R.property.1 a V W

theorem midpoint (Y : Tableau B) (nz : state a b V R Y ≠ 0) :
    (take Y (show r ≤ N by omega)).1 = R.val := by
  obtain ⟨W,_,hw⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  rw [take_eq Y _ W (vector_prefix R.property.2 b W Y (left_ne_zero_of_mul hw))]

theorem state_at (W : Tableau R.val) (Y : Tableau B) (pre : Extends W Y) :
    state a b V R Y = vector R.property.2 b W Y * vector R.property.1 a V W := by
  refine Finset.sum_eq_single_of_mem W (Finset.mem_univ _) ?_
  intro U _ ne
  by_cases nz : vector R.property.2 b U Y = 0
  · rw [nz,zero_mul]
  have hp := vector_prefix R.property.2 b U Y nz
  exact (ne (Tableau.ext fun i => (hp ⟨i.val,by omega⟩ i rfl).symm.trans
    (pre _ i rfl))).elim

theorem state_norm : ∑ Y, (state a b V R Y) ^ 2 = 1 := by
  have eq (Y : Tableau B) :
      state a b V R Y ^ 2 = ∑ W : Tableau R.val,
        (vector R.property.2 b W Y)^2 * (vector R.property.1 a V W)^2 := by
    rw [sq]
    conv_lhs => lhs; rw [state]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun W _ => ?_
    by_cases hz : vector R.property.2 b W Y = 0
    · simp [hz]
    rw [state_at a b V R W Y (vector_prefix R.property.2 b W Y hz)]
    ring
  simp_rw [eq]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_mul,vector_norm,one_mul]

theorem orthonormal (S : Mid d e K B r) :
    state a b V R ⬝ᵥ state a b V S = if R = S then 1 else 0 := by
  split
  · subst S
    simpa only [dotProduct,sq] using state_norm a b V R
  · rename_i ne
    apply Finset.sum_eq_zero
    intro Y _
    by_contra nz
    have hr := midpoint a b V R Y (left_ne_zero_of_mul nz)
    have hs := midpoint a b V S Y (right_ne_zero_of_mul nz)
    exact ne (Subtype.ext (hr.symm.trans hs))

end Fourier.DiagramWindow.Ribbon
