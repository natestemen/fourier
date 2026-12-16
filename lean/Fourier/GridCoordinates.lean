import Fourier.GridModes
import Fourier.ExteriorRates

/-!
# Concrete grid words for the mixed open cell

Use the same exterior plan at every site, including inactive sites.
Translation by twice the public area handles both negative contents
and the padded bottom row. The precision includes the extra allowance
for nested deletion calls.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow
open FiniteExterior ExteriorRates Layout

def gridPlan (n p r b : ℕ) : Plan :=
  ⟨Nat.sqrt (2*b)+1, 2 + sizeBits n, slotBits n p r + sizeBits n, Nat.succ_pos _⟩

variable {n p r b : ℕ}

theorem grid_encoding (hn : b ≤ 2*n) : Encoding n p r (gridPlan n p r b) := by
  refine ⟨?_,?_,le_rfl⟩
  · simp only [gridPlan]
    have := Nat.sqrt_le_self (2*b)
    omega
  · simp only [gridPlan,sizeBits]
    omega

theorem grid_range (hn : b ≤ 2*n) :
    3*b < 2^(gridPlan n p r b).d := by
  rw [gridPlan,sizeBits,← Nat.add_assoc,Nat.pow_add]
  have := ceilLog_cover (n+1)
  omega

variable {R S : YoungDiagram} (c : Compatible R S)

theorem x_content (i : (window c).X) :
    (window c).nodeX i = (S.rowLen (key c i.val) : ℝ) - key c i.val := by
  change ((↑(S.rowLen (key c i.val)) - ↑(key c i.val) : ℤ) : ℝ) = _
  push_cast
  rfl

theorem y_content (j : (window c).Y) :
    (window c).nodeY j = (R.rowLen (ordinaryRow c j) : ℝ) - key c j.val := by
  obtain ⟨i,hi,he⟩ := (nodes c).col_some j.val _ ((window c).y_eq j)
  have hk : key c j.val = i.val + 1 := congrArg Fin.val hi
  have hr : ordinaryRow c j = i.val := by simp [ordinaryRow,hk]
  rw [← he,hr,hk]
  change ((↑(R.rowLen i.val) - ↑i.val - 1 : ℤ) : ℝ) = _
  push_cast
  ring

theorem row_bound (D : YoungDiagram) (i : ℕ) : D.rowLen i ≤ D.card := by
  rw [YoungDiagram.rowLen_eq_card]
  exact Finset.card_le_card (Finset.filter_subset _ _)

variable (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n)

include hr hs in
theorem slot_le (a : (nodes c).Label) : key c a ≤ 2*b :=
  (active_bound (key_active c a)).trans (by omega)

include hr hs hn in
def gridPlacement (p r : ℕ) : (window c).Placement (gridPlan n p r b) where
  offset := ↑(2*b : ℕ)
  x i := S.rowLen (key c i.val) + 2*b - key c i.val
  y j := R.rowLen (ordinaryRow c j) + 2*b - key c j.val
  x_at i := by
    have h := slot_le c hr hs i.val
    rw [x_content,Nat.cast_sub (by omega),Nat.cast_add]
    ring
  y_at j := by
    have h := slot_le c hr hs j.val
    rw [y_content,Nat.cast_sub (by omega),Nat.cast_add]
    ring
  x_fit i := by
    apply lt_of_le_of_lt _ (grid_range hn)
    have := row_bound S (key c i.val)
    omega
  y_fit j := by
    apply lt_of_le_of_lt _ (grid_range hn)
    have := row_bound R (ordinaryRow c j)
    omega
  size := (free_modes c).trans (Nat.succ_le_succ (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ hs)))

def gridStrict (hr : R.card ≤ b) (hs : S.card ≤ b) (hn : b ≤ 2*n) (p r : ℕ) :
    Fmm.Strict (gridPlan n p r b) (window c).X (window c).Y :=
  (gridPlacement c hr hs hn p r).strict (windowNodes c) (windowWeights c)

theorem grid_blocks (p r : ℕ) :
    (window c).particle.submatrix ((window c).splitRows (windowNodes c))
        ((window c).splitCols (windowNodes c) (windowWeights c)) =
      Matrix.fromBlocks (1 : Matrix (window c).Forced (window c).Forced ℂ) 0 0
        (gridStrict c hr hs hn p r).geom.matrix :=
  (gridPlacement c hr hs hn p r).blocks (windowNodes c) (windowWeights c)

end Fourier.DiagramWindow
