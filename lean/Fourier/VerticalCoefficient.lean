import Fourier.PieriWeights
import Fourier.TransposeBranch
import Fourier.VerticalCoordinates
import Fourier.StripSeed

/-!
# Physical vertical coefficients and the transposed horizontal table

The old-letter denominator reverses sign under transposition. Its
minus sign supplies the extra unit in the column cut phase. Counting
the complement of the strict lower tail converts the old-letter
character into the weak upper threshold used in the sweep. The
calculation applies to the actual skew cells in any order.
-/

noncomputable section
namespace Fourier.Young.VerticalCoefficient
open Contents PieriDetour PieriWeights TransposeBranch VerticalPhase Boundary.Nodes Strip StripSeed
open scoped Classical

variable {κ L ν μ : YoungDiagram} {a b : Cell} {h : ℕ}

/-- The threshold registers store physical contents as integers. -/
abbrev coord (d : Cell) : ℤ := code .vertical d

@[simp] theorem cast_coord (d : Cell) : (coord d : ℝ) = content d := rfl

theorem gt_count (incl : L ≤ ν) (b : Cell) :
    (counts L ν).gt (coord b) =
      (((ν.cells \ L.cells).filter fun d => content b < content d).card : ℤ) := by
  unfold counts mass
  dsimp only
  rw [← Finset.sum_sdiff_eq_sub (YoungDiagram.cells_subset_iff.mpr incl)]
  simp only [flag, content, coord, code, Int.cast_lt]
  exact Finset.sum_boole (R := ℤ) (fun d : Cell => coord b < coord d) _

theorem ge_count (incl : L ≤ ν) (a : Cell) :
    (counts L ν).ge (coord a) =
      (((ν.cells \ L.cells).filter fun d => content a ≤ content d).card : ℤ) := by
  unfold counts mass
  dsimp only
  rw [← Finset.sum_sdiff_eq_sub (YoungDiagram.cells_subset_iff.mpr incl)]
  simp only [flag, content, coord, code, Int.cast_le]
  exact Finset.sum_boole (R := ℤ) (fun d : Cell => coord a ≤ coord d) _

private theorem cast_sign (n : ℕ) : ((sign n : ℤ) : ℝ) = (-1 : ℝ)^n := by
  unfold sign
  have h := congrArg (fun x : ℤˣ => ((x : ℤ) : ℝ)) (zpow_natCast (-1 : ℤˣ) n)
  refine h.trans ?_
  simp only [Units.val_pow_eq_pow_val, Int.cast_pow, Units.val_neg, Units.val_one,
    Int.cast_neg, Int.cast_one]

theorem row_phase (incl : L ≤ ν) (b : Cell) :
    (-1 : ℝ)^((ν.cells \ L.cells).filter fun d => content b < content d).card =
      ((sign ((counts L ν).gt (coord b)) : ℤ) : ℝ) := by
  rw [gt_count incl, cast_sign]

private theorem complement (m n : ℕ) :
    (-1 : ℝ)^(m+n) * (-1 : ℝ)^m = (-1 : ℝ)^n := by
  rw [pow_add, mul_comm, ← mul_assoc, ← pow_two, ← pow_mul, mul_comm m 2,
    pow_mul, neg_one_sq, one_pow, one_mul]

/-- The old output character and the strict lower tail give the
opposite of the physical column sign. -/
theorem col_phase (incl : L ≤ ν) (a : Cell) :
    (-1 : ℝ)^(ν.cells \ L.cells).card *
      (-1 : ℝ)^((ν.cells \ L.cells).filter fun d => content d < content a).card =
        -((sign (old (some (coord a)) + (counts L ν).ge (coord a)) : ℤ) : ℝ) := by
  have h := Finset.card_filter_add_card_filter_not (s := ν.cells \ L.cells)
    (fun d => content d < content a)
  simp only [not_lt] at h
  rw [← h, complement, ge_count incl, show old (some (coord a)) = 1 by simp [old, flag]]
  generalize ((ν.cells \ L.cells).filter fun d => content a ≤ content d).card = m
  rw [show (1 : ℤ) + m = ((m+1 : ℕ) : ℤ) by omega, cast_sign, pow_succ]
  ring

/-- Signed physical row for a vertical strip. -/
def row (L ν μ : YoungDiagram) (b : Cell) : ℝ :=
  alpha ν μ * ((-1 : ℝ)^((ν.cells \ L.cells).filter fun d => content b < content d).card *
    ∏ d ∈ ν.cells \ L.cells, Real.sqrt (1 - 1 / (content b - content d)))

/-- Signed physical column, including the character of the smaller
cycle left after cancelling the endpoint transposition. -/
def col (κ L ν : YoungDiagram) (a : Cell) : ℝ :=
  (-1 : ℝ)^(ν.cells \ L.cells).card * (alpha κ L)⁻¹ *
    ((-1 : ℝ)^((ν.cells \ L.cells).filter fun d => content d < content a).card *
      ∏ d ∈ ν.cells \ L.cells, Real.sqrt (1 + 1 / (content a - content d)))

/-- In the star column the row is the entire coefficient. -/
theorem star (incl : L ≤ ν) (μ : YoungDiagram) (b : Cell) :
    row L ν μ b = ((sign ((counts L ν).gt (coord b)) : ℤ) : ℝ) *
      rowWeight L.transpose ν.transpose μ.transpose b.swap := by
  rw [row, rowWeight, alpha_transpose, content_swap, row_product, row_phase incl]
  ring

theorem column (incl : L ≤ ν) (κ : YoungDiagram) (a : Cell) :
    col κ L ν a = -((sign (old (some (coord a)) + (counts L ν).ge (coord a)) : ℤ) : ℝ) *
      colWeight κ.transpose L.transpose ν.transpose a.swap := by
  rw [col, colWeight, alpha_transpose, content_swap, col_product, ← col_phase incl]
  ring

/-- The denominator changes sign as both contents are negated.
No division cancellation or nonzero assumption is needed here. -/
theorem active (incl : L ≤ ν) (κ μ : YoungDiagram) (a b : Cell) :
    row L ν μ b * col κ L ν a / (content b - content a) =
      (((sign ((counts L ν).gt (coord b)) *
        sign (old (some (coord a)) + (counts L ν).ge (coord a)) : ℤˣ) : ℤ) : ℝ) *
      (rowWeight L.transpose ν.transpose μ.transpose b.swap *
        colWeight κ.transpose L.transpose ν.transpose a.swap / (content b.swap - content a.swap)) := by
  rw [star incl, column incl, content_swap, content_swap, Units.val_mul, Int.cast_mul,
    show -content b - -content a = -(content b - content a) by ring, div_neg]
  ring

section Enumeration

variable (v : Valid .vertical L ν) (len : ν.card = L.card + h)

include v len in
theorem card_labels (P : ℝ → Prop) [DecidablePred P] :
    (Finset.univ.filter fun i => P (v.labels len i)).card =
      ((ν.cells \ L.cells).filter fun d => P (content d)).card := by
  rw [Finset.card_filter, Finset.card_filter]
  exact ((v.order len).sum_comp (fun z => if P (content z.val) then 1 else (0 : ℕ))).trans
    (Finset.sum_coe_sort _ (fun d => if P (content d) then 1 else (0 : ℕ)))

/-- Reindex the signed last-box numerator computed in the
representation-theoretic basis by physical spectator cells. -/
theorem last (μ : YoungDiagram) (b : Cell) :
    alpha ν μ * Orientation.vertical.lastNumerator (v.labels len) (content b) =
      row L ν μ b := by
  rw [Orientation.lastNumerator, row, card_labels v len (fun x => content b < x)]
  simp only [Orientation.phase, Orientation.physical, id_eq, neg_div, ← sub_eq_add_neg]
  rw [v.prod_labels len (fun x => Real.sqrt (1 - 1 / (content b - x)))]
  rfl

theorem first (κ : YoungDiagram) (a : Cell) :
    Orientation.vertical.phase ^ h * (alpha κ L)⁻¹ *
      Orientation.vertical.firstNumerator (v.labels len) (content a) = col κ L ν a := by
  have hc : (ν.cells \ L.cells).card = h := by
    rw [Finset.card_sdiff_of_subset (YoungDiagram.cells_subset_iff.mpr v.le)]
    change ν.card - L.card = h
    omega
  rw [Orientation.firstNumerator, col, hc, card_labels v len (fun x => x < content a)]
  simp only [Orientation.phase, Orientation.physical, id_eq, neg_div, sub_neg_eq_add]
  rw [v.prod_labels len (fun x => Real.sqrt (1 + 1 / (content a - x)))]
  rfl

end Enumeration

section Physical

variable {α β : Type} [LinearOrder α] [LinearOrder β] {d : SignedWindow.Data α β}
  (v : d.Physical) (i : β) (j : α)

/-- The star entry with the exact phase convention of the sweep. -/
theorem star_cut (incl : L ≤ ν) (μ : YoungDiagram) (b : Cell)
    (hq : v.q i = coord b) (hp : v.p j = none) :
    row L ν μ b = ((v.cutPhase (counts L ν) i j : ℤ) : ℝ) *
      rowWeight L.transpose ν.transpose μ.transpose b.swap := by
  rw [star incl, SignedWindow.Data.Physical.cutPhase, hq, hp]
  simp [old, flag, sign]

/-- The old-letter entry with both signs combined as in the sweep. -/
theorem active_cut (incl : L ≤ ν) (κ μ : YoungDiagram) (a b : Cell)
    (hq : v.q i = coord b) (hp : v.p j = some (coord a)) :
    row L ν μ b * col κ L ν a / (content b - content a) =
      ((v.cutPhase (counts L ν) i j : ℤ) : ℝ) *
      (rowWeight L.transpose ν.transpose μ.transpose b.swap *
        colWeight κ.transpose L.transpose ν.transpose a.swap / (content b.swap - content a.swap)) := by
  rw [active incl, SignedWindow.Data.Physical.cutPhase, hq, hp]
  rfl

end Physical

end Fourier.Young.VerticalCoefficient
