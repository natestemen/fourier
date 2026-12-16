import Fourier.PaddedBranch
import Fourier.PieriRatios
import Fourier.PieriWeights
import Fourier.StripTelescoping

/-!
# From one-box branching factors to the unequal-boundary matrix

For each legal corner the normalized entry of the diagram table has
the signed-strip spectator product predicted by the Young move. The
star keeps only the row factor. Padding can include an extra emitted
row even when the old register has no slot for that row.
-/

noncomputable section
namespace Fourier.Young.PieriWeights
open Contents PieriDetour PieriGaps DiagramWindow
open Boundary.Nodes.Window SignedWindow.Data Triangular
open scoped Classical Matrix

variable {κ L ν μ : YoungDiagram} {a b : Cell} {n : ℕ}

theorem row_residue (pad : ν.rowLen n = 0) (strip : Horizontal L ν)
    (out : Horizontal L μ) (e : Adds ν μ b) (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).normalized.row r = rowWeight L ν μ b := by
  have gaps (d) (hd : d ∈ ν.cells \ L.cells) : content b - content d ≠ 0 := by
    rcases row_distance e out hd with h | h <;> linarith
  have prod := StripTelescoping.row strip pad (content b) gaps
    (fun i => row_gap e le_rfl (single e) i.val)
  change Real.sqrt ((paddedTable n L ν).fullRowSq r) = _
  rw [PieriRatios.row e strip.1 out r hr, ← prod, padded_row_sq pad e r (row_coord e r hr),
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (alpha_pos ν μ).le, rowWeight,
    Real.sqrt_prod _ (fun d hd => (row_pos e out hd).le)]

theorem col_residue (pad : ν.rowLen n = 0) (strip : Horizontal L ν)
    (old : Horizontal κ ν) (e : Adds κ L a) (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).normalized.col i.succ = colWeight κ L ν a := by
  have gaps (d) (hd : d ∈ ν.cells \ L.cells) : content a - content d ≠ 0 := by
    rcases col_distance e old hd with h | h <;> linarith
  have prod := StripTelescoping.col strip pad (content a) gaps
    (fun j => col_gap e le_rfl (single e) j.val)
  have zero : L.rowLen n = 0 := Nat.eq_zero_of_le_zero ((contained.mp strip.1 n).trans_eq pad)
  change Real.sqrt ((paddedTable n L ν).fullColSq i.succ) = _
  rw [PieriRatios.col e strip.1 old i hi, ← prod, padded_col_sq zero e i.succ (col_coord e i hi),
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (inv_nonneg.mpr (alpha_pos κ L).le), colWeight,
    Real.sqrt_prod _ (fun d hd => (col_pos e old hd).le)]

theorem old_entry (pad : ν.rowLen n = 0) (strip : Horizontal L ν)
    (old : Horizontal κ ν) (out : Horizontal L μ) (e : Adds κ L a) (f : Adds ν μ b)
    (r : Fin (n+1)) (hr : r.val = b.1) (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).normalized.particle r i.succ =
      ((rowWeight L ν μ b * colWeight κ L ν a / (content b - content a) : ℝ) : ℂ) := by
  let t := (paddedTable n L ν).normalized
  have fr : ¬t.forceOut r := PieriRatios.free_row f strip.1 out r hr
  have fc : ¬t.forceIn i.succ := PieriRatios.free_col e strip.1 old i hi
  have nf : t.p i.succ ≠ some (t.q r) := fun h => fr ⟨_,h⟩
  have hp : t.p i.succ = some (content a) := col_coord (ν := ν) e i hi
  have hq : t.q r = content b := row_coord (L := L) f r hr
  rw [particle, Matrix.of_apply, if_neg nf, if_neg (not_or.mpr ⟨fr,fc⟩),
    row_residue pad strip out f r hr, col_residue pad strip old e i hi, hp, hq]
  simp only [bare, div_eq_mul_inv, mul_assoc]

theorem star_entry (pad : ν.rowLen n = 0) (strip : Horizontal L ν)
    (out : Horizontal L μ) (f : Adds ν μ b) (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).normalized.particle r 0 = (rowWeight L ν μ b : ℂ) := by
  let t := (paddedTable n L ν).normalized
  have fr : ¬t.forceOut r := PieriRatios.free_row f strip.1 out r hr
  have hp : t.p 0 = none := rfl
  have fc : ¬t.forceIn 0 := by rintro ⟨j,h⟩; rw [hp] at h; contradiction
  have nf : t.p 0 ≠ some (t.q r) := fun h => fr ⟨_,h⟩
  have unit : t.col 0 = 1 := by
    simp [t, normalized, fullColSq, columnSign, colGap, paddedTable, reducedGap, gap]
  rw [particle, Matrix.of_apply, if_neg nf, if_neg (not_or.mpr ⟨fr,fc⟩),
    row_residue pad strip out f r hr, unit, hp]
  simp [bare]

/-- One more row restores a stationary wire. The last row of the
emitted shape need not fit into the shorter input list. -/
theorem extra_row (lower : L.rowLen n = 0) (upper : ν.rowLen (n+1) = 0) :
    Deletion (paddedTable (n+1) L ν) (paddedTable n L ν) Fin.castSucc := by
  refine ⟨Fin.castSucc_injective _, (strict_rows ν _).injective, padded_cols L ν,
    fun _ => rfl, ?_, ?_⟩
  · intro i
    cases i using Fin.cases <;> rfl
  · intro j hj
    cases j using Fin.lastCases with
    | cast i => exact (hj ⟨i,rfl⟩).elim
    | last =>
      change some ((L.rowLen n : ℝ) - n - 1) = some ((ν.rowLen (n+1) : ℝ) - ((n+1 : ℕ) : ℝ))
      rw [lower, upper]
      push_cast
      congr 1
      ring

theorem padded_old (lower : L.rowLen n = 0) (upper : ν.rowLen (n+1) = 0)
    (strip : Horizontal L ν) (old : Horizontal κ ν) (out : Horizontal L μ)
    (e : Adds κ L a) (f : Adds ν μ b) (r : Fin (n+1)) (hr : r.val = b.1)
    (i : Fin n) (hi : i.val = a.1) :
    (paddedTable n L ν).normalized.particle r i.succ =
      ((rowWeight L ν μ b * colWeight κ L ν a / (content b - content a) : ℝ) : ℂ) := by
  rw [← (extra_row lower upper).particle]
  exact old_entry upper strip old out e f r.castSucc hr i.castSucc hi

theorem padded_star (lower : L.rowLen n = 0) (upper : ν.rowLen (n+1) = 0)
    (strip : Horizontal L ν) (out : Horizontal L μ) (f : Adds ν μ b)
    (r : Fin (n+1)) (hr : r.val = b.1) :
    (paddedTable n L ν).normalized.particle r 0 = (rowWeight L ν μ b : ℂ) := by
  rw [← (extra_row lower upper).particle]
  exact star_entry upper strip out f r.castSucc hr

end Fourier.Young.PieriWeights
