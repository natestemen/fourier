import Fourier.StaircaseActiveMasks

/-!
# Recovering the midpoint and the consumed bit

Read the occupancy array at its free keys, returning zero for a
blocked key. Forced positions are supplied by the endpoint inequality.
A single row query per column then recovers the short column axis.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Exterior FiniteExterior

variable {n h : ℕ} {R S M : YoungDiagram} {a : Plan}

def amount (v : Fin n → ℕ) (mask : Bits n) (k : ℕ) :=
  ∑ i, if v i = k then (mask i).toNat else 0

theorem lookup {f : ℕ → Prop} {v : Fin n → ℕ} (h : Ordered f v) (g : ℕ → Bool)
    {k : ℕ} (pos : 0 < k) :
    amount v (g ∘ v) k = if f k then (g k).toNat else 0 := by
  unfold amount
  by_cases t : f k
  · obtain ⟨i,rfl⟩ := (h.keys k pos).mpr t
    rw [if_pos t,Finset.sum_eq_single i]
    · simp
    · intro j _ ne
      exact if_neg fun eq => ne (h.once i j pos eq.symm).symm
    · simp
  · rw [if_neg t]
    exact Finset.sum_eq_zero fun i _ => if_neg fun eq => t ((h.keys _ pos).mp ⟨i,eq⟩)

variable (c : Compatible R S) (le : Port.Tail.fixed c ≤ h) (w : (window c).Placement a)

def columnValue (P : (window c).In h) :=
  amount (Ordered.line (column c) (2^a.height)) (leftBits c le w P)

def rowValue (Q : (window c).Out h) :=
  amount (Ordered.line (row c) (2^a.height)) (rightBits c le w Q)

theorem test_bit (P : Prop) [Decidable P] : (decide P).toNat = if P then 1 else 0 := by
  by_cases e : P <;> simp [e]

theorem read_star (P : (window c).In h) : columnValue c le w P 1 = (star c P).toNat := by
  rw [columnValue,column_mask,lookup (column_order c (n := 2^a.height) ((input_cap c w).trans a.covered))
    _ (by decide),if_pos (show columnTest R S (1-1) from Or.inl rfl)]
  rfl

theorem valley_rows (P : (window c).In h) (i : ℕ) :
    (DiagramWindow.incoming c h P).val.rowLen i =
      R.rowLen i - (if S.rowLen i < R.rowLen i then 1 else columnValue c le w P (i+2)) := by
  let K := (DiagramWindow.incoming c h P).val
  change K.rowLen i = _
  have v := vertical_iff.mp (DiagramWindow.incoming c h P).property.1 i
  have b := horizontal_iff.mp (DiagramWindow.incoming c h P).property.2.1 i
  change K.rowLen i ≤ _ ∧ _ ≤ K.rowLen i + 1 at v
  change K.rowLen i ≤ _ ∧ _ ≤ K.rowLen i at b
  rw [columnValue,column_mask,lookup (column_order c (n := 2^a.height) ((input_cap c w).trans a.covered))
    _ (by omega)]
  change _ = R.rowLen i - (if _ then 1 else if columnTest R S (i+2-1) then
    (columnRule R K (star c P) (i+2)).toNat else 0)
  simp only [columnRule,columnTest,show i+2-1 = i+1 by omega,Nat.add_sub_cancel,
    Nat.succ_ne_zero,Nat.succ.injEq,↓reduceIte,false_or,test_bit]
  split_ifs <;> omega

theorem peak_rows (Q : (window c).Out h) (i : ℕ) :
    (DiagramWindow.outgoing c h Q).val.rowLen i =
      S.rowLen i + (if S.rowLen i < R.rowLen i then 1 else rowValue c le w Q (i+1)) := by
  let T := (DiagramWindow.outgoing c h Q).val
  change T.rowLen i = _
  have v := vertical_iff.mp (DiagramWindow.outgoing c h Q).property.2.1 i
  have b := horizontal_iff.mp (DiagramWindow.outgoing c h Q).property.1 i
  change S.rowLen i ≤ T.rowLen i ∧ T.rowLen i ≤ S.rowLen i + 1 at v
  change R.rowLen i ≤ T.rowLen i ∧ _ at b
  have high : i = 0 ∨ T.rowLen i ≤ R.rowLen (i-1) := by
    cases i with
    | zero => exact .inl rfl
    | succ i => exact .inr (horizontal_iff.mp (DiagramWindow.outgoing c h Q).property.1 i).2
  rw [rowValue,row_mask,lookup (row_order c (n := 2^a.height) (w.size.trans a.covered)) _ (by omega)]
  change _ = S.rowLen i + (if _ then 1 else if rowTest R S (i+1-1) then
    (rowRule S T (i+1)).toNat else 0)
  simp only [rowRule,rowTest,Nat.add_sub_cancel,Nat.succ_pos,true_and,test_bit]
  split_ifs <;> omega

theorem cell_iff (D : YoungDiagram) (i j : ℕ) :
    j < D.rowLen i ↔ i < D.colLen j := by
  rw [← YoungDiagram.mem_iff_lt_rowLen,← YoungDiagram.mem_iff_lt_colLen]

theorem column_bounds (h : Horizontal R S) (j : ℕ) :
    R.colLen j ≤ S.colLen j ∧ S.colLen j ≤ R.colLen j + 1 := by
  have v := vertical_iff.mp (Young.TransposeBranch.vertical h) j
  simpa only [YoungDiagram.rowLen_transpose] using v

theorem valley_cols (h : Horizontal M S) (j : ℕ) :
    M.colLen j = S.colLen j - (decide (M.rowLen (S.colLen j-1) ≤ j)).toNat := by
  have := column_bounds h j
  have k := cell_iff M (S.colLen j-1) j
  rw [test_bit]
  split_ifs <;> omega

theorem peak_cols (h : Horizontal R M) (j : ℕ) :
    M.colLen j = R.colLen j + (decide (j < M.rowLen (R.colLen j))).toNat := by
  have := column_bounds h j
  have k := cell_iff M (R.colLen j) j
  rw [test_bit]
  split_ifs <;> omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
