import Fourier.SingletonDualCut

/-!
# Local column kernels at an arbitrary common height

A column kernel renames the column ends of pending matches, preserves
every vertex outside its interval, and evaluates the same physical skew
Young word on the reversed local path. The exterior paths are arbitrary
shuffles. In particular this covers both faces of every band rectangle.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip Arbitrary Chunks

variable {n k i j l r u v : ℕ} {a p q : Frontier} {cs : List Cell} {s : Orientation}

theorem Weave.mirror (w : Weave l r u v a) : Weave u v l r (turn a) := by
  have h : (turn a).filterMap rowName = (List.range' u (v-u)).reverse ∧
      (turn a).filterMap colName = List.range' l (r-l) := by
    induction w with
    | nil => simp [turn]
    | @byRow r u v a le _ ih =>
      rw [show turn (row r::a) = turn a ++ [col r] by simp [turn,opposite],
        show r+1-l = r-l+1 by omega]
      simp [rowName,colName,List.range'_1_concat,Nat.add_sub_of_le le]
      exact ih
    | @byCol r u v a lt _ ih =>
      rw [show turn (col u::a) = turn a ++ [row u] by simp [turn,opposite],
        show v-u = v-(u+1)+1 by omega,List.range'_succ]
      simp [rowName,colName]
      exact ih
  exact of_names w.bounds.2 w.bounds.1 h.1 h.2

@[simp] theorem turn_colList (u v : ℕ) : turn (colList u v) = rowList u v := by
  simp [turn,rowList,colList,List.map_reverse,Function.comp_def,opposite]

@[simp] theorem turn_rowList (u v : ℕ) : turn (rowList u v) = colList u v := by
  simp [turn,rowList,colList,Function.comp_def,opposite]

namespace BandKernel
variable (D : BandKernel)

/-- Written in the original coordinates, with no physical reflection of
the exterior registers required. -/
structure ColumnAgree (x y : (grid s).Cut a cs) : Prop where
  marks : ∀ i j, booked x.bits (i,j) = booked y.bits (i,D.rename j)
  shape : ∀ i, i ≤ a.length → D.exterior (a.length-i) → x.shape i = y.shape i

def columnView (x : (grid s).Cut a cs) := D.view (fun i => x.shape (a.length-i))

def columnCoeff (y x : (grid s).Cut a cs) : ℂ :=
  if D.ColumnAgree x y then D.weight (D.columnView y) (D.columnView x) else 0

def columnAct (v : Space s a cs) (y : (grid s).Cut a cs) : ℂ :=
  ∑ x, D.columnCoeff y x * v x

theorem agree_turn (x y : (grid s).Cut a cs) :
    D.Agree (reflected s a cs x) (reflected s a cs y) ↔ D.ColumnAgree x y := by
  let f := Mirror.canonical a cs
  change D.Agree (f.labels s x) (f.labels s y) ↔ _
  constructor
  · intro h
    constructor
    · intro i j
      have e := h.marks j i
      rw [f.booked,f.booked] at e
      exact e
    · intro i hi ext
      have e := h.shape _ ext
      rw [f.shape,f.shape,Nat.sub_sub_self hi] at e
      exact e
  · intro h
    constructor
    · intro j i
      rw [f.booked,f.booked]
      exact h.marks i j
    · intro i ext
      rw [f.shape,f.shape]
      by_cases hi : i ≤ a.length
      · exact h.shape _ (Nat.sub_le ..) (by rw [Nat.sub_sub_self hi];exact ext)
      · rw [Nat.sub_eq_zero_of_le (by omega : a.length ≤ i),x.start,y.start]

theorem columnCoeff_eq (y x : (grid s).Cut a cs) :
    D.coeff (reflected s a cs y) (reflected s a cs x) = D.columnCoeff y x := by
  rw [coeff,columnCoeff,if_congr (D.agree_turn x y) rfl rfl]
  rfl

theorem columnAct_eq (v : Space s a cs) (y : (grid s).Cut a cs) :
    D.act (renameSpace (reflected s a cs) v) (reflected s a cs y) = D.columnAct v y := by
  rw [act,columnAct,← Equiv.sum_comp (reflected s a cs)]
  simp only [columnCoeff_eq,renameSpace_apply,Equiv.symm_apply_apply]

end BandKernel

namespace Slots
variable (A : Slots n k) (s : Orientation) (g : GroupN k)

def ColumnLocal (D : BandKernel) (a : Frontier) : Prop :=
  ∀ ⦃cs⦄ (av : Reachable n a cs) v, A.anyCarrier .columns s av g v = D.columnAct v

theorem common_column (hj : j ≤ n) (lo : Weave j n 0 A.offset p)
    (hi : Weave 0 j (A.offset+k) n q) :
    A.ColumnLocal s g (A.rowBand s hj g).kernel
      (p ++ colList A.offset (A.offset+k) ++ q) := by
  have h := A.common_row s g hj hi.mirror lo.mirror
  have e : A.LocalAt .rows s g (A.rowBand s hj g).kernel
      (turn (p ++ colList A.offset (A.offset+k) ++ q)) := by
    simpa only [turn_append,turn_colList,List.append_assoc] using h
  intro cs av w
  funext x
  rw [A.anyCarrier_turn s av,e av.turn,BandKernel.columnAct_eq]

theorem chunk_column (hi : i ≤ n) (hu : u ≤ A.offset) (hv : A.offset+k ≤ v) (bound : v ≤ n) :
    A.ColumnLocal s g (A.rowBand s hi g).kernel (cut n u v i) := by
  have h := A.common_column s g hi
    (((Weave.cols i hu).prepend_rows hi).prepend_cols (Nat.zero_le u))
    (((Weave.cols 0 bound).prepend_rows (Nat.zero_le i)).prepend_cols hv)
  rw [cut,← colList_join hu ((Nat.le_add_right A.offset k).trans hv),
    ← colList_join (Nat.le_add_right A.offset k) hv]
  simpa only [List.append_assoc] using h

end Slots
end Fourier.RectangleSchedule.UnitGrid
