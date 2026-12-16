import Fourier.RowStrip

/-!
# An arbitrary number of rows in one signed induction column

Every extension has one old strip and either zero or one hit. The
input is the superposition of their independent placement records.
The output reads its own prefixes, so the product includes no
auxiliary sum over intermediate diagrams. The proof uses the actual
singleton sweeps and holds at every pair of terminal tableaux.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open Contents Strip Young Young.StripSeed Young.SignedInduction

/-- A sequence of physical rows beginning at an arbitrary open cut.
The active row width h includes the current hit, when present. -/
inductive RowPath (s : Orientation) {z : ℕ} (A : Shape z) (a : ℕ) :
    {M : ℕ} → Shape M → ℕ → Type where
  | nil : RowPath s A a A a
  | snoc {m M n k h : ℕ} {K : Shape m} {R : Shape M}
      (rows : RowPath s A a K n) (len : M = m+k)
      (old : Valid (dualSign s) K.val R.val) (hit : h = k ∨ h = k+1) :
      RowPath s A a R (n+h)

/-- One coefficient is determined by exactly four physical diagrams. -/
structure Face where
  width : ℕ
  valley : YoungDiagram
  left : YoungDiagram
  right : YoungDiagram
  peak : YoungDiagram

def Face.coeff (s : Orientation) (c : Face) :=
  OpenCell.coefficient s c.width c.valley c.left c.right c.peak

namespace RowPath

variable {z a M N : ℕ} {A : Shape z} {R : Shape M} {s : Orientation}
  (x : ColumnInput A a)

theorem fit (rows : RowPath s A a R N) (start : z ≤ a) : M ≤ N := by
  induction rows with
  | nil => exact start
  | snoc rows len old hit ih => omega

def input : {M N : ℕ} → {R : Shape M} → RowPath s A a R N → ColumnInput R N
  | _, _, _, .nil => x
  | _, _, _, .snoc rows len v hit =>
    (input rows).push len v _ ((rows.snoc len v hit).fit x.start)

def faces : {M N : ℕ} → {R : Shape M} → RowPath s A a R N →
    {B : Shape N} → Tableau B → List Face
  | _, _, _, .nil, _, _ => []
  | _, _, _, @RowPath.snoc _ _ _ _ _ _ n _ h K R rows _ _ _, B, Y =>
    let U := take Y (Nat.le_add_right n h)
    faces rows U.2 ++ [⟨h,K.val,R.val,U.1.val,B.val⟩]

def emitted : {M N : ℕ} → {R : Shape M} → RowPath s A a R N →
    {B : Shape N} → Tableau B → ℂ
  | _, _, _, .nil, _, _ => 1
  | _, _, _, @RowPath.snoc _ _ _ _ _ _ n _ h _ _ rows _ _ _, _, Y =>
    let U := take Y (Nat.le_add_right n h)
    emitted rows U.2 * (OpenCell.suffix (dualSign s) U.2 Y : ℂ)

def incoming : {M N : ℕ} → {R : Shape M} → RowPath s A a R N →
    {B : Shape N} → Tableau B → ℂ
  | _, _, _, .nil, _, Y => x.eval s Y
  | _, _, _, @RowPath.snoc _ _ _ _ _ _ n _ h _ _ rows _ _ _, _, Y =>
    incoming rows (take Y (Nat.le_add_right n h)).2

theorem grows (rows : RowPath s A a R N) : a ≤ N := by
  induction rows with
  | nil => rfl
  | snoc _ _ _ _ ih => exact ih.trans (Nat.le_add_right _ _)

theorem take_take {B : Shape N} (Y : Tableau B) {i j : ℕ} (hi : i ≤ j) (hj : j ≤ N) :
    take (take Y hj).2 hi = take Y (hi.trans hj) := by
  symm
  apply take_eq
  intro u w e
  let t : Fin j := ⟨w.val,lt_of_lt_of_le w.isLt hi⟩
  exact (take_extends Y hj u t e).trans (take_extends (take Y hj).2 hi t w rfl)

theorem incoming_eq (rows : RowPath s A a R N) {B : Shape N} (Y : Tableau B) :
    rows.incoming x Y = x.eval s (take Y rows.grows).2 := by
  induction rows with
  | nil => rw [incoming, take_full]
  | snoc rows len old hit ih => rw [incoming, ih, take_take]

def tileProduct (rows : RowPath s A a R N) {B : Shape N} (Y : Tableau B) :=
  ((rows.faces Y).map (Face.coeff s)).prod

theorem eval (rows : RowPath s A a R N) {B : Shape N} (Y : Tableau B) :
    (rows.input x).eval s Y = rows.emitted Y * rows.tileProduct Y * rows.incoming x Y := by
  induction rows with
  | nil => simp [input,emitted,tileProduct,faces,incoming]
  | @snoc m M n k h K R rows len old hit ih =>
    rw [input, ColumnInput.eval_push _ len old _ _ _ (take_extends Y (Nat.le_add_right n h)),
      ih, emitted, incoming]
    simp only [tileProduct, faces, List.map_append, List.map_cons, List.map_nil,
      List.prod_append, List.prod_cons, List.prod_nil, Face.coeff]
    ring

/-- The result on both tableau indices. No chronological or nonvanishing
condition is placed on the output, and the input cut is arbitrary. -/
theorem sweep (rows : RowPath s A a R N) {r : ℕ} (e : N = M+r) (Q : Tableau R)
    {B : Shape N} (Y Z : Tableau B) :
    Cut.sweepAt e ((rows.input x).prepare e s Q) ⟨B,Y,Z⟩ =
      (Cut.rightAt e s Q Z : ℂ) * (rows.emitted Y * rows.tileProduct Y *
        x.eval s (take Y rows.grows).2) := by
  rw [ColumnInput.sweep, eval, incoming_eq]

end RowPath
end Fourier.DiagramWindow
