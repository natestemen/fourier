import Fourier.SweepCell

/-!
# A signed column through consecutive row strips

The placement record is a product, with one coordinate per row.
A row appends its physical old strip and independently inserts its
possible hit. After preparation the exact singleton suffix acts on
all these choices in superposition. Evaluating a column breaks off
the last row as one four-shape coefficient and its emitted strip.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open Contents Strip Young Young.StripSeed Young.SignedInduction Young.SignedInduction.Stream
open InputStrip (Placement)

structure ColumnInput {m : ℕ} (K : Shape m) (n : ℕ) where
  Index : Type
  finite : Fintype Index
  start : m ≤ n
  perm : Index → GroupN n
  sorted : ∀ i, OldIncreasing m (perm i)
  amp : Index → Tableau K → ℂ

namespace ColumnInput

variable {m M n k h r : ℕ} {s : Orientation} {K : Shape m} {R : Shape M}
  {S : Shape n} {B : Shape (n+h)} (x : ColumnInput K n)

instance : Fintype x.Index := x.finite

def initial (start : m ≤ n) (V : Tableau K) (g : GroupN n) (inc : OldIncreasing m g) :
    ColumnInput K n where
  Index := Unit
  finite := inferInstance
  start := start
  perm _ := g
  sorted _ := inc
  amp _ W := if W = V then 1 else 0

def eval (s : Orientation) (T : Tableau S) : ℂ :=
  ∑ i, ∑ V : Tableau K, (entry s V T (x.perm i) : ℂ) * x.amp i V

theorem eval_initial (start : m ≤ n) (V : Tableau K) (g : GroupN n)
    (inc : OldIncreasing m g) (T : Tableau S) :
    (initial start V g inc).eval s T = (entry s V T g : ℂ) := by
  simp [eval, initial]

def prepare (e : n = m+r) (s : Orientation) (Q : Tableau K) : Cut.Space m r :=
  ∑ i, Cut.signedInput s (Cut.readMask e (x.perm i)) (Cut.atRight Q (x.amp i))

theorem sweep (e : n = m+r) (s : Orientation) (Q : Tableau K) (Y Z : Tableau S) :
    Cut.sweepAt e (x.prepare e s Q) ⟨S,Y,Z⟩ = (Cut.rightAt e s Q Z : ℂ) * x.eval s Y :=
  Cut.sweep_placements e s Q x.perm x.sorted x.amp Y Z

variable (len : M = m+k) (v : Valid (dualSign s) K.val R.val)

def push (h : ℕ) (fit : M ≤ n+h) : ColumnInput R (n+h) where
  Index := x.Index × Placement k h
  finite := inferInstance
  start := fit
  perm i := Placement.run x.start len (x.perm i.1) i.2
  sorted i := Placement.run_old_increasing x.start len (x.perm i.1) i.2 (x.sorted _)
  amp i W := ∑ V : Tableau K,
    ((i.2.weight (dualSign s) * vector v len V W : ℝ) : ℂ) * x.amp i.1 V

theorem eval_push (fit : M ≤ n+h) (T : Tableau S) (Y : Tableau B) (pre : Extends T Y) :
    (x.push len v h fit).eval s Y =
      ((OpenCell.suffix (dualSign s) T Y : ℂ) * OpenCell.coefficient s h K.val R.val S.val B.val) *
        x.eval s T := by
  let b := (OpenCell.suffix (dualSign s) T Y : ℂ) * OpenCell.coefficient s h K.val R.val S.val B.val
  change (∑ i : x.Index × Placement k h, ∑ W : Tableau R,
    (entry s W Y (Placement.run x.start len (x.perm i.1) i.2) : ℂ) *
      ∑ V : Tableau K, ((i.2.weight (dualSign s) * vector v len V W : ℝ) : ℂ) * x.amp i.1 V) = _
  rw [Fintype.sum_prod_type, eval, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  let f (p : Placement k h) (W : Tableau R) (V : Tableau K) :=
    (entry s W Y (Placement.run x.start len (x.perm i) p) : ℂ) *
      ((p.weight (dualSign s) * vector v len V W : ℝ) : ℂ)
  calc
    _ = ∑ V : Tableau K, (∑ p, ∑ W, f p W V) * x.amp i V := by
      simp only [f, Finset.sum_mul, Finset.mul_sum, ← mul_assoc]
      conv_rhs => rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
    _ = b * ∑ V : Tableau K, (entry s V T (x.perm i) : ℂ) * x.amp i V := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun V _ => ?_
      have eq : (∑ p, ∑ W, f p W V) = b * (entry s V T (x.perm i) : ℂ) :=
        OpenCell.sum_cell x.start len v V T (x.perm i) Y pre
      rw [eq,mul_assoc]

theorem sweep_push (fit : M ≤ n+h) (e : n+h = M+r) (Q : Tableau R) (Y Z : Tableau B) :
    let T := take Y (Nat.le_add_right n h)
    Cut.sweepAt e ((x.push len v h fit).prepare e s Q) ⟨B,Y,Z⟩ =
      (Cut.rightAt e s Q Z : ℂ) *
        ((OpenCell.suffix (dualSign s) T.2 Y : ℂ) *
          OpenCell.coefficient s h K.val R.val T.1.val B.val * x.eval s T.2) := by
  rw [sweep, eval_push x len v fit _ _ (take_extends Y (Nat.le_add_right n h))]

end ColumnInput
end Fourier.DiagramWindow
