import Fourier.StaircaseEndCache

/-!
# The single-coordinate query

The classical job uses only two lists of unsigned pairs. The address
and the direction of the difference are fixed at circuit generation.
The output is a single pair of numbers. Reversible evaluation, routing
to the correct field, loops, and cleanup are implemented separately.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Sweep.Mobile.MeetingEdge CliffordT CliffordT.Boolean Cauchy.Cuts.Runs

variable {a : FiniteExterior.Plan} {b m r q k N p t : ℕ} {g H : Geometry} {f : Frontier}
    {cs : List Cell}

def select (a : FiniteExterior.Plan) (b : ℕ) (sw : Bool) (z : ℕ)
    (after before : Bits (one a)) :=
  let u := Lookup.parse a before
  let v := Lookup.parse a after
  Binary.pair b (if sw then Lookup.slot v u b z else Lookup.slot u v b z)

structure Query (a : FiniteExterior.Plan) (b k : ℕ) where
  ask : Bool → Fin (2*b) → Job (one a+one a) (LocalRows.width b)
  price : ∀ sw z, (ask sw z).size ≤ k
  answer : ∀ sw z x y, (ask sw z).program.answer (ask sw z).output (Fin.append x y) =
    select a b sw z.val x y

def direction : RectangleSchedule.Edge → Bool
  | .row _ => true
  | .col _ => false

variable (R : Shelf (allocation N p t b) b r q) (fit : Port.HandOff.count (allocation N p t b) ≤ m)
    (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (P : Query (allocation N p t b) b k)
    (i : Fin f.length) (j : Fin (H.capacity (f.get i)))

def offset : Fin (2*b) :=
  ⟨j.val, j.isLt.trans_le ((Finset.single_le_sum
    (f := fun w => H.capacity (f.get w)) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ i)).trans room)⟩

def query : Circuit (extent R m k) :=
  write (together (watch R fit) (Function.Embedding.refl _)) (destination room i j)
    (P.ask (direction (f.get i)) (offset room i j)) (P.price _ _)

def cost (b k : ℕ) := 30*k+LocalRows.width b

theorem query_cost : (query R fit room P i j).length ≤ cost b k := by
  apply (write_cost _ _ _ _).trans
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (P.price _ _)) _

variable (T : Port.Lists.Format N p t b) (small : b ≤ 2*N) (good : R.Fits g)
    (x : g.Cut f cs)

def adjacent (t' : ℕ) :=
  frame R (R.atVertex fit T (i.val+1) x)
    (R.atVertex fit T i.val x ∘ watch R fit) k (page H b x i.val t')

include small av good in
theorem query_at :
    eval (query R fit room P i j) (adjacent R fit (H := H) (k := k) i T x j.val) =
      adjacent R fit (H := H) (k := k) i T x (j.val+1) := by
  apply write_at
  · exact quiet _ _ _ _
  · exact clear _ _ _ _
  rw [read,P.answer,filled,← Lookup.adjacent_at T fit small av good.limit R x]
  rw [show (offset room i j).val = j.val from rfl]
  generalize j.val = z
  generalize f.get i = e
  cases e <;> rfl

def line : Circuit (extent R m k) := Factor.run (query R fit room P i)

theorem line_cost : (line R fit room P i).length ≤ H.capacity (f.get i) * cost b k := by
  apply (Factor.run_price _ (fun _ => cost b k) (query_cost R fit room P i)).trans
  simp

include small av good in
theorem line_at :
    eval (line R fit room P i) (adjacent R fit (H := H) (k := k) i T x 0) =
      adjacent R fit (H := H) (k := k) i T x (H.capacity (f.get i)) :=
  Factor.run_at _ _ (fun j => query_at R fit av room P i j T small good x)

end Fourier.Staircase.Profile.EdgeScan.Stream
