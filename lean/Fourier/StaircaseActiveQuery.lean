import Fourier.StaircaseActiveDigits

/-!
# Batching row queries on short axes

Use a direct lookup in the short rows for the first part and a
suffix count in the short columns for the remaining row numbers.
Both lists have public length, even on the empty diagram.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget RectangleSchedule.UnitGrid.Chunks
open Formula

variable {α : Type} {m n k : ℕ} {X : Input α} {D : α → YoungDiagram}

namespace Room
variable (H : Room X m)

theorem short (H : Room X m) : ambient m ≤ X.cap := (Nat.le_add_right _ _).trans H.room
theorem below (H : Room X m) {v : ℕ} (h : v ≤ m) : v < 2^X.width :=
  h.trans_lt (by have := H.space;omega)

def indices (H : Room X m) : X.Has (fun _ => fun i : Fin (ambient m) => i.val) :=
  X.fixed _ H.short fun i => H.below (i.isLt.le.trans H.upper)

def count (H : Room X m) (short : n ≤ X.cap) :
    X.Has (fun _ => fun _ : Fin n => ambient m) :=
  X.fixed _ short fun _ => H.below H.upper

end Room

structure Axes (X : Input α) (m : ℕ) (D : α → YoungDiagram) where
  fit : ∀ a, (D a).card ≤ m
  rows : X.Has (fun a (i : Fin (ambient m)) => (D a).rowLen i.val)
  cols : X.Has (fun a (i : Fin (ambient m)) => (D a).colLen i.val)

namespace Axes

variable (H : Room X m)

def oriented (D : α → YoungDiagram) (fit : ∀ a, (D a).card ≤ m)
    (data : Reads X.data (fun a => shape m (D a))) (σ : α → Strip.Orientation)
    (sel : ∃ j, ∀ a, X.data a j = Port.vertical (σ a)) :
    Axes X m (fun a => orient (σ a) (D a)) :=
  let h := X.flags (fun a _ => Port.vertical (σ a)) H.short (fun _ => sel)
  let v := H.axes D fit data false
  let w := H.axes D fit data true
  let z := X.zeros H.short
  ⟨fun a => by rw [orient_card];exact fit a,
    h.scalar v w z z (.choose .zero .left .third .right) (by decide) _
      (fun a i => by cases e : σ a <;> simp [e,Formula.value,leg,Port.vertical,orient])
      (fun a _ => H.below ((row_bound _ _).trans (by rw [orient_card];exact fit a))),
    h.scalar v w z z (.choose .zero .left .right .third) (by decide) _
      (fun a i => by cases e : σ a <;> simp [e,Formula.value,leg,Port.vertical,orient])
      (fun a _ => H.below ((col_bound _ _).trans (by rw [orient_card];exact fit a)))⟩

variable (A : Axes X m D) {q : α → Fin n → ℕ} (Q : X.Has q)

def direct (a : α) (i : Fin n) := if q a i < ambient m then (D a).rowLen (q a i) else 0

def shortRows :
    X.Has (direct (m := m) (D := D) (q := q)) :=
  H.indices.scan A.rows Q false _ (by
    intro a i
    let f := fun j : Fin (ambient m) => if q a i = j.val then (D a).rowLen j.val else 0
    change (∑ j, f j) = _
    unfold direct
    split
    · next low =>
      let j : Fin (ambient m) := ⟨q a i,low⟩
      rw [Finset.sum_eq_single j]
      · simp [f,j]
      · intro l _ ne
        exact if_neg (fun h => ne (Fin.ext h.symm))
      · simp
    · next high =>
      exact Finset.sum_eq_zero (fun j _ => if_neg (by omega))) (by
    intro a i
    unfold direct
    split
    · exact H.below ((row_bound _ _).trans (A.fit _))
    · exact Nat.two_pow_pos _)

def suffix (m : ℕ) (D : YoungDiagram) (i : ℕ) :=
  ∑ j : Fin (ambient m), if i < D.colLen j.val then 1 else 0

def tailRows : X.Has (fun a i => suffix m (D a) (q a i)) :=
  A.cols.scan (X.fixed (fun _ => 1) H.short (fun _ => by change 1 < 2^X.width;have := H.space;omega)) Q true _
    (fun a i => rfl) (by
      intro a i
      apply H.below
      apply le_trans _ H.upper
      have h : (∑ _ : Fin (ambient m), (1:ℕ)) = ambient m := by simp
      exact (Finset.sum_le_sum (fun j _ => show (if q a i < (D a).colLen j.val then 1 else 0) ≤ 1
        by split <;> omega)).trans_eq h)

def query : X.Has (fun a i => (D a).rowLen (q a i)) :=
  Q.scalar (H.count Q.short) (A.shortRows H Q) (A.tailRows H Q) (X.zeros Q.short)
    (.choose .left .right .third .fourth) (by decide) _ (by
      intro a i
      simp only [Formula.value,direct,suffix]
      split
      · rfl
      · next high => exact (late_rows (A.fit a) _ (le_of_not_gt high)).symm)
    (fun a _ => H.below ((row_bound _ _).trans (A.fit a)))

end Axes
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
