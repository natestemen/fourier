import Fourier.StaircaseMeetingTasks
import Fourier.StaircaseActivePrice

/-!
# Reconstructing a shelf packet from two short axis arrays

The row number j receives sorting key b-j. Consequently nonzero
keys compact in increasing row order, zero keys pad on the right,
and reversing the subtraction recovers the clipped row number.
Only the two short axes of the larger diagram supply candidates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open Exchange.OpenRun Exchange.OpenRun.Padding.Active
open DiagramWindow YoungDiagram Profile.LocalRows
namespace Rebuild

variable {α : Type} {m k : ℕ} {D E : YoungDiagram}
    {X : Input α} {R S : α → YoungDiagram}

def unsorted (m : ℕ) (D E : YoungDiagram) (i : Fin (Exchange.Budget.ambient m + Exchange.Budget.ambient m)) :=
  let j := candidates m E i - 1
  if D.rowLen j < E.rowLen j then m-j else 0

def key (k m : ℕ) (D E : YoungDiagram) (i : Fin k) :=
  m-index (E.cells \ D.cells) m i.val

theorem compact_rows (v : Horizontal D E) (fit : E.card ≤ m) (room : Nat.sqrt (2*E.card) ≤ k) :
    Compacts (unsorted m D E) (key k m D E) where
  sorted := fun _ _ h => Nat.sub_le_sub_left ((ordered (A := D) fit).monotone h) _
  once i j p e := by
    unfold key at p e
    exact Fin.ext ((ordered (A := D) fit).injective (by omega))
  same t ht := by
    constructor
    · rintro ⟨i,eq⟩
      simp only [unsorted] at eq
      split at eq
      · next hit =>
        obtain ⟨l,f⟩ := cover v room hit m
        exact ⟨l,by rw [key,f,eq]⟩
      · omega
    · rintro ⟨i,eq⟩
      let j := index (E.cells \ D.cells) m i.val
      have low : j < m := Nat.sub_pos_iff_lt.mp (show 0 < m-j from ht.trans_eq eq.symm)
      have mem : j ∈ names (E.cells \ D.cells) := by
        unfold j index at low ⊢
        split at low
        · next p => rw [dif_pos p];exact ((names _).orderIsoOfFin rfl _).property
        · omega
      rw [Profile.LocalRows.rows] at mem
      have hit := (Ribbon.active_iff _ _ _).mp mem
      have drop : Cauchy.Cuts.Runs.Move.Survives E (j+1) :=
        ⟨by omega,Nat.sub_pos_iff_lt.mpr (by
          rw [Nat.add_sub_cancel]
          exact (horizontal_iff.mp v j).2.trans_lt hit)⟩
      obtain ⟨l,hl⟩ := find_drop fit drop
      refine ⟨l,?_⟩
      simp only [unsorted,hl,Nat.add_sub_cancel,if_pos hit]
      exact eq

variable (H : Room X m) (A : Axes X m R) (B : Axes X m S)
    (v : ∀ a, Horizontal (R a) (S a))
    (room : Nat.sqrt (2*m) ≤ k) (small : k ≤ X.cap)

def candidatesAt : X.Has (fun a => unsorted m (R a) (S a)) :=
  let C := (B.candidate H).pred
  let m' := X.fixed (fun _ => m) C.short (fun _ => H.below le_rfl)
  C.scalar (A.query H C) (B.query H C) m' (X.zeros C.short)
    (.choose .right .third (.minus .fourth .left) .zero) (by decide) (fun a => unsorted m (R a) (S a))
    (fun _ _ => rfl) (by
      intro z i
      simp only [unsorted]
      split
      · exact H.below (Nat.sub_le _ _)
      · exact Nat.two_pow_pos _)

def sorted : X.Has (fun a => key k m (R a) (S a)) :=
  (candidatesAt H A B).compact _ small (fun a =>
    compact_rows (v a) (B.fit a) ((Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 (B.fit a))).trans room))

def row (k m : ℕ) (D E : YoungDiagram) (i : Fin k) :=
  min (index (E.cells \ D.cells) m i.val) m

def indices : X.Has (fun a => row k m (R a) (S a)) :=
  let Q := sorted H A B v room small
  let m' := X.fixed (fun _ => m) Q.short (fun _ => H.below le_rfl)
  let z := X.zeros Q.short
  m'.scalar Q z z z (.minus .left .right) (by decide) _
    (fun _ _ => by simp only [Formula.value,key,row];omega)
    (fun _ _ => H.below (min_le_right _ _))

theorem indices_price :
    (indices H A B v room small).price =
      A.rows.price + A.cols.price + B.rows.price + 8*B.cols.price + 65 := by
  let C := (B.candidate H).pred
  change 1 + ((C.price + ((A.query H C).price + ((B.query H C).price + (1+1))) + 1 + 1) + (1+(1+1))) + 1 = _ -- the last scalar includes four literal arrays
  rw [query_price,query_price]
  have g : C.price = B.cols.price + 6 := by
    unfold C
    rw [pred_price]
    exact rfl
  omega

theorem query_index (fit : D.card ≤ m) (i : Fin k) (F : Finset Contents.Cell) :
    D.rowLen (min (index F m i.val) m) = D.rowLen (index F m i.val) := by
  by_cases e : index F m i.val ≤ m
  · rw [min_eq_left e]
  rw [min_eq_right (by omega),missing fit le_rfl,missing fit (by omega)]

end Rebuild
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
