import Fourier.StaircaseExchangeStorage
import Fourier.StaircaseExchangeHardware

/-!
# Fixed-width layouts for the complete array

All geometries, real lengths and endpoint registers use the same
frontier bank. A header holds the unchanged branch information.
The layout is a concrete embedding, including for an empty cut or
a branch on which the entire array is masked.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks CliffordT

variable {m c q n t : ℕ} {u v : Frame}

structure Fits (m c q : ℕ) (u : Frame) : Prop where
  pending : u.pending.length ≤ 2*c*q
  length : u.boundary.length ≤ 2*c+q
  size : ∀ x : u.Key, ∀ i, (x.shape i).card ≤ m

namespace Fits

theorem start (A : Panel m c q) : Fits m c q A.beginAt := by
  have l : A.rows ≤ 2*c := by unfold Panel.rows;have := A.first;have := A.last;omega
  refine ⟨?_,?_,fun x i => (x.rank_bound (ready_initial A.rows q) i).trans A.size⟩
  · exact (cell_count _ _).trans_le (Nat.mul_le_mul_right _ l)
  · simpa [Panel.beginAt,initial,rows,cols] using l

theorem step (fit : Fits m c q u) (w : Tick m u v) : Fits m c q v := by
  cases w with
  | idle => exact fit
  | cell S =>
    refine ⟨Nat.le_trans (Nat.le_succ S.todo.length) fit.pending,
      (S.step.perm.length_eq.symm.trans_le fit.length),?_⟩
    exact fun x i => (x.rank_bound (S.ready.advance S.step) i).trans S.cap

theorem run {xs : List Array.Slot} (fit : Fits m c q u) (p : Trail m u xs v) :
    Fits m c q v := by
  induction p with
  | done => exact fit
  | cons w _ ih => exact ih (fit.step w)

end Fits

def address (m c q : ℕ) : (w : Tick m u v) → w.Sector → Bits (file m c q)
  | .cell S => Spectators.tags S c q
  | .idle _ => record m c q

theorem address_inj (fit : Fits m c q u) (w : Tick m u v) :
    Function.Injective (address m c q w) := by
  cases w with
  | idle => exact record_inj fit.pending fit.length fit.size
  | cell S =>
    exact Spectators.tags_inj S (Nat.le_trans (Nat.le_succ S.todo.length) fit.pending) fit.length

variable {ι : Type} {U V : ι → Frame}

abbrev Room (m c q : ℕ) (U : ι → Frame) := ∀ i, Fits m c q (U i)

def together {J : ι → Type} {f : ∀ i, J i → Bits n} (h : ι ↪ Bits t)
    (inj : ∀ i, Function.Injective (f i)) : (Σ i, J i) ↪ Bits (t+n) where
  toFun z := Fin.append (h z.1) (f z.1 z.2)
  inj' := by
    rintro ⟨i,x⟩ ⟨j,y⟩ eq
    obtain ⟨b,e⟩ := Binary.pieces eq
    change h i = h j at b
    obtain rfl := h.injective b
    exact congrArg (Sigma.mk i) (inj i e)

def place (n : ℕ) (h : ι ↪ Bits t) (fit : Room m c q U) : Layout U (n+(t+file m c q)) :=
  let e := together (J := fun i => (U i).Key) (f := fun _ => record m c q) h
    (fun i => record_inj (fit i).pending (fit i).length (fit i).size)
  ⟨fun i => Fin.append (fun _ : Fin n => false) (e i),
    fun _ _ eq => e.injective (Binary.pieces eq).2⟩

def labels (h : ι ↪ Bits t) (fit : Room m c q U) (T : Row m U V) :
    T.Sector ↪ Bits (t+file m c q) :=
  together (J := fun i => (T i).Sector) (f := fun i => address m c q (T i)) h
    (fun i => address_inj (fit i) (T i))

theorem next_room (fit : Room m c q U) (T : Row m U V) : Room m c q V :=
  fun i => (fit i).step (T i)

theorem last_room {xs : List Array.Slot} (fit : Room m c q U) (A : Lines m U xs V) :
    Room m c q V := fun i => (fit i).run (A i)

end Fourier.Staircase.Exchange.OpenRun
