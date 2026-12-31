import Fourier.StaircaseEndWire
import Fourier.StaircaseEndPage

/-!
# Moving one cache with one saved run list

The two operations below act on a constant layout. The snapshot retains
one run list only, omitting the rest of the processor and the edge charges.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Sweep.Mobile.MeetingEdge CliffordT Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move

variable {a : FiniteExterior.Plan} {b m r q k : ℕ} {g : Geometry} {f : Frontier} {cs : List Cell}
    (R : Shelf a b r q) (fit : Port.HandOff.count a ≤ m)

abbrev extent (R : Shelf a b r q) (m k : ℕ) := m+R.width+one a+k+storeSize b

def frame (x : Bits (m+R.width)) (s : Bits (one a)) (k : ℕ) (y : Bits (storeSize b)) :
    State (extent R m k) :=
  ket (Fin.append (Fin.append (Fin.append x s) (blank k)) y)

def watch : Fin (one a) ↪ Fin (m+R.width) :=
  (((((left (one a) (one (patch a))).trans (left _ (one a+one (patch a)))).trans
    (left _ (Cauchy.Cuts.Runs.Move.space a))).trans (Source.wires fit)).trans (left m R.width))

def snapshot (k : ℕ) : Circuit (extent R m k) :=
  preserve (storeSize b) (preserve k (write (n := m+R.width) (k := 0) (watch R fit) (Function.Embedding.refl _)
    (replicate _) (le_refl 0)))

theorem snapshot_cost (k : ℕ) : (snapshot R fit k).length ≤ one a := by
  rw [snapshot,preserve_cost,preserve_cost]
  exact (write_cost _ _ _ _).trans (by simp [replicate])

theorem snip (x : Bits m) : Fin.append x (blank 0) = x := by
  funext i
  exact Fin.append_left x (blank 0) i

theorem snapshot_at (x : Bits (m+R.width)) (y : Bits (storeSize b)) :
    eval (snapshot R fit k) (frame R x (blank _) k y) =
      frame R x (x ∘ watch R fit) k y := by
  apply preserve_at
  apply preserve_at
  have eq := write_at (watch R fit) (Function.Embedding.refl _) (replicate _) (le_refl 0)
    x (blank _) (x ∘ watch R fit)
    (fun j miss => (miss ⟨j,rfl⟩).elim) rfl rfl
  rw [snip] at eq
  exact eq

def glide (k : ℕ) (C : Circuit (m+R.width)) : Circuit (extent R m k) :=
  preserve _ (preserve _ (preserve _ C))

theorem glide_cost (k : ℕ) (C : Circuit (m+R.width)) :
    (glide R k C).length = C.length := by simp only [glide,preserve_cost]

theorem glide_at (C : Circuit (m+R.width)) (x z : Bits (m+R.width))
    (s : Bits (one a)) (y : Bits (storeSize b)) (act : eval C (ket x) = ket z) :
    eval (glide R k C) (frame R x s k y) = frame R z s k y :=
  preserve_at _ _ _ y (preserve_at _ _ _ _ (preserve_at _ _ _ s act))

def pending (k : ℕ) : Circuit (extent R m k) :=
  write (((left (bitReserve b) R.total).trans (right m R.width)).trans (left _ (one a)))
    (left _ (Binary.width b (2*b))) (replicate _) (Nat.zero_le k)

theorem pending_cost (k : ℕ) : (pending R (m := m) k).length ≤ bitReserve b := by
  rw [pending]
  exact (write_cost _ _ _ _).trans (by simp [replicate])

theorem pending_at (H : Geometry) (x : g.Cut f cs) (z : Bits m) :
    eval (pending R k) (frame R (Fin.append z (R.record x)) (blank _) k (blank _)) =
      frame R (Fin.append z (R.record x)) (blank _) k (page H b x 0 0) := by
  rw [start]
  apply write_at
  · intro i miss
    change Fin (bitReserve b + Binary.width b (2*b)) at i
    cases i using Fin.addCases with
    | left i => exact (miss ⟨i,rfl⟩).elim
    | right i => rw [Fin.append_right];rfl
  · rfl
  · funext i
    change Fin.append (Fin.append z (R.record x)) (blank (one a))
      ((i.castAdd R.total).natAdd m |>.castAdd (one a)) =
      Fin.append (Store.pending (bitReserve b) x.bits) (blank (Binary.width b (2*b)))
        (i.castAdd _)
    erw [Fin.append_left,Fin.append_right,Shelf.record,Shelf.pack,Fin.append_left,Fin.append_left]

theorem undo {n : ℕ} {x y : State n} {A : Circuit n} (act : eval A x = y) :
    eval (reverse A) y = x := by
  rw [eval_reverse,← act,LinearIsometryEquiv.symm_apply_apply]

end Fourier.Staircase.Profile.EdgeScan.Stream
