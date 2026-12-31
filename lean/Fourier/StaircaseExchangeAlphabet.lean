import Fourier.StaircaseExchangeCompact
import Fourier.StaircaseSweepSigned

/-!
# Cell changes of encoding on the actual computational labels

The internal walk handles the phases. Its input and output adapters
are tested on single unsigned strings, including the standby string.
No amplitude tests or assumptions on unused strings remain.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT Exterior.Batch Staircase.Cauchy RectangleSchedule RectangleSchedule.Geometry

variable {m N p r n t c q : ℕ} {D : Processor m N p r n}

structure Alphabet (D : Processor m N p r n) where
  empty : Bits n
  blank : D.blank = ket empty
  first : ∀ (S : Sweep.Site m) (z : S.Live), (physicalTile z.val).Source → Bits n
  last : ∀ (S : Sweep.Site m) (z : S.Live), (physicalTile z.val).Target → Bits n
  start : ∀ S z x, (D.engine S).input z x =
    ∑ i, x (S.crossing.incoming ⟨z.val,i⟩) • ket (first S z i)
  finish : ∀ S z x, (D.engine S).output z x =
    ∑ i, x (S.crossing.outgoing ⟨z.val,i⟩) • ket (last S z i)

def string (h : Bits t) (data : Bits n) (bank : Bits (file m c q)) :=
  Fin.append data (Fin.append h bank)

def outer (n m c q : ℕ) (h : Bits t) {g : Geometry} {a : Frontier} {cs : List Cell}
    (x : g.Cut a cs) := string h (fun _ : Fin n => false) (record m c q x)

namespace Alphabet

variable (B : Alphabet D) (c q : ℕ) (h : Bits t) (F : Circuit (n+(t+file m c q)))
    {u v : Frame}

def standby (a : Frame) :=
  ∀ x : a.Key, eval F (ket (outer n m c q h x)) = ket (string h B.empty (record m c q x))

def enter : Tick m u v → Prop
  | .cell S => ∀ (z : S.Live) i, eval F (ket (outer n m c q h (S.crossing.incoming ⟨z.val,i⟩))) =
      ket (string h (B.first S z i) (Spectators.tags S c q z))
  | .idle a => B.standby c q h F a

def leave : Tick m u v → Prop
  | .cell S => ∀ (z : S.Live) i, eval F (ket (outer n m c q h (S.crossing.outgoing ⟨z.val,i⟩))) =
      ket (string h (B.last S z i) (Spectators.tags S c q z))
  | .idle a => B.standby c q h F a

theorem enter_sum (w : Tick m u v) (test : B.enter c q h F w) (x : u.Data) :
    (∑ j, x j • eval F (ket (outer n m c q h j))) =
      ∑ i, Control.embed (Fin.append h (address m c q w i)) n (D.input w x i) := by
  cases w with
  | cell S =>
    refine (S.sum_in (fun j => x j • eval F (ket (outer n m c q h j)))).trans ?_
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [Processor.input,B.start,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,Control.basis]
    exact congrArg (x _ • ·) (test z i)
  | idle a =>
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Processor.input,B.blank,map_smul,Control.basis]
    exact congrArg (x _ • ·) (test i)

theorem leave_sum (w : Tick m u v) (test : B.leave c q h F w) (x : v.Data) :
    (∑ j, x j • eval F (ket (outer n m c q h j))) =
      ∑ i, Control.embed (Fin.append h (address m c q w i)) n (D.output w x i) := by
  cases w with
  | cell S =>
    refine (S.sum_out (fun j => x j • eval F (ket (outer n m c q h j)))).trans ?_
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [Processor.output,B.finish,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,Control.basis]
    exact congrArg (x _ • ·) (test z i)
  | idle a =>
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Processor.output,B.blank,map_smul,Control.basis]
    exact congrArg (x _ • ·) (test i)

end Alphabet
end Fourier.Staircase.Exchange.OpenRun
