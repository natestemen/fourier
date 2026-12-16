import Fourier.GridHilbert
import Fourier.CircuitCode
import Fourier.CircuitSegment

/-!
# Bit-level interfaces of the synchronized grid

The input, output and cut encodings are injections on basis labels.
Each carrier change has the full register as its local input space.
Only the grouped crossing is restricted to the actual signed image.
The final readout accepts an arbitrary output vector with blank memory.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Layout Strip CliffordT

variable {n b q : ℕ} {s : Orientation} {R : Type} [Fintype R] {k : Site b}

def saveStage (sch : Schedule b) (small : n ≤ b) (s : Orientation) (R : Type) [Fintype R] :
    EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] RegisterSpace (startCuts sch small) s R :=
  fromInner (fun x => pack (saveAll sch small s x)) fun x y => by
    simp only [saveAll_eq,pack_inner,wave_inner]

def clearStage (n b : ℕ) (s : Orientation) (R : Type) [Fintype R] :
    RegisterSpace (endCuts n b) s R →ₗᵢ[ℂ] RegisterSpace (endCuts n b) s R :=
  fromInner (fun v => pack (clearAll (unpack v))) fun v w => by
    rw [pack_inner,clearAll_ip,← pack_inner]
    rfl

namespace Round
variable (a : Round n b k) (s : Orientation) (R : Type) [Fintype R]

def launchStage : RegisterSpace a.src s R →ₗᵢ[ℂ] RegisterSpace a.src s R :=
  fromInner (fun v => pack (a.enter (unpack v))) fun v w => by
    rw [pack_inner,a.enter_ip,← pack_inner]
    rfl

def restoreStage : RegisterSpace a.dst s R →ₗᵢ[ℂ] RegisterSpace a.dst s R :=
  fromInner (fun v => pack (a.leave (unpack v))) fun v w => by
    rw [pack_inner,a.leave_ip,← pack_inner]
    rfl

end Round

structure Tape (n b q : ℕ) (s : Orientation) (R : Type) where
  input : Input n R ↪ Bits q
  output : Output n R ↪ Bits q
  internal : (C : Cuts n b) → Register C s R ↪ Bits q

namespace Tape
variable (T : Tape n b q s R)

def reg (C : Cuts n b) := Code.encode (T.internal C)

def saved (C : Cuts n b) := (T.reg C).comp (atCut C s R)
def start := Code.encode T.input
def finish := Code.encode T.output

structure MeetingWords (sch : Schedule b) (a : Round n b k) where
  launch : CliffordT.Segment (T.reg a.src) ((T.reg a.src).comp (a.launchStage s R))
  process : CliffordT.Segment ((T.reg a.src).comp (a.entered s R)) ((T.reg a.dst).comp (a.processed sch s R))
  restore : CliffordT.Segment (T.reg a.dst) ((T.reg a.dst).comp (a.restoreStage s R))

variable {T} {a : Round n b k} {sch : Schedule b}

def MeetingWords.segment (z : T.MeetingWords sch a) : CliffordT.Segment (T.saved a.src) (T.saved a.dst) :=
  ((z.launch.restrict (atCut a.src s R)).thenDo z.process).thenDo
    ((z.restore.restrict (a.processed sch s R)).align rfl (by
      apply LinearIsometry.ext
      intro x
      exact congrArg (T.reg a.dst) (a.left sch s R x)))

variable (T) (sch : Schedule b) {C : Cuts n b} {ks : List (Site b)}

def Rounds {C : Cuts n b} {ks : List (Site b)} : Program n b C ks → Type
  | .done => Unit
  | .next a t => T.MeetingWords sch a × Rounds t

def assemble {C : Cuts n b} {ks : List (Site b)} (t : Program n b C ks) :
    T.Rounds sch t → CliffordT.Segment (T.saved C) (T.saved (endCuts n b)) :=
  match t with
  | .done => fun _ => .skip _
  | .next _ tail => fun z => z.1.segment.thenDo (assemble tail z.2)

structure Passes (small : n ≤ b) where
  save : CliffordT.Segment T.start ((T.reg (startCuts sch small)).comp (saveStage sch small s R))
  middle : T.Rounds sch (program sch small)
  clear : CliffordT.Segment (T.reg (endCuts n b)) ((T.reg (endCuts n b)).comp (clearStage n b s R))
  readout : CliffordT.Segment ((T.reg (endCuts n b)).comp (atOutput n b s R)) T.finish

def goal := T.finish.comp (Young.unitary (R := R) (canonical n)).toLinearIsometry

variable {T sch} {small : n ≤ b}

def Passes.segment (z : T.Passes sch small) : CliffordT.Segment T.start T.goal :=
  let io := (Young.unitary (R := R) (canonical n)).toLinearIsometry
  let beginPass : CliffordT.Segment T.start (T.saved (startCuts sch small)) :=
    z.save.align rfl (by
      apply LinearIsometry.ext
      intro x
      exact congrArg (T.reg _) (congrArg pack (saveAll_eq sch small s x)))
  let endPass : CliffordT.Segment (T.saved (endCuts n b))
      (((T.reg (endCuts n b)).comp (atOutput n b s R)).comp io) :=
    (z.clear.restrict (atCut (endCuts n b) s R)).align rfl (by
      apply LinearIsometry.ext
      intro x
      exact congrArg (T.reg _) (congrArg pack (release_eq (b := b) s x)))
  ((beginPass.thenDo (T.assemble sch _ z.middle)).thenDo endPass).thenDo (z.readout.restrict io)

end Tape

end Fourier.RectangleSchedule.UnitGrid.Chunks
