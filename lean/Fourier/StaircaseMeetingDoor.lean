import Fourier.StaircaseMeetingOuter
import Fourier.StaircaseMeetingUpdate

/-!
# From compact classical jobs to a full ordinary address layout

The encoded old or new singleton cut is read once. A temporary
copy is sufficient for both Boolean directions. This argument also
fixes the public tag and the final permutation of the pending list.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip BandKernel.Transport

variable {n b N p t m k : ℕ} {s : Orientation} {ks : List Cell}
    (W : Tile n)

abbrev First (s : Orientation) := Σ c : W.Segment s, W.Input (W.view c)
abbrev Last (s : Orientation) := Σ c : W.Segment s, W.Output (W.view c)

def incoming (b : ℕ) (z : First W s) : Bits (Position.cutBits b) :=
  (⟨_,_,W.reach⟩ : Position n).encode (W.before s z) b

def outgoing (b : ℕ) (z : Last W s) : Bits (Position.cutBits b) :=
  (⟨_,_,W.finish⟩ : Position n).encode (W.after s z) b

def lowData (d : Orientation) (N p t b : ℕ) (z : First W s) :=
  W.oldBits (W.view z.1) d p t b N z.2

def highData (d : Orientation) (N p t b : ℕ) (z : Last W s) :=
  W.newBits (W.view z.1) d p t (W.roots (W.view z.1)) b N z.2

def marked {α : Type} {q : ℕ} (f : α → W.Segment s) (b : ℕ) (y : α → Bits q) (z : α) :=
  Fin.append (y z) (tag W (f z) b)

structure Codec (s d : Orientation) (N p t b k : ℕ) : Prop where
  takeOld : CanWrite k 1 (incoming W (s := s) b)
    (marked W Sigma.fst b (lowData W d N p t b))
  giveOld : CanWrite k 1 (marked W Sigma.fst b (lowData W d N p t b))
    (incoming W (s := s) b)
  takeNew : CanWrite k 1 (outgoing W (s := s) b)
    (marked W Sigma.fst b (highData W d N p t b))
  giveNew : CanWrite k 1 (marked W Sigma.fst b (highData W d N p t b))
    (outgoing W (s := s) b)

def changeCost (N p t b k : ℕ) := 60*k + externalBits N p t b + 4*Position.cutBits b

variable {W} {d : Orientation} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}
    {ports : Particle.Tagged.data (allocation N p t b) ≤ m}
    {room : externalBits N p t b ≤ Site.fullSize b m} {ε δ : ℝ}

def tape (s : Orientation) (fit : n ≤ b) (q : ℕ) :=
  TapeMap.concrete s fit (show Position.cutBits b ≤ q+Position.cutBits b from Nat.le_add_left _ _)

theorem layout (C : Codec W s d N p t b k)
    (order : ks.Perm (W.cells ++ W.rest))
    (pieces : W.Sections A d fit large ports room s ε δ)
    (width : externalBits N p t b + Position.cutBits b + Position.cutBits b + k ≤ Site.fullSize b m) :
    ∃ L : Mobile.Layout (r := Position.cutBits b) (tape s fit (Site.fullSize b m)) order pieces,
      L.tag = label W s fit ∧ L.enter.cost + L.leave.cost ≤ 2*changeCost N p t b k := by
  have old : Position.cutBits b ≤ Site.fullSize b m + Position.cutBits b := Nat.le_add_left _ _
  obtain ⟨U,pU,u⟩ := Assign.relabel old room width C.takeOld C.giveOld
  obtain ⟨V,pV,v⟩ := Assign.relabel old room width C.takeNew C.giveNew
  refine ⟨⟨label W s fit,U,V,?_,?_⟩,rfl,?_⟩
  · intro av c i
    rw [tape,Adapter.same av W.reach order (W.before s ⟨c,i⟩) fit old]
    exact u ⟨c,i⟩
  · intro c i
    exact v ⟨c,i⟩
  · rw [two_mul]
    exact Nat.add_le_add pU pV

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
