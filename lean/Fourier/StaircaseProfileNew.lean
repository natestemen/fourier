import Fourier.StaircaseProfileTrace
import Fourier.StaircaseProfileColumn

/-!
# Physical expansion after the rectangle

The remaining layout operations are exact basis changes. The entry
places the packed edge code next to a blank tape. The exit returns
the two ordinary content words and erases a code recoverable by
the prefix formula. Each record load is tested on every tape value.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Strip Contents RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Chunks.Binary

variable {N p t b m q n : ℕ} {s : Orientation}

def Fits (N p t b q m : ℕ) := space N p t b q (2*b) ≤ Site.fullSize b m
def stage (enough : Fits N p t b q m) (tag : Bits q) (w : page N p t b) :=
  padded enough (blank _) (neutral tag w)

variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)
    (z : (W.place.active Y).Ends) (fit : n ≤ b) (large : b ≤ 2*N)
    (room : externalBits N p t b ≤ Site.fullSize b m)

def newPage {k : ℕ} {B : Shape k} (P S : Tableau B) : State (Site.fullSize b m) :=
  let left := Word.data (sign d false) (2*b) (allocation N p t b).d b P
  let right := Word.data (sign d true) (2*b) (allocation N p t b).d b S
  ket (Staircase.pad room (Fin.append (Fin.append (fields left) (fields right)) (blank _)))

def newTag (b : ℕ) (v : W.Crossed Y A d) : Bits (storeSize b) :=
  Store.code b (bitReserve b) v

structure New (room : externalBits N p t b ≤ Site.fullSize b m) where
  enough : Fits N p t b (storeSize b) m
  layout : Layers W A d N p t b (storeSize b)
  enter : Circuit (Site.fullSize b m)
  exit : Circuit (Site.fullSize b m)
  beginAt : ∀ v, eval enter (supplied b m v) =
    stage enough (newTag W Y A d b v) (empty N p t b)
  stocks : ∀ v, layout.New Y fit large (newTag W Y A d b v) v
  endAt : ∀ v P S, Exit.Readable W Y A d z v P S →
    eval exit (stage enough (newTag W Y A d b v) (newInk W Y A d fit N p t v P S)) =
      newPage d room P S

namespace New
variable {W Y A d z fit large room} (D : New W Y A d z fit large room) (K : Routine)

def pulse :=
  ((Pulse.literal D.enter).thenDo ((D.layout.both fit K).room D.enough)).thenDo
    (Pulse.literal D.exit)

theorem err : (D.pulse K).err =
    ((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp only [pulse,Pulse.err_then,Pulse.err_literal,Pulse.err_room,zero_add,add_zero,Layers.error]

theorem cost {k : ℕ} (paid : D.layout.Priced k) :
    (D.pulse K).gates.length ≤ D.enter.length +
      (W.meeting A d).letters * (k + Step.cost (allocation N p t b) K) + D.exit.length := by
  simp only [pulse,Pulse.length_then,Pulse.length_room,Pulse.gates_literal]
  exact Nat.add_le_add_right (Nat.add_le_add_left (D.layout.cost fit K paid) _) _

theorem basis (v : W.Crossed Y A d) :
    (D.pulse K).exactOp (supplied b m v) =
      ∑ i, W.outgoingProfile Y A d z v i • ket (W.toBits Y d fit large p t z room i) := by
  rw [pulse,Pulse.step,Pulse.step,Pulse.literal_at,Pulse.literal_at,D.beginAt,stage,padded_at,
    D.layout.new_prepare K (D.stocks v) z,map_sum,map_sum]
  change _ = ∑ i, W.outgoingProfile Y A d z v i •
    newPage d room (W.printLabel Y z i).2.1 (W.printLabel Y z i).2.2
  rw [Exit.sum W Y A d z v (fun P S => newPage d room P S)]
  refine Finset.sum_congr rfl fun P _ => ?_
  rw [map_sum,map_sum]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [map_smul,map_smul]
  by_cases h : exitWeight W Y A d z v P S = 0
  · rw [h,zero_smul,zero_smul]
  · exact congrArg (_ • ·) (D.endAt v P S (Exit.readable W Y A d z v P S h))

theorem forward (v : W.Crossed Y A d → ℂ) :
    dist (eval (D.pulse K).gates (recorded b m v))
      (W.newState Y d z fit large room (Wave.synth (W.outgoingProfile Y A d z) v)) ≤
      (((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r) * amplitudeNorm v := by
  rw [← D.err K]
  exact approximate _ _ _ _ (Store.injective (RectangleSchedule.UnitGrid.Slice.Place.end_ready _ _)
    ((W.packed_le Y A d).trans fit) (W.bundle_balance Y A d) (Nat.zero_le _)) (D.basis K)

end New
end Fourier.Staircase.Profile
