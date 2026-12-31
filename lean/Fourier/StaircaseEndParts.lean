import Fourier.StaircaseEndControl
import Fourier.StaircaseEndStream

/-!
# Splitting at the deterministic interfaces

The expansion and restoration sweeps are lifted as whole words.
The remaining encoder changes use only wire layouts and a reverse
Boolean evaluation. Splitting a lifted strip pulse also exposes the
permutations surrounding its single fixed sampler.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Joint
open RectangleSchedule RectangleSchedule.Geometry Sweep Sweep.Mobile.MeetingEdge Strip
open CliffordT CliffordT.Synthesis Equiv Wire Stream

variable {n b N p t k h j c r q m l z : ℕ} {H : Geometry} {f : Frontier} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q}
    (I : Install m h R) (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (P : Stream.Query (allocation N p t b) b l)
    (le : extent R h l ≤ Site.fullSize b m)

def traversal :=
  (Reserve.sourceField I.wires).word ((Encoder.source (R := R) (k := l)).expand le) ++
    lift le (expand R I.script.fit av room P)

def remainder (D : Stream.Encoder R h l (Site.fullSize b m)) (π : Perm (Fin (storeSize b))) :=
  ((Encoder.joined (R := R)).expand D.querySpace).word
    ((inject D.compress.size (storeSize b)).expand D.compressSpace) ++
  lift D.compressSpace (erase D.compress) ++
  ((insert (h+R.width) (storeSize b) D.compress.size).expand D.compressSpace).word
    (Reserve.rename (suppliedField b m) π.symm)

theorem split_cache (D : Stream.Encoder R h l (Site.fullSize b m)) (π : Perm (Fin (storeSize b))) :
    D.readout I av room P π =
      traversal I av room P D.querySpace ++ remainder D π := by
  simp only [Encoder.readout,Encoder.word,traversal,remainder,List.append_assoc]

theorem widened {e : z+r = m} (F : Pulse z) : (F.widen e).gates =
    ((Pulse.literal F.gates).widen e).gates := by
  subst m
  rfl

theorem append_widen {e : z+r = m} (A B : Circuit z) :
    ((Pulse.literal (A ++ B)).widen e).gates =
      ((Pulse.literal A).widen e).gates ++ ((Pulse.literal B).widen e).gates := by
  subst m
  exact place_append _ _ _

theorem lifted (le : z ≤ m) (F : Pulse z) : (F.room le).gates = lift le F.gates :=
  widened F

theorem lift_append (le : z ≤ m) (A B : Circuit z) : lift le (A ++ B) = lift le A ++ lift le B :=
  append_widen A B

theorem gates_then (A B : Pulse z) : (A.thenDo B).gates = A.gates ++ B.gates := rfl
theorem gates_undo (A : Pulse z) : A.undo.gates = reverse A.gates := rfl

end Fourier.Staircase.Profile.EdgeScan.Joint
