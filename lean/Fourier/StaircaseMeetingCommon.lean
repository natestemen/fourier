import Fourier.StaircaseMeetingPrice

/-!
# One shared word for a band meeting

The local pair is indexed by a public window, with no argument for
the exterior sector. This is sufficient for the same middle word to
work in every sector. The two endpoint words may also use controls
from the preserved exterior tag.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Strip

variable {b N p t r m h n j k : ℕ} {s d : Orientation} {ks : List Cell}
    {W : Tile n} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}
    {room : externalBits N p t b ≤ Site.fullSize b m}
    {I : Install m h (spec W A d fit N p t)}
    {T : Lists.Format N p t b} {ε δ : ℝ}

def Conversions (I : Install m h (spec W A d fit N p t))
    (large : b ≤ 2*N) (K : Routine) (T : Lists.Format N p t b) (Y : W.place.Exit s) : Prop :=
  ∀ {a f c cs} (av : Ready (W.runs A d false) (W.runs A d true) a (c::cs))
    (adj : Adjacent (W.runs A d false) c a f),
    Local (W.site Y A d fit av adj) (spec W A d fit N p t) (I.script.enough av)
      I.script.fit T (I.alphabet large K T) (I.script.pair (I.script.request av))

theorem certified {K : Routine} {Y : W.place.Exit s} (C : Conversions I large K T Y) :
    I.script.Valid T (I.alphabet large K T) (W.mixed Y A d) :=
  ⟨⟨(W.packed_le Y A d).trans fit,enough W A d Y⟩,C⟩

variable (K : Routine) (normal : Lists.Canonical T)
    (ports : Particle.Tagged.data (allocation N p t b) ≤ m)
    (P : ∀ c : W.Segment s, Pairing (W.view c) I T large room ε δ)
    (C : ∀ c : W.Segment s, Conversions I large K T (W.view c))
    {E : TapeMap n s (Site.fullSize b m+r)} {order : ks.Perm (W.cells ++ W.rest)}
    (L : Mobile.Layout E order (pieces K normal ports P (fun c => certified (C c))))

def bill (N p b j l base per : ℕ) (K : Routine) (w : Meeting) :=
  base + w.letters*per + w.cells*cellBill N p b j l K

theorem registered (ht : t ≤ (N+1)^j) {l base per : ℕ}
    (paid : I.script.Priced (l*Mobile.step N p b)) (U V : Circuit (Site.fullSize b m+r))
    (left : ∀ c, Cauchy.Control.Runs (L.tag c) U (P c).old)
    (right : ∀ c, Cauchy.Control.Runs (L.tag c) V (P c).new)
    (budget : L.enter.cost + L.leave.cost + U.length + V.length ≤
      base + (W.meeting A d).letters*per) :
    ∃ X : E.Shared W order A d fit large ports room ε δ,
      X.gates.length ≤ bill N p b j l base per K (W.meeting A d) := by
  have acts := fun c => coherent K normal ports P (fun c => certified (C c)) U V c _ (left c) (right c)
  refine ⟨L.shared _ acts,?_⟩
  apply (L.cost _ acts).trans
  rw [joined,List.length_append,List.length_append,reverse_length,place_length,bill]
  have h : (I.middle large K T).length ≤ (W.meeting A d).cells * cellBill N p b j l K :=
    middle_length I large ht K T paid
  omega

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
