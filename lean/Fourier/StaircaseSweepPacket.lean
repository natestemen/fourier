import Fourier.StaircaseSweepShared

/-!
# One gate list per band meeting

When all exterior sectors emit the same gate list, use it once on the
first bank. An empty index set requires no core gates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open Strip CliffordT CliffordT.Synthesis Profile

variable {n b N p t r j k : ℕ} {s d : Orientation} {xs : List Cell}
    {W : Tile n} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}

abbrev tape (N p t b j k : ℕ) := Site.fullSize b (capacity N p t b j k)

variable {m : ℕ} {ports : Particle.Tagged.data (allocation N p t b) ≤ m}
    {room : externalBits N p t b ≤ Site.fullSize b m} {ε δ : ℝ}
    {E : TapeMap n s (Site.fullSize b m+r)} {order : xs.Perm (W.cells ++ W.rest)}

namespace Packet

variable (P : W.Sections A d fit large ports room s ε δ)

def processor : Circuit (Site.fullSize b m) :=
  if h : Nonempty (W.Segment s) then P.words h.some else []

variable (same : ∀ i l, P.words i = P.words l)

include same in
theorem fixed (c : W.Segment s) : P.words c = processor P := by
  rw [processor,dif_pos (show Nonempty (W.Segment s) from ⟨c⟩)]
  exact same c _

variable (L : Layout E order P)

include same L in
theorem registered {e g : ℕ} (outer : L.enter.cost + L.leave.cost ≤ e)
    (inner : ∀ c, (P.words c).length ≤ g) :
    ∃ D : E.Shared W order A d fit large ports room ε δ, D.gates.length ≤ e+g := by
  refine ⟨L.common _ (fixed P same),?_⟩
  apply (L.common_cost _ (fixed P same)).trans
  rw [add_right_comm]
  apply Nat.add_le_add outer
  unfold processor
  split
  · exact inner _
  · exact Nat.zero_le _

def bill (K : Routine) (N p b j k u v h l : ℕ) (w : Meeting) :=
  180*k+33*carrier N b + w.letters*(lineRate K j u v*unit N p b) +
    w.cells*((l+rate K j+2*h)*step N p b)

variable (K : Routine) (ht : t ≤ (N+1)^j) (T : Port.Lists.Format N p t b)
    (F : ∀ c : W.Segment s, Programs W (W.view c) A d (W.roots (W.view c)) fit large p t k)
    (J : ∀ c : W.Segment s, Journey
      (widen (reserve N p b j k (Port.Lists.count N p t b)) (Port.Lists.labels large K T))
      (W.mixed (W.view c) A d))

theorem inner {u v h l : ℕ} (c : W.Segment s)
    (left : (F c).left.Counts u) (right : (F c).right.Counts v)
    (paid : (J c).Priced (h*step N p b) (l*step N p b)) :
    ((sections K ht T F J).words c).length ≤ bill K N p b j k u v h l (W.meeting A d) := by
  unfold Tile.Sections.words sections segment bill
  exact gates K ht T (F c) (J c) left right paid

end Packet
end Fourier.Staircase.Sweep.Mobile
