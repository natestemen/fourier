import Fourier.StaircaseMeetingDoor

/-!
# Concrete external placement for a compiled meeting

Both the public tag and both address updates are fixed here.
The remaining sector-dependent lists are the two endpoint profile
operations. Their controls are specified only on the occupied tags.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT CliffordT.Synthesis RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid Chunks Strip Port

variable {n b N p t j k : ℕ} {s : Orientation} {ks : List Cell}
    {W : Tile n} {A : W.Shapes} {d : Orientation} {fit : n ≤ b}
    {pos : 0 < b} {large : b ≤ 2*N} {ht : t ≤ (N+1)^j}
    {T : Lists.Format N p t b} {normal : Lists.Canonical T}
    {ops : Adapter.Operations N p t b} {space : (W.meeting A d).cells ≤ bitReserve b}

theorem widths (large : b ≤ 2*N) :
    externalBits N p t b + Position.cutBits b + Position.cutBits b + k ≤ work N p t b j k := by
  have live := Profile.outside N p t b j 0 (Lists.count N p t b)
  have bound : sizeBits b ≤ 2+sizeBits N := by
    have e : Fourier.Layout.ceilLog (b+1) ≤ Fourier.Layout.ceilLog (N+1) + 1 := by
      rw [Fourier.Layout.ceilLog_le_iff,pow_succ]
      have := Fourier.Layout.ceilLog_cover (N+1)
      omega
    unfold sizeBits
    omega
  have aux : Position.cutBits b + Position.cutBits b ≤ 20*b*(2+sizeBits N) := by
    calc
      _ = 12*b*sizeBits b := by unfold Position.cutBits Binary.width;ring
      _ ≤ _ := Nat.mul_le_mul (Nat.mul_le_mul_right _ (by decide)) bound
  unfold work bank capacity Profile.width Profile.allowance Site.fullSize more
  unfold Site.fullSize Profile.width Profile.allowance at live
  omega

structure Controls (W : Tile n) (s : Orientation) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Adapter.Operations N p t b)
    (space : (W.meeting A d).cells ≤ bitReserve b) (k : ℕ) where
  endpoints : ∀ c : W.Segment s, Pairing (W.view c)
    (Adapter.install pos large ht T normal ops W A d fit space k) T large
    (Profile.outside N p t b j (more N b k) (Lists.count N p t b))
    (beginError N p t b (W.meeting A d)) (endError N p t b (W.meeting A d))
  before : Circuit (work N p t b j k + Position.cutBits b)
  after : Circuit (work N p t b j k + Position.cutBits b)
  left : ∀ c, Cauchy.Control.Runs (label W s fit c) before (endpoints c).old
  right : ∀ c, Cauchy.Control.Runs (label W s fit c) after (endpoints c).new

set_option maxHeartbeats 800000 in
theorem endpoints (K : Routine) (order : ks.Perm (W.cells ++ W.rest))
    (C : Codec W s d N p t b k)
    (U : Controls W s A d fit pos large ht T normal ops space k)
    {base per : ℕ} (paid : 2*changeCost N p t b k + U.before.length + U.after.length ≤
      base + (W.meeting A d).letters * per) :
    Adapter.Endpoints (tape s fit (work N p t b j k)) order A d fit pos large K ht T normal ops
      base per space := by
  let port := Mobile.fits N p t b j (more N b k)
  let ok := fun c : W.Segment s =>
    certified (Adapter.conversions pos large ht T normal ops W A d fit space k K (W.view c))
  obtain ⟨L,eq,cost⟩ := layout C order (pieces K normal port U.endpoints ok) (widths large)
  refine ⟨U.endpoints,L,U.before,U.after,?_,?_,?_⟩
  · rw [eq]
    exact U.left
  · rw [eq]
    exact U.right
  exact (Nat.add_le_add_right (Nat.add_le_add_right cost _) _).trans paid

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
