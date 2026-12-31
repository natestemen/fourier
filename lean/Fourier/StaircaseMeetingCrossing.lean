import Fourier.StaircaseMeetingAllowance

/-!
# The compiled signed crossing sweep

The public dimensions and the two band shapes determine one
physical list. All three label changes inside a cell and all travel
between cells are included. The exterior label is a spectator.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Strip

namespace Adapter

variable {b N p t n j k : ℕ} {s : Orientation} (pos : 0 < b) (large : b ≤ 2*N)
    (ht : t ≤ (N+1)^j) (T : Lists.Format N p t b) (normal : Lists.Canonical T)
    (ops : Operations N p t b) (W : Tile n) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (space : W.runs A d false * W.runs A d true ≤ bitReserve b)

def install (k : ℕ) :
    Install (bank N p t b j k) (capacity N p t b j k) (spec W A d fit N p t) :=
  build large ht space
    (buttons pos large T normal ops d (budget pos large ht T normal ops k) (spec W A d fit N p t))

variable (k : ℕ) (K : Routine)

set_option maxHeartbeats 900000 in
theorem conversions (Y : W.place.Exit s) : Conversions (install pos large ht T normal ops W A d fit space k) large K T Y := by
  intro a f c cs av adj
  let S := W.site Y A d fit av adj
  have eq : S.geom.sign (.col S.cell.2) = d := rfl
  have le : ∀ e, S.geom.capacity e ≤ (spec W A d fit N p t).full e := enough W A d Y
  exact correct pos large T normal ops S (spec W A d fit N p t) ((install pos large ht T normal ops W A d fit space k).script.enough av)
    d eq le (budget pos large ht T normal ops k) K

include K in
theorem paid : (install pos large ht T normal ops W A d fit space k).script.Priced (rate j * Mobile.step N p b) :=
  fun w => priced pos large ht T normal ops d K _ w k

theorem price_all :
    ((install pos large ht T normal ops W A d fit space k).middle large K T).length ≤
      (W.meeting A d).cells * cellBill N p b j (rate j) K :=
  middle_length (install pos large ht T normal ops W A d fit space k) large ht K T (paid pos large ht T normal ops W A d fit space k K)

theorem through (Y : W.place.Exit s) (x : W.Packed Y A d → ℂ) :
    dist (eval ((install pos large ht T normal ops W A d fit space k).middle large K T) ((install pos large ht T normal ops W A d fit space k).state T x))
      ((install pos large ht T normal ops W A d fit space k).state T (Geometry.rectangle (W.mixed Y A d) x)) ≤
        ((W.meeting A d).cells : ℝ) * (tol (localBits N p t + sizeBits N) * amplitudeNorm x) :=
  (install pos large ht T normal ops W A d fit space k).action large K T normal
    (certified (conversions pos large ht T normal ops W A d fit space k K Y)) x

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
