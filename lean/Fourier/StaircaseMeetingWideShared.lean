import Fourier.StaircaseMeetingWide

/-!
# Installing the compact meeting in a wider bank

The processor and the cached frontier do not need the whole bank.
This allows the endpoint algorithms to have extra storage while the
number and cost of the operations in the rectangle stay fixed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Wide
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Young
open BandKernel.Transport

variable {n b N p t m j k : ℕ} {s : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}
    (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Adapter.Operations N p t b)
    (W : Tile n) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (space : (W.meeting A d).cells ≤ bitReserve b)
    (wide : capacity N p t b j 0 + (spec W A d fit N p t).width ≤ Site.fullSize b m)

set_option maxHeartbeats 100000 in
theorem declared (K : Routine) (Y : W.place.Exit s) :
    Conversions (installed pos large ht T normal ops W A d fit space wide) large K T Y := by
  intro a f c cs av adj
  let S := W.site Y A d fit av adj
  have eq : S.geom.sign (.col S.cell.2) = d := rfl
  have le : ∀ e, S.geom.capacity e ≤ (spec W A d fit N p t).full e := enough W A d Y
  exact Adapter.correct pos large T normal ops S (spec W A d fit N p t)
    ((installed pos large ht T normal ops W A d fit space wide).script.enough av)
    d eq le (Adapter.budget pos large ht T normal ops 0) K

set_option maxHeartbeats 100000 in
theorem shared {ks : List Cell} (order : ks.Perm (W.cells ++ W.rest)) (K : Routine)
    (ports : Particle.Tagged.data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)
    (width : externalBits N p t b + Position.cutBits b + Position.cutBits b + k ≤ Site.fullSize b m)
    {base per : ℕ}
    (data : Boundary W s A d fit pos large ht T normal ops space wide room k base per) :
    ∃ X : (Outside.tape s fit (Site.fullSize b m)).Shared W order A d fit large ports room
      (beginError N p t b (W.meeting A d)) (endError N p t b (W.meeting A d)),
      X.gates.length ≤ bill N p b j (Adapter.rate j) base per K (W.meeting A d) := by
  obtain ⟨codec,P,U,V,before,after,budget⟩ := data
  let I := installed pos large ht T normal ops W A d fit space wide
  have C : ∀ c : W.Segment s, Conversions I large K T (W.view c) :=
    fun c => declared pos large ht T normal ops W A d fit space wide K (W.view c)
  obtain ⟨L,eq,cost⟩ := Outside.layout codec order (pieces K normal ports P (fun c => certified (C c))) width
  have prices : I.script.Priced (Adapter.rate j*Mobile.step N p b) :=
    fun w => Adapter.priced pos large ht T normal ops d K _ w 0
  refine registered K normal ports P C L ht (l := Adapter.rate j)
    (base := base) (per := per) prices U V ?_ ?_ ?_
  · rw [eq]
    exact before
  · rw [eq]
    exact after
  exact (Nat.add_le_add_right (Nat.add_le_add_right cost _) _).trans budget

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Wide
