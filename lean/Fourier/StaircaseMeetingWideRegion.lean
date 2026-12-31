import Fourier.StaircaseMeetingWideShared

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

set_option maxHeartbeats 500000 in
theorem region (P : Plan R f ds a xs) (B : Shapes R) (d s : Orientation)
    (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (pos : 0 < b) (large : b ≤ 2*N) (K : Routine) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T) (ops : Adapter.Operations N p t b)
    (ports : Particle.Tagged.data (allocation N p t b) ≤ m)
    (room : externalBits N p t b ≤ Site.fullSize b m)
    (width : externalBits N p t b + Position.cutBits b + Position.cutBits b + k ≤ Site.fullSize b m)
    (base per : ℕ)
    (reserve : ∀ w ∈ P.ledger B d, w.cells ≤ bitReserve b)
    (wide : ∀ (W : Tile n) (A : W.Shapes),
      capacity N p t b j 0 + (spec W A d fit N p t).width ≤ Site.fullSize b m)
    (data : ∀ (W : Tile n) (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      ∀ used : W.meeting A d ∈ P.ledger B d,
      Boundary W s A d fit pos large ht T normal ops (reserve _ used) (wide W A) room k base per) :
    let E := Outside.tape s fit (Site.fullSize b m)
    ∃ U : Circuit (Site.fullSize b m + Position.cutBits b),
      U.length ≤ ((P.ledger B d).map (bill N p b j (Adapter.rate j) base per K)).sum ∧
      ∀ x : GroupN n → ℂ, WordSigned B d x →
        dist (eval U (E.placed av x)) (E.placed fv x) ≤
          (slots (P.ledger B d):ℝ) * tol (localBits N p t) * amplitudeNorm x := by
  intro E
  refine (P.physical B d E av fv fit large ports room
    (beginError N p t b) (endError N p t b) (fun _ => mul_nonneg (by positivity) (tol_nonneg _))
    (fun _ => mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _))
    (bill N p b j (Adapter.rate j) base per K) 0 ?_ ?_).imp (fun _ h => ⟨h.1,fun x ok =>
      (h.2 x ok).trans (mul_le_mul_of_nonneg_right (loss N p t b _) (Real.sqrt_nonneg _))⟩)
  · intro ks reach pe
    obtain ⟨U,le,ok⟩ := Adapter.finish reach fv pe s fit
      (show Position.cutBits b ≤ Site.fullSize b m + Position.cutBits b from Nat.le_add_left _ _) 0
    exact ⟨U.program,U.length.trans le,Mobile.relist E fv reach pe U ok⟩
  · intro ks W order x y A w used
    exact shared pos large ht T normal ops W A d fit (reserve _ used) (wide W A) order K
      ports room width (data W x y used)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Wide
