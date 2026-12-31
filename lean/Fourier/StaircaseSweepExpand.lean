import Fourier.StaircaseSweepLaunch
import Fourier.StaircaseSweepOutput

/-!
# Explicit output embedding for one packed meeting

The thin endpoint readout has no nontrivial rotation. The grouped
expansion is evaluated at the unique corresponding pair of extensions.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Contents Young Young.StripSeed Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)

def printLabel (y : W.Output Y) : Label (W.top Y) :=
  (represented (W.balance Y) (W.thin Y) z y).choose

theorem printLabel_at (y : W.Output Y) :
    (Extends z.1 (W.printLabel Y z y).2.1 ∧ Extends z.2 (W.printLabel Y z y).2.2) ∧
      endProfile (z,y) = Pi.single (W.printLabel Y z y) 1 :=
  (represented (W.balance Y) (W.thin Y) z y).choose_spec

def outgoingProfile (v : W.Crossed Y A d) (y : W.Output Y) :=
  rowChain v (W.printLabel Y z y) * colChain v (W.printLabel Y z y)

def expand := Wave.synth (W.outgoingProfile Y A d z)

theorem expand_at (f : W.Crossed Y A d → ℂ) (y : W.Output Y) :
    W.expand Y A d z f y =
      (Slice.moveLabel (W.bundle_top Y A d).symm).symm (boundaryOutput (Slice.pin z f))
        (W.printLabel Y z y) := by
  obtain ⟨⟨a,b⟩,_⟩ := W.printLabel_at Y z y
  exact (expand_raw (g := W.bundle Y A d) z (W.bundle_top Y A d) (W.printLabel Y z y) a b f).symm

theorem unpack (f : W.Crossed Y A d → ℂ) :
    Slice.readAt z (Wave.read (endProfile (g := W.place.active Y)
      (r := W.rows.size) (q := W.cols.size))
      ((Slice.moveLabel (W.bundle_top Y A d).symm).symm (boundaryOutput (Slice.pin z f)))) =
        W.expand Y A d z f := by
  funext y
  let p := (Slice.moveLabel (W.bundle_top Y A d).symm).symm (boundaryOutput (Slice.pin z f))
  change ∑ l, conj (endProfile (z,y) l) * p l = _
  rw [(W.printLabel_at Y z y).2,W.expand_at]
  simp [Pi.single_apply,p]

theorem stages (v : W.Source s) :
    W.process Y A d z v =
      W.expand Y A d z (Geometry.rectangle (W.mixed Y A d) (W.launch Y A d (W.incoming Y v))) := by
  unfold process Slice.run Slice.grouped
  simp only [LinearMap.comp_apply,LinearEquiv.coe_coe]
  rw [W.launch_at]
  erw [Slice.onEnds_pin (W.mixed Y A d) z]
  exact W.unpack Y A d z _

end Fourier.Staircase.Sweep.Tile
