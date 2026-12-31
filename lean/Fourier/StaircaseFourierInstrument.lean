import Fourier.StaircaseFourierBoundary
import Fourier.StaircaseMeetingWideShared

/-!
# The actual physical word of one meeting

All four changes of encoding are supplied explicitly. The word between
them is the compiled compact crossing, including travel and erasure.
Keeping the list itself in the specification allows the time scheduler
to decompose it into its own processor instructions.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

namespace Timed
variable {m n b p k q : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)}
  {big : M ≤ b} {small : b ≤ m}

structure Factory (m p b k : ℕ) where
  big : M ≤ b
  small : b ≤ m
  K : Routine
  ops : Adapter.Operations m p (slots m) b

namespace Factory
variable (F : Factory m p b k)

def large (F : Factory m p b k) : b ≤ 2*m :=
  F.small.trans (Nat.le_mul_of_pos_left m (by decide))

def pos (F : Factory m p b k) : 0 < b := (by decide : 0 < M).trans_le F.big
def port (m p b k : ℕ) := Mobile.fits m p (slots m) b 4 (more m b k)
def room (m p b k : ℕ) :=
  Profile.outside m p (slots m) b 4 (more m b k) (Lists.count m p (slots m) b)

abbrev layout (m p k : ℕ) (s : Orientation) (fit : n ≤ b) :
    TapeMap n s (payload b m p k) :=
  TapeMap.concrete s fit (Nat.le_add_left _ _)

theorem enough (m p k : ℕ) (A : W.Shapes) (d : Orientation) (fit : n ≤ b) :
    Mobile.capacity m p (slots m) b 4 0 + (spec W A d fit m p (slots m)).width ≤
      work m p (slots m) b 4 k := by
  apply le_trans _ (fitsRecord (spec W A d fit m p (slots m)) 4 k)
  unfold Mobile.capacity Profile.width Profile.allowance
  omega

def install (F : Factory m p b k) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (space : (W.meeting A d).cells ≤ bitReserve b) :=
  Wide.installed (m := Mobile.MeetingEdge.bank m p (slots m) b 4 k) (t := slots m) F.pos F.large (le_refl ((m+1)^4)) (format F.small p)
    (format_valid F.small p) F.ops W A d fit space (enough m p k A d fit)

def sound (F : Factory m p b k) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)
    (space : (W.meeting A d).cells ≤ bitReserve b) (c : W.Segment s) :=
  certified (Wide.declared (m := Mobile.MeetingEdge.bank m p (slots m) b 4 k) (t := slots m) F.pos F.large (le_refl ((m+1)^4))
    (format F.small p) (format_valid F.small p) F.ops W A d fit space (enough m p k A d fit) F.K (W.view c))

structure Instrument (s : Orientation) (order : ks.Perm (W.cells ++ W.rest))
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) where
  space : (W.meeting A d).cells ≤ bitReserve b
  ends : ∀ c : W.Segment s, Pairing (W.view c) (F.install A d fit space)
    (format F.small p) F.large (room m p b k)
    (Mobile.beginError m p (slots m) b (W.meeting A d))
    (Mobile.endError m p (slots m) b (W.meeting A d))
  outer : Mobile.Layout (r := Chunks.Position.cutBits b) (layout m p k s fit) order
    (pieces F.K (format_valid F.small p) (port m p b k) ends (F.sound A d fit space))
  left : Circuit (payload b m p k)
  right : Circuit (payload b m p k)
  incoming : ∀ c, Cauchy.Control.Runs (outer.tag c) left (ends c).old
  outgoing : ∀ c, Cauchy.Control.Runs (outer.tag c) right (ends c).new

namespace Instrument
variable {F : Factory m p b k}
    (I : F.Instrument s order A d fit)

def physical := I.outer.shared _ (fun c =>
  coherent F.K (format_valid F.small p) (port m p b k) I.ends (F.sound A d fit I.space)
    I.left I.right c _ (I.incoming c) (I.outgoing c))

def word : Circuit (payload b m p k) := I.outer.enter.program ++
  joined F.K (F.install A d fit I.space) (format F.small p) F.large I.left I.right ++
  CliffordT.reverse I.outer.leave.program

theorem literal : I.physical.gates = I.word := rfl

theorem accurate (av : Reachable n W.entry ks) {v : GroupN n → ℂ}
    (ok : W.AllLines A s d (anyCut s W.reach v)) :
    let E := layout m p k s fit
    let u := W.meeting A d
    dist (eval I.word (E.placed av v)) (E.placed W.finish v) ≤
      ((u.letters + u.cells : ℕ) : ℝ)*tol (localBits m p (slots m))*amplitudeNorm v := by
  rw [← I.literal]
  exact (I.physical.close (mul_nonneg (by positivity) (tol_nonneg _))
    (mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)) av ok).trans
      (mul_le_mul_of_nonneg_right (Mobile.budget_le _ _ _ _ _ _ _) (Real.sqrt_nonneg _))

end Instrument
end Factory
end Timed
end Fourier.Staircase.Transform
