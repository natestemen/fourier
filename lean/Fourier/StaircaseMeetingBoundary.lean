import Fourier.StaircaseMeetingInstall

/-!
# End-to-end meeting on the compact frontier

The old profile is inverted only on its signed image. The common
middle circuit runs directly between compact vertices. Only the
profile preparation and final readout may refer to the exterior tag.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Port RectangleSchedule RectangleSchedule.Geometry
open Exchange.OpenRun Strip

variable {b N p t r q m h n : ℕ} {s d : Orientation} {g : Geometry}
    {W : Tile n} {A : W.Shapes} {fit : n ≤ b} {large : b ≤ 2*N}
    {room : externalBits N p t b ≤ Site.fullSize b m}
    {I : Install m h (spec W A d fit N p t)}
    {T : Lists.Format N p t b} {ε δ : ℝ}

theorem preserved (signs : g.Opposite r q) (x : g.OpenInput r q → ℂ) :
    amplitudeNorm (Geometry.rectangle signs x) = amplitudeNorm x := by
  apply congrArg Real.sqrt
  apply Complex.ofReal_injective
  rw [Complex.ofReal_sum,Complex.ofReal_sum]
  have eq (a : ℂ) : ((‖a‖^2:ℝ):ℂ) = conj a * a := by
    rw [mul_comm,Complex.mul_conj,Complex.normSq_eq_norm_sq]
  simp only [eq]
  exact rectangle_unitary signs x x

variable (K : Routine) (normal : Lists.Canonical T)

def sectionAt (c : W.Segment s) (P : Pairing (W.view c) I T large room ε δ)
    (ok : I.script.Valid T (I.alphabet large K T) (W.mixed (W.view c) A d))
    (normal : Lists.Canonical T) : W.Section A d fit large room c ε δ where
  gates := reverse P.old ++ I.middle large K T ++ P.new
  close {v} good := by
    let Y := W.view c
    let x := W.launch Y A d (W.incoming Y v)
    let y := Geometry.rectangle (W.mixed Y A d) x
    have mass : amplitudeNorm x = amplitudeNorm (W.incoming Y v) := W.launch_mass Y good
    have exit : amplitudeNorm y = amplitudeNorm x := preserved _ _
    have first := P.oldForward x
    rw [show Wave.synth (W.incomingProfile Y A d) x = W.incoming Y v from W.image Y good] at first
    have last := P.newForward y
    rw [exit] at last
    have inner := I.action large K T normal ok x
    rw [Tile.errorBudget,W.stages,← mass,add_mul,add_mul,mul_assoc,eval_append,eval_append,
      eval_reverse]
    refine (dist_triangle _ (eval P.new (I.state T y)) _).trans (add_le_add ?_ last)
    rw [(eval P.new).isometry.dist_eq]
    refine (dist_triangle _ (eval (I.middle large K T) (I.state T x)) _).trans
      (add_le_add ?_ inner)
    rw [(eval (I.middle large K T)).isometry.dist_eq,
      ← (eval P.old).isometry.dist_eq ((eval P.old).symm _) _,LinearIsometryEquiv.apply_symm_apply,
      dist_comm]
    exact first

variable (ports : Particle.Tagged.data (allocation N p t b) ≤ m)
    (P : ∀ c : W.Segment s, Pairing (W.view c) I T large room ε δ)
    (ok : ∀ c : W.Segment s,
      I.script.Valid T (I.alphabet large K T) (W.mixed (W.view c) A d))

def pieces : W.Sections A d fit large ports room s ε δ :=
  fun c => sectionAt K c (P c) (ok c) normal

def joined (I : Install m h (spec W A d fit N p t)) (T : Lists.Format N p t b)
    (large : b ≤ 2*N) (U V : Circuit (Site.fullSize b m+r)) :=
  reverse U ++ place (Cauchy.Control.front _ r) (I.middle large K T) ++ V

theorem coherent (U V : Circuit (Site.fullSize b m+r)) (c : W.Segment s) (z : Bits r)
    (left : Cauchy.Control.Runs z U (P c).old)
    (right : Cauchy.Control.Runs z V (P c).new) :
    Cauchy.Control.Runs z (joined K I T large U V) ((pieces K normal ports P ok).words c) :=
  (left.reverse.append (Cauchy.Control.place_run z _)).append right

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
